"""End-to-end streaming download pipeline, safe HDF5 assembly & aria2c export."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import signal
import sys
import threading
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import h5py
import numpy as np

from .. import config
from ..excepts import GridBuildError, SelectionError
from ..grid import _encode_attr
from ..preprocess.resample import resample_spectrum
from ..preprocess.wave import WaveSpec, bracket_wave, crop_wave, wave_spec_from_user
from .fetcher import (
    DownloadInterrupted,
    HttpFetcher,
    TransferTracker,
    _emit_status,
    format_bytes,
    format_rate,
)
from .sources import GridSource, SourceMeta, TaskItem, get_source, params_match
from .state import TaskQueue, TaskRecord

logger = logging.getLogger(__name__)

_LOG_EPS = float(np.finfo(np.float64).tiny)
_DB_FILENAME = "download_state.sqlite3"


@dataclass(frozen=True)
class PostProcessConfig:
    """Configuration for streaming single-spectrum cropping and resampling."""

    wave_range: tuple[float, float] | None = None
    resample: Mapping[str, Any] | WaveSpec | None = None
    zero_policy: Literal["floor", "nan"] = "floor"
    dtype: str = "float32"


@dataclass
class DownloadSummary:
    """Result summary returned by :func:`download_grid`."""

    source: str
    resolution: str
    save_dir: Path
    total: int
    done: int
    failed: int
    pending: int
    skipped: int
    interrupted: bool = False
    hdf5_path: Path | None = None


def _normalize_range(value: tuple[float, float] | float | int | None, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        v = float(value)
        return (v, v)
    try:
        lo, hi = value
    except (TypeError, ValueError) as exc:
        raise SelectionError(f"{name} must be a number or (min, max) tuple, got {value!r}") from exc
    lo, hi = float(lo), float(hi)
    return (lo, hi) if lo <= hi else (hi, lo)


def _normalize_filters(
    *,
    teff=None,
    logg=None,
    mh=None,
    feh=None,
    alpha=None,
    cm=None,
    vmicro=None,
) -> dict[str, tuple[float, float]]:
    if mh is not None and feh is not None:
        raise SelectionError("Pass only one of 'mh' or 'feh'")
    metal = mh if mh is not None else feh
    raw = {
        "teff": teff,
        "logg": logg,
        "mh": metal,
        "alpha": alpha,
        "cm": cm,
        "vmicro": vmicro,
    }
    filters: dict[str, tuple[float, float]] = {}
    for key, val in raw.items():
        pair = _normalize_range(val, key)
        if pair is not None:
            filters[key] = pair
    return filters


def _detect_sampling(wave: np.ndarray) -> str:
    if wave.size < 3:
        return "custom"
    dlog = np.diff(np.log(wave))
    if np.allclose(dlog, dlog[0], rtol=1e-4):
        return "log"
    dwave = np.diff(wave)
    if np.allclose(dwave, dwave[0], rtol=1e-5):
        return "linear"
    return "custom"


def _canonical_axis_key(v: float) -> float:
    """Scale-invariant key (7 sig figs) merging float32/float64 noise without colliding small scales."""
    val = float(f"{float(v):.7g}")
    return 0.0 if val == 0.0 else val


def _to_log10_flux(
    flux: np.ndarray,
    *,
    zero_policy: str = "floor",
    dtype: str = "float32",
) -> np.ndarray:
    flux = np.asarray(flux, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if zero_policy == "floor":
            finite = np.isfinite(flux)
            positive = flux[finite & (flux > 0)]
            floor = float(np.median(positive)) * 1e-30 if positive.size else _LOG_EPS
            # Floor ONLY finite non-positive pixels (e.g. F == 0 in deep UV);
            # preserve NaN/non-finite pixels (out-of-coverage bins) so valid_mask stays truthful.
            safe = np.where(finite & (flux <= 0), floor, np.where(finite, flux, np.nan))
            log_flux = np.log10(safe)
        elif zero_policy == "nan":
            safe = np.where(np.isfinite(flux) & (flux > 0), flux, np.nan)
            log_flux = np.log10(safe)
        else:
            raise ValueError("zero_policy must be 'floor' or 'nan'")
    return np.asarray(log_flux, dtype=np.dtype(dtype))


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, array)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _processed_filename(task_id: str, params: Mapping[str, float]) -> str:
    payload = json.dumps(
        {"task_id": task_id, "params": {k: round(float(v), 6) for k, v in sorted(params.items())}},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]
    return f"{digest}.npy"


def _compute_target_wave(
    *,
    wave_spec: WaveSpec | None,
    wave_range: tuple[float, float] | None,
    native_wave: np.ndarray | None,
    fallback_range: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Compute a deterministic common wavelength grid if enough info is available upfront."""
    if wave_spec is None or wave_spec.kind == "native":
        if native_wave is None:
            return None
        return crop_wave(native_wave, wave_range)

    if wave_spec.kind == "array":
        arr = np.asarray(wave_spec.value, dtype=np.float64)
        return crop_wave(arr, wave_range)

    bounds = wave_range or wave_spec.range
    if bounds is None and native_wave is not None:
        bounds = (float(native_wave[0]), float(native_wave[-1]))
    if bounds is None:
        bounds = fallback_range
    if bounds is None:
        return None

    if native_wave is not None:
        lo = max(float(bounds[0]), float(native_wave[0]))
        hi = min(float(bounds[1]), float(native_wave[-1]))
        if hi <= lo:
            raise SelectionError(
                f"Requested wave_range {bounds} does not overlap source coverage "
                f"[{native_wave[0]:g}, {native_wave[-1]:g}]"
            )
        bounds = (lo, hi)

    return wave_spec.build(native=native_wave, default_range=bounds)


def _record_to_item(rec: TaskRecord) -> TaskItem:
    return TaskItem(
        task_id=rec.task_id,
        url=rec.url,
        filename=rec.filename,
        params=dict(rec.params),
        resolution=rec.resolution,
        expected_size=rec.expected_size,
        extra=dict(rec.extra),
    )


def _apply_single_postprocess(
    wave: np.ndarray,
    flux: np.ndarray,
    params: Mapping[str, float],
    meta: SourceMeta,
    *,
    pp_config: PostProcessConfig | None,
    pp_callable: Callable | None,
    target_wave_box: dict[str, Any],
    target_wave_lock: threading.Lock,
    processed_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop/resample one linear spectrum and return ``(target_wave, log10_flux)``."""
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)

    if pp_callable is not None:
        res = pp_callable(wave, flux, dict(params), meta)
        wave, flux = np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.float64)
        with target_wave_lock:
            if target_wave_box["wave"] is None:
                target_wave_box["wave"] = wave
                _atomic_save_npy(processed_dir / "target_wave.npy", wave)
            target_wave = target_wave_box["wave"]
        flux = resample_spectrum(wave, flux, target_wave)
        return target_wave, _to_log10_flux(flux, zero_policy="floor", dtype="float32")

    assert pp_config is not None
    wave_spec = wave_spec_from_user(pp_config.resample)
    if pp_config.wave_range is not None:
        if wave_spec is not None and wave_spec.kind != "native":
            wave, flux = bracket_wave(wave, flux, pp_config.wave_range)
        else:
            wlo, whi = pp_config.wave_range
            mask = (wave >= wlo) & (wave <= whi)
            if not np.any(mask):
                raise SelectionError(
                    f"Spectrum {params} has no overlap with wave_range={pp_config.wave_range}"
                )
            wave, flux = wave[mask], flux[mask]

    with target_wave_lock:
        if target_wave_box["wave"] is None:
            tw = _compute_target_wave(
                wave_spec=wave_spec,
                wave_range=pp_config.wave_range,
                native_wave=wave,
                fallback_range=(float(wave[0]), float(wave[-1])),
            )
            if tw is None:
                tw = wave
            target_wave_box["wave"] = tw
            _atomic_save_npy(processed_dir / "target_wave.npy", tw)
        target_wave = target_wave_box["wave"]

    resampled = resample_spectrum(wave, flux, target_wave)
    log_flux = _to_log10_flux(
        resampled,
        zero_policy=pp_config.zero_policy,
        dtype=pp_config.dtype,
    )
    return target_wave, log_flux


def default_save_dir(source_name: str, resolution: str | None = None) -> Path:
    """Return ``<config.download_PATH>/<source_name>[/<resolution>]``."""
    base = Path(config.download_PATH).expanduser() / str(source_name)
    if resolution:
        base = base / str(resolution)
    return base.resolve()


def _merge_filters(
    prev: Mapping[str, Sequence[float]] | None,
    curr: Mapping[str, tuple[float, float]],
    *,
    has_existing_tasks: bool,
) -> dict[str, list[float]]:
    """Compute the bounding union of filters across incremental downloads in the same save_dir."""
    if not has_existing_tasks or prev is None:
        return {k: [float(v[0]), float(v[1])] for k, v in curr.items()}
    merged: dict[str, list[float]] = {}
    for k in set(prev.keys()) & set(curr.keys()):
        p_lo, p_hi = float(prev[k][0]), float(prev[k][1])
        c_lo, c_hi = float(curr[k][0]), float(curr[k][1])
        merged[k] = [min(p_lo, c_lo), max(p_hi, c_hi)]
    return merged


def _post_process_fingerprint(
    *,
    pp_config: PostProcessConfig | None,
    pp_callable: Callable | None,
) -> dict[str, Any] | None:
    """Build a JSON-serializable descriptor of streaming post-processing settings."""
    if pp_callable is not None:
        return {"kind": "callable", "name": getattr(pp_callable, "__qualname__", repr(pp_callable))}
    if pp_config is None:
        return None
    ws = wave_spec_from_user(pp_config.resample)
    resample_desc: Any = None
    if ws is not None:
        if ws.kind == "array":
            arr = np.asarray(ws.value, dtype=np.float64)
            resample_desc = {
                "kind": "array",
                "sha1": hashlib.sha1(arr.tobytes()).hexdigest(),
                "n": int(arr.size),
            }
        else:
            resample_desc = {"kind": ws.kind, "value": ws.value, "range": list(ws.range) if ws.range else None}
    return {
        "kind": "config",
        "wave_range": list(pp_config.wave_range) if pp_config.wave_range is not None else None,
        "resample": resample_desc,
        "zero_policy": pp_config.zero_policy,
        "dtype": str(pp_config.dtype),
    }


def download_grid(
    source: str | GridSource,
    save_dir: str | Path | None = None,
    *,
    teff: tuple[float, float] | float | None = None,
    logg: tuple[float, float] | float | None = None,
    mh: tuple[float, float] | float | None = None,
    feh: tuple[float, float] | float | None = None,
    alpha: tuple[float, float] | float | None = None,
    cm: tuple[float, float] | float | None = None,
    vmicro: tuple[float, float] | float | None = None,
    resolution: int | str | None = None,
    grid_family: str | None = None,
    wave_range: tuple[float, float] | None = None,
    resample: Mapping[str, Any] | WaveSpec | None = None,
    post_process: PostProcessConfig | Callable | None = None,
    keep_raw: bool = True,
    build_hdf5: str | Path | bool = False,
    register: bool = False,
    workers: int = 6,
    proxy: str | Mapping[str, str] | None = None,
    retries: int = 5,
    max_task_retries: int | None = None,
    refresh_index: bool = False,
    allow_full: bool = False,
    dry_run: bool = False,
    progress: bool = True,
) -> DownloadSummary:
    """Download a pre-filtered stellar spectral grid with resume, streaming processing & HDF5 merge.

    Parameters
    ----------
    source : str or GridSource
        Source name (``"phoenix"``, ``"bosz2024"``, ``"bosz2017"``, ``"allende2018"``)
        or a custom object implementing ``GridSource``.
    save_dir : str or Path, optional
        Working directory holding ``download_state.sqlite3``, ``raw/``, ``processed/``,
        ``shared/``, and ``meta/``. Defaults to ``~/.stellarSpecModel/download/<source>``
        (overridable via ``stellarSpecModel_download_PATH``).
    teff, logg, mh, feh, alpha, cm, vmicro : (min, max) or float, optional
        Parameter bounds for pre-filtering before any spectral file is downloaded.
        ``feh`` is accepted as an alias for ``mh``.
    resolution : int or str, optional
        Target resolving power (e.g. ``50000`` -> automatically selects the closest
        available source tier with ``R >= 50000``) or an explicit tier string.
    wave_range : (min, max), optional
        Wavelength crop range in Angstrom applied during streaming post-processing.
    resample : dict or WaveSpec, optional
        Wavelength resampling specification (e.g. ``{"method": "log", "step": 1e-4}``
        or ``{"R": 50000}``), directly using ``stellarSpecModel.preprocess``.
    post_process : PostProcessConfig or callable, optional
        Either a :class:`PostProcessConfig` or a custom callback
        ``fn(wave, flux, params, source_meta) -> (new_wave, new_linear_flux)``.
    keep_raw : bool, default True
        When ``False``, delete each raw spectral file immediately *after* its
        lightweight processed ``.npy`` file is atomically written and SQLite marks
        the task ``done``.
    build_hdf5 : bool or str or Path, default False
        If truthy, run single-threaded safe HDF5 assembly after downloads complete.
    workers : int, default 6
        Number of concurrent download/processing worker threads (recommended 4-6).
    proxy : str or dict, optional
        Optional HTTP/HTTPS proxy URL (environment ``HTTP_PROXY`` / ``HTTPS_PROXY``
        are always honored automatically).
    """
    if isinstance(source, str):
        src = get_source(source)
        if grid_family is not None:
            if src.meta.name == "allende2018":
                from .sources.allende2018 import Allende2018Source
                src = Allende2018Source(grid_family=grid_family)  # type: ignore[arg-type]
            else:
                raise SelectionError(
                    f"grid_family={grid_family!r} is only supported for 'allende2018', not {src.meta.name!r}"
                )
    else:
        src = source
    meta = src.meta

    filters = _normalize_filters(
        teff=teff, logg=logg, mh=mh, feh=feh, alpha=alpha, cm=cm, vmicro=vmicro
    )
    if not any(k in filters for k in ("teff", "logg", "mh")) and not allow_full:
        raise SelectionError(
            "Refusing to download an entire spectral library without parameter filters. "
            "Specify at least one of teff=, logg=, mh= (or pass allow_full=True)."
        )

    res_tag = src.select_resolution(resolution)

    # Resolve post-processing configuration
    pp_callable: Callable | None = None
    pp_config: PostProcessConfig | None = None
    if callable(post_process):
        pp_callable = post_process
    elif isinstance(post_process, PostProcessConfig):
        pp_config = post_process
    elif post_process is not None:
        raise TypeError("post_process must be a PostProcessConfig, a callable, or None")

    if wave_range is not None or resample is not None:
        if pp_callable is not None:
            raise SelectionError(
                "Pass either a custom post_process callable or wave_range/resample, not both"
            )
        norm_wr = _normalize_range(wave_range, "wave_range") if wave_range is not None else None
        pp_config = PostProcessConfig(
            wave_range=norm_wr if norm_wr is not None else (pp_config.wave_range if pp_config else None),
            resample=resample if resample is not None else (pp_config.resample if pp_config else None),
            zero_policy=pp_config.zero_policy if pp_config else "floor",
            dtype=pp_config.dtype if pp_config else "float32",
        )

    # Streaming processing is enabled if user configured post-processing OR wants keep_raw=False
    streaming_process = (pp_callable is not None) or (pp_config is not None) or (not keep_raw)
    if streaming_process and pp_callable is None and pp_config is None:
        pp_config = PostProcessConfig()

    if save_dir is None:
        save_path = default_save_dir(meta.name, res_tag)
    else:
        save_path = Path(save_dir).expanduser().resolve()
    meta_dir = save_path / "meta"
    shared_dir = save_path / "shared"
    raw_dir = save_path / "raw"
    processed_dir = save_path / "processed"
    for d in (save_path, meta_dir, shared_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)
    if streaming_process:
        processed_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    interrupted = False

    # Install graceful Ctrl+C handler on main thread
    prev_sigint = None
    on_main_thread = threading.current_thread() is threading.main_thread()
    if on_main_thread:
        def _handle_sigint(signum, frame):
            if stop_event.is_set():
                raise KeyboardInterrupt
            logger.warning("Interrupt received; finishing active SQLite commits and stopping cleanly...")
            stop_event.set()

        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_sigint)

    try:
        with HttpFetcher(
            proxy=proxy,
            retries=retries,
            pool_maxsize=max(4, workers + 2),
            workers=workers,
            show_progress=progress,
            stop_event=stop_event,
        ) as fetcher, TaskQueue(save_path / _DB_FILENAME) as queue:
            queue.reset_interrupted()

            # Guard against accidentally mixing different sources, resolutions, or
            # incompatible streaming post-processing configs inside the same save_dir.
            existing_meta = queue.get_meta()
            existing_counts = queue.summary()
            if existing_counts["total"] > 0 and existing_meta:
                prev_source = existing_meta.get("source")
                prev_res = existing_meta.get("resolution")
                if prev_source and prev_source != meta.name:
                    raise SelectionError(
                        f"Directory {save_path} already belongs to source {prev_source!r}, "
                        f"cannot mix with {meta.name!r}. Use a separate save_dir."
                    )
                if prev_res and prev_res != res_tag:
                    raise SelectionError(
                        f"Directory {save_path} already contains resolution {prev_res!r}, "
                        f"cannot mix with {res_tag!r}. Use a separate save_dir (e.g. "
                        f"{save_path.parent / res_tag})."
                    )

            pp_desc = _post_process_fingerprint(pp_config=pp_config, pp_callable=pp_callable)
            tw_file = processed_dir / "target_wave.npy"
            if (
                streaming_process
                and tw_file.is_file()
                and existing_meta.get("post_process") != pp_desc
            ):
                raise SelectionError(
                    f"Directory {save_path} already has processed spectra with "
                    f"post_process={existing_meta.get('post_process')}, which conflicts "
                    f"with requested post_process={pp_desc}. Use a new save_dir, keep "
                    f"the original wave_range/resample to resume, or run build_grid() "
                    f"with the desired wave_range/resample."
                )

            t_disc = time.monotonic()
            items = src.list_items(
                filters, res_tag, fetcher, meta_dir, refresh=refresh_index
            )
            queue.upsert_tasks(items, meta.name)
            merged_filters = _merge_filters(
                existing_meta.get("filters"),
                filters,
                has_existing_tasks=(existing_counts["total"] > 0),
            )
            queue.set_meta({
                "source": meta.name,
                "display_name": meta.display_name,
                "homepage": meta.homepage,
                "citations": list(meta.citations),
                "resolution": res_tag,
                "grid_family": getattr(src, "grid_family", None),
                "wave_frame": meta.wave_frame,
                "wave_air_threshold_aa": meta.wave_air_threshold_aa,
                "wave_frame_note": meta.wave_frame_note,
                "flux_quantity": meta.flux_quantity,
                "raw_flux_units": meta.raw_flux_units,
                "flux_units": meta.flux_units,
                "wavelength_units": meta.wavelength_units,
                "abundance_scale": meta.abundance_scale,
                "filters": merged_filters,
                "keep_raw": bool(keep_raw),
                "post_process": pp_desc,
            })

            item_ids = [it.task_id for it in items]
            runnable = queue.get_runnable(task_ids=item_ids, max_retries=max_task_retries)
            skipped = len(item_ids) - len(runnable)

            if progress:
                est_bytes = sum(it.expected_size for it in items if it.expected_size)
                size_note = f", est. {format_bytes(est_bytes)}" if est_bytes else ""
                _emit_status(
                    f"[queue] {meta.name} ({res_tag}): matched {len(item_ids)} file(s) "
                    f"({skipped} already done, {len(runnable)} to fetch{size_note}) "
                    f"in {time.monotonic() - t_disc:.1f}s"
                )

            if dry_run:
                counts = queue.summary(task_ids=item_ids)
                return DownloadSummary(
                    source=meta.name,
                    resolution=res_tag,
                    save_dir=save_path,
                    total=counts["total"],
                    done=counts["done"],
                    failed=counts["failed"],
                    pending=counts["pending"],
                    skipped=skipped,
                )

            # Fetch shared wavelength grid once (if the source uses one)
            shared_wave: np.ndarray | None = None
            if runnable or streaming_process:
                shared_wave = src.fetch_shared_wave(res_tag, fetcher, shared_dir)

            # Pre-compute target_wave if deterministic, or reuse an existing one from a resumed run
            target_wave_lock = threading.Lock()
            target_wave_box: dict[str, Any] = {"wave": None}
            if streaming_process:
                if tw_file.is_file():
                    target_wave_box["wave"] = np.load(tw_file)
                elif pp_config is not None:
                    tw = _compute_target_wave(
                        wave_spec=wave_spec_from_user(pp_config.resample),
                        wave_range=pp_config.wave_range,
                        native_wave=shared_wave,
                        fallback_range=meta.coverage if pp_config.resample is not None else None,
                    )
                    if tw is not None:
                        target_wave_box["wave"] = tw
                        _atomic_save_npy(tw_file, tw)

            tracker = TransferTracker()
            single_byte_mode = (
                progress
                and len(runnable) == 1
                and (runnable[0].expected_size is None or runnable[0].expected_size >= 5 * 1024 * 1024)
            )
            bar = None
            bar_lock = threading.Lock()
            ok_count = 0
            fail_count = 0
            last_postfix = 0.0
            last_fallback_log = time.monotonic()

            if progress and runnable and not single_byte_mode:
                try:
                    from tqdm.auto import tqdm
                    bar = tqdm(
                        total=len(runnable),
                        desc=f"{meta.name} ({res_tag})",
                        unit="file",
                        file=sys.stderr,
                        dynamic_ncols=True,
                    )
                except ImportError:
                    bar = None

            def _on_dl_bytes(n: int) -> None:
                nonlocal last_postfix, last_fallback_log
                tracker.add_bytes(n)
                if not progress or single_byte_mode:
                    return
                now = time.monotonic()
                with bar_lock:
                    if bar is not None:
                        if now - last_postfix >= 0.3:
                            last_postfix = now
                            bar.set_postfix_str(
                                f"{format_bytes(tracker.total_bytes)}, "
                                f"{format_rate(tracker.current_rate())}, "
                                f"fail={fail_count}"
                            )
                    elif now - last_fallback_log >= 3.0:
                        last_fallback_log = now
                        _emit_status(
                            f"  [download] {ok_count + fail_count}/{len(runnable)} files | "
                            f"{format_bytes(tracker.total_bytes)} | "
                            f"{format_rate(tracker.current_rate())} | "
                            f"elapsed={tracker.elapsed:.1f}s | fail={fail_count}"
                        )

            def _process_one(rec: TaskRecord) -> str:
                if stop_event.is_set():
                    return "interrupted"
                queue.mark_downloading(rec.task_id)
                raw_path = raw_dir / rec.filename
                item = _record_to_item(rec)
                try:
                    fetcher.download_file(
                        rec.url,
                        raw_path,
                        expected_size=rec.expected_size,
                        expected_format=item.extra.get("file_format", meta.file_format),
                        on_bytes=None if single_byte_mode else _on_dl_bytes,
                        progress_desc=f"{meta.name} {Path(rec.filename).name}" if single_byte_mode else None,
                    )
                    if streaming_process:
                        entries: list[dict[str, Any]] = []
                        for spec_params, wave, flux in src.iter_spectra(
                            raw_path, item, shared_wave, filters=filters
                        ):
                            if stop_event.is_set():
                                raise DownloadInterrupted("download interrupted by user")
                            _tw, log_flux = _apply_single_postprocess(
                                wave,
                                flux,
                                spec_params,
                                meta,
                                pp_config=pp_config,
                                pp_callable=pp_callable,
                                target_wave_box=target_wave_box,
                                target_wave_lock=target_wave_lock,
                                processed_dir=processed_dir,
                            )
                            rel_proc = f"processed/{_processed_filename(rec.task_id, spec_params)}"
                            _atomic_save_npy(save_path / rel_proc, log_flux)
                            entries.append({"params": spec_params, "path": rel_proc})

                        raw_rel = None if not keep_raw else f"raw/{rec.filename}"
                        queue.mark_done(
                            rec.task_id,
                            raw_path=raw_rel,
                            processed_entries=entries,
                        )
                        if not keep_raw:
                            raw_path.unlink(missing_ok=True)
                    else:
                        queue.mark_done(rec.task_id, raw_path=f"raw/{rec.filename}")
                    return "done"
                except DownloadInterrupted:
                    queue.mark_pending(rec.task_id)
                    return "interrupted"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Task failed [%s]: %s", rec.task_id, exc)
                    if progress:
                        _emit_status(f"  [failed] {rec.task_id}: {exc}")
                    queue.mark_failed(rec.task_id, str(exc))
                    return "failed"

            n_workers = max(1, min(int(workers), len(runnable))) if runnable else 1
            try:
                if runnable:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        futures = [pool.submit(_process_one, rec) for rec in runnable]
                        for fut in as_completed(futures):
                            outcome = fut.result()
                            with bar_lock:
                                if outcome == "interrupted":
                                    interrupted = True
                                elif outcome == "done":
                                    ok_count += 1
                                elif outcome == "failed":
                                    fail_count += 1
                                if bar is not None:
                                    bar.update(1)
                                    bar.set_postfix_str(
                                        f"{format_bytes(tracker.total_bytes)}, "
                                        f"{format_rate(tracker.current_rate())}, "
                                        f"fail={fail_count}"
                                    )
            finally:
                if bar is not None:
                    bar.close()

            if progress and runnable and not single_byte_mode:
                _emit_status(
                    f"[download] finished {ok_count}/{len(runnable)} ok, {fail_count} failed "
                    f"({format_bytes(tracker.total_bytes)} in {tracker.elapsed:.1f}s, "
                    f"avg {format_rate(tracker.avg_rate())})"
                )

            counts = queue.summary(task_ids=item_ids)

        hdf5_out: Path | None = None
        if build_hdf5 and not interrupted and counts["done"] > 0:
            if isinstance(build_hdf5, (str, Path)):
                h5_target = Path(build_hdf5)
            else:
                h5_target = save_path / f"{meta.name}_{res_tag}.h5"
            hdf5_out = build_grid(
                save_path,
                h5_target,
                register=register,
                overwrite=True,
                wave_range=None if streaming_process else (pp_config.wave_range if pp_config else None),
                resample=None if streaming_process else (pp_config.resample if pp_config else None),
                zero_policy=pp_config.zero_policy if pp_config else "floor",
                dtype=pp_config.dtype if pp_config else "float32",
                progress=progress,
            )

        return DownloadSummary(
            source=meta.name,
            resolution=res_tag,
            save_dir=save_path,
            total=counts["total"],
            done=counts["done"],
            failed=counts["failed"],
            pending=counts["pending"],
            skipped=skipped,
            interrupted=interrupted or stop_event.is_set(),
            hdf5_path=hdf5_out,
        )
    finally:
        if on_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)


# ---------------------------------------------------------------------------
# Weak-network fallback: export aria2c -i input file
# ---------------------------------------------------------------------------
def export_aria2(
    save_dir: str | Path,
    output: str | Path | None = None,
    *,
    include_failed: bool = True,
    proxy: str | None = None,
) -> Path:
    """Export unfinished tasks from SQLite into an ``aria2c -i`` download manifest.

    After running ``aria2c -i <manifest> -c -j 4``, re-running ``download_grid(...)``
    against the same ``save_dir`` will automatically pick up the downloaded files,
    validate them, run post-processing, and mark them ``done``.
    """
    if save_dir is None:
        raise ValueError("save_dir must be a valid download directory path.")
    save_path = Path(save_dir).expanduser().resolve()
    db_path = save_path / _DB_FILENAME
    if not db_path.is_file():
        raise FileNotFoundError(f"No download queue found at {db_path}")

    out_path = Path(output).expanduser().resolve() if output else (save_path / "aria2_downloads.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = save_path / "raw"
    shared_dir = save_path / "shared"

    with TaskQueue(db_path) as queue:
        run_meta = queue.get_meta()
        unfinished = queue.get_unfinished(
            include_failed=include_failed,
            resolution=run_meta.get("resolution"),
        )

    lines: list[str] = []

    # Include missing shared wavelength file (e.g. PHOENIX HiRes, BOSZ 2024 resam)
    source_name = run_meta.get("source")
    res_tag = run_meta.get("resolution")
    if source_name and res_tag:
        try:
            src = get_source(source_name)
        except Exception:  # noqa: BLE001
            src = None
        if src is not None and hasattr(src, "shared_wave_spec"):
            wave_spec_info = src.shared_wave_spec(res_tag)
            if wave_spec_info is not None:
                wave_url, wave_fname = wave_spec_info
                if not (shared_dir / wave_fname).is_file():
                    lines.append(wave_url)
                    lines.append(f"  dir={shared_dir.as_posix()}")
                    lines.append(f"  out={wave_fname}")
                    if proxy:
                        lines.append(f"  all-proxy={proxy}")
                    lines.append("")

    for rec in unfinished:
        lines.append(rec.url)
        lines.append(f"  dir={raw_dir.as_posix()}")
        lines.append(f"  out={rec.filename}")
        if proxy:
            lines.append(f"  all-proxy={proxy}")
        lines.append("")

    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers for build_grid() (must be top-level for spawn)
# ---------------------------------------------------------------------------
_BUILD_WORKER_STATE: dict[str, Any] = {}


def _canonicalize_params(p: Mapping[str, float]) -> dict[str, float]:
    """Map 'mh' -> 'feh' so SpecModel.get_flux(teff=..., logg=..., feh=...) works seamlessly."""
    return {("feh" if k == "mh" else k): float(v) for k, v in p.items()}


def _init_build_worker(
    source_name: str,
    saved_family: str | None,
    shared_wave: np.ndarray | None,
    target_wave: np.ndarray,
    wave_spec: WaveSpec | None,
    norm_wr: tuple[float, float] | None,
    active_raw_filters: Mapping[str, tuple[float, float]],
    explicit_canon_filters: Mapping[str, tuple[float, float]] | None,
    zero_policy: str,
    dtype: str,
) -> None:
    """Initialize per-worker state once per process (avoids re-pickling waves per file)."""
    src = get_source(source_name)
    if source_name == "allende2018" and saved_family:
        from .sources.allende2018 import Allende2018Source
        src = Allende2018Source(grid_family=saved_family)
    _BUILD_WORKER_STATE.clear()
    _BUILD_WORKER_STATE.update(
        src=src,
        shared_wave=shared_wave,
        target_wave=target_wave,
        wave_spec=wave_spec,
        norm_wr=norm_wr,
        active_raw_filters=active_raw_filters,
        explicit_canon_filters=explicit_canon_filters,
        zero_policy=zero_policy,
        dtype=dtype,
    )


def _run_build_worker(
    payload: tuple[TaskItem, str],
) -> list[tuple[dict[str, float], np.ndarray]]:
    """Decompress, parse, crop/resample and log-transform one raw file in a worker process."""
    item, raw_path_str = payload
    st = _BUILD_WORKER_STATE
    src = st["src"]
    shared_wave = st["shared_wave"]
    target_wave = st["target_wave"]
    wave_spec = st["wave_spec"]
    norm_wr = st["norm_wr"]
    active_raw_filters = st["active_raw_filters"]
    explicit_canon_filters = st["explicit_canon_filters"]
    zero_policy = st["zero_policy"]
    dtype = st["dtype"]

    out: list[tuple[dict[str, float], np.ndarray]] = []
    for spec_params, wave, flux in src.iter_spectra(
        Path(raw_path_str), item, shared_wave, filters=active_raw_filters
    ):
        cparams = _canonicalize_params(spec_params)
        if explicit_canon_filters is not None and not params_match(cparams, explicit_canon_filters):
            continue
        if norm_wr is not None:
            if wave_spec is not None and wave_spec.kind != "native":
                wave_use, flux_use = bracket_wave(wave, flux, norm_wr)
            else:
                m = (wave >= norm_wr[0]) & (wave <= norm_wr[1])
                wave_use, flux_use = wave[m], flux[m]
        else:
            wave_use, flux_use = wave, flux
        resampled = resample_spectrum(wave_use, flux_use, target_wave)
        log_flux = _to_log10_flux(resampled, zero_policy=zero_policy, dtype=dtype)
        out.append((cparams, log_flux))
    return out


# ---------------------------------------------------------------------------
# Single-writer, memory-safe HDF5 v2 assembly (with parallel raw decoding)
# ---------------------------------------------------------------------------
def build_grid(
    save_dir: str | Path,
    output_h5: str | Path | None = None,
    *,
    register: bool = False,
    model_id: str | None = None,
    overwrite: bool = False,
    filters: Mapping[str, tuple[float, float]] | None = None,
    wave_range: tuple[float, float] | None = None,
    resample: Mapping[str, Any] | WaveSpec | None = None,
    zero_policy: Literal["floor", "nan"] = "floor",
    dtype: str = "float32",
    workers: int | None = None,
    compression: Literal["gzip", "lzf", "none"] | None = "gzip",
    compression_level: int = 4,
    progress: bool = True,
) -> Path:
    """Safely merge completed spectra in ``save_dir`` into a SpecGrid HDF5 v2 file.

    Raw-file decompression/parsing/resampling can run in parallel across worker
    processes (``workers`` defaults to ``min(8, cpu_count)`` for larger
    single-spectrum grids), while all HDF5 writes occur strictly in the main
    process with bounded in-flight memory.
    When ``output_h5`` is omitted, writes to ``<config.grid_PATH>/<model_id>.h5``.
    """
    t0 = time.monotonic()

    norm_comp = None if compression is None else str(compression).strip().lower()
    if norm_comp in ("none", ""):
        norm_comp = None
    elif norm_comp not in ("gzip", "lzf"):
        raise ValueError(
            f"Unsupported HDF5 compression {compression!r}; expected 'gzip', 'lzf', or 'none'."
        )
    if norm_comp == "gzip" and not (0 <= int(compression_level) <= 9):
        raise ValueError(
            f"compression_level must be between 0 and 9 for gzip, got {compression_level}."
        )
    if workers is not None and int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    save_path = Path(save_dir).expanduser().resolve()
    db_path = save_path / _DB_FILENAME
    if not db_path.is_file():
        raise FileNotFoundError(f"No download queue found at {db_path}")

    with TaskQueue(db_path) as queue:
        run_meta = queue.get_meta()
        res_filter = run_meta.get("resolution")
        done_records = queue.get_done(resolution=res_filter)

    if not done_records:
        raise GridBuildError(f"No completed tasks found in {save_path}")

    source_name = run_meta.get("source") or done_records[0].source
    src = get_source(source_name)
    saved_family = run_meta.get("grid_family")
    if source_name == "allende2018" and saved_family:
        from .sources.allende2018 import Allende2018Source
        src = Allende2018Source(grid_family=saved_family)
    src_meta = src.meta
    res_tag = run_meta.get("resolution") or done_records[0].resolution
    grid_id = model_id or f"{src_meta.name}_{res_tag}"

    if output_h5 is None:
        out_path = (Path(config.grid_PATH).expanduser() / f"{grid_id}.h5").resolve()
    else:
        out_path = Path(output_h5).expanduser().resolve()
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output HDF5 already exists: {out_path} (pass overwrite=True)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_filters = {
        k: (float(v[0]), float(v[1]))
        for k, v in (run_meta.get("filters") or {}).items()
    }
    explicit_src_filters: dict[str, tuple[float, float]] | None = None
    explicit_canon_filters: dict[str, tuple[float, float]] | None = None
    if filters is not None:
        explicit_src_filters = {}
        explicit_canon_filters = {}
        for k, v in filters.items():
            rng = _normalize_range(v, k)
            if rng is None:
                continue
            src_k = "mh" if k == "feh" else k
            canon_k = "feh" if k == "mh" else k
            explicit_src_filters[src_k] = rng
            explicit_canon_filters[canon_k] = rng
    active_raw_filters = explicit_src_filters if explicit_src_filters is not None else saved_filters

    # Gather spectrum references: either lightweight processed .npy files or raw files
    tw_file = save_path / "processed" / "target_wave.npy"
    use_processed = any(bool(r.processed_entries) for r in done_records) and tw_file.is_file()

    entries: list[tuple[dict[str, float], Path | None, tuple[TaskRecord, Path] | None]] = []
    target_wave: np.ndarray | None = None
    shared_wave: np.ndarray | None = None
    wave_spec = wave_spec_from_user(resample)
    norm_wr = _normalize_range(wave_range, "wave_range") if wave_range is not None else None

    processed_regrid = False
    stored_wave: np.ndarray | None = None
    if use_processed:
        stored_wave = np.asarray(np.load(tw_file), dtype=np.float64)
        if norm_wr is not None or wave_spec is not None:
            tw = _compute_target_wave(
                wave_spec=wave_spec,
                wave_range=norm_wr,
                native_wave=stored_wave,
                fallback_range=(float(stored_wave[0]), float(stored_wave[-1])),
            )
            target_wave = tw if tw is not None else stored_wave
            processed_regrid = not (
                target_wave.shape == stored_wave.shape
                and np.allclose(target_wave, stored_wave, rtol=1e-12, atol=0)
            )
        else:
            target_wave = stored_wave
        for rec in done_records:
            for pe in rec.processed_entries:
                npy_path = save_path / pe["path"]
                if not npy_path.is_file():
                    continue
                cparams = _canonicalize_params(pe["params"])
                if explicit_canon_filters is not None and not params_match(cparams, explicit_canon_filters):
                    continue
                entries.append((cparams, npy_path, None))
    else:
        # Read from raw files (single-threaded)
        shared_dir = save_path / "shared"
        shared_files = list(shared_dir.glob("*")) if shared_dir.is_dir() else []
        if shared_files:
            with HttpFetcher(retries=1, show_progress=progress) as fetcher:
                shared_wave = src.fetch_shared_wave(res_tag, fetcher, shared_dir)
        scan_iter = done_records
        scan_bar = None
        if progress and done_records:
            try:
                from tqdm.auto import tqdm
                scan_bar = tqdm(
                    done_records,
                    desc=f"Scanning {src_meta.name}",
                    unit="file",
                    file=sys.stderr,
                    dynamic_ncols=True,
                )
                scan_iter = scan_bar
            except ImportError:
                scan_bar = None
        def _inspect_raw(
            raw_path: Path,
            item: TaskItem,
            *,
            need_wave: bool,
        ) -> tuple[list[dict[str, float]], np.ndarray | None]:
            if hasattr(src, "inspect_file"):
                return src.inspect_file(
                    raw_path, item, shared_wave, filters=active_raw_filters, need_wave=need_wave
                )
            if item.extra.get("multi_spectrum") != "true":
                if not need_wave:
                    return [dict(item.params)], None
                if shared_wave is not None:
                    return [dict(item.params)], shared_wave
                first = next(
                    iter(src.iter_spectra(raw_path, item, shared_wave, filters=active_raw_filters)),
                    None,
                )
                if first is None:
                    return [], None
                return [first[0]], first[1]
            # Fallback for custom multi-spectrum sources without inspect_file()
            params_list: list[dict[str, float]] = []
            wave_out: np.ndarray | None = None
            for spec_params, wave, _flux in src.iter_spectra(
                raw_path, item, shared_wave, filters=active_raw_filters
            ):
                if wave_out is None and need_wave:
                    wave_out = wave
                params_list.append(spec_params)
            return params_list, wave_out

        try:
            for rec in scan_iter:
                raw_path = save_path / (rec.raw_path or f"raw/{rec.filename}")
                if not raw_path.is_file():
                    continue
                item = _record_to_item(rec)
                params_list, wave = _inspect_raw(
                    raw_path, item, need_wave=(target_wave is None)
                )
                if target_wave is None and wave is not None:
                    tw = _compute_target_wave(
                        wave_spec=wave_spec,
                        wave_range=norm_wr,
                        native_wave=wave,
                        fallback_range=(float(wave[0]), float(wave[-1])),
                    )
                    target_wave = tw if tw is not None else np.asarray(wave, dtype=np.float64)
                for spec_params in params_list:
                    cparams = _canonicalize_params(spec_params)
                    if explicit_canon_filters is not None and not params_match(cparams, explicit_canon_filters):
                        continue
                    entries.append((cparams, None, (rec, raw_path)))
        finally:
            if scan_bar is not None:
                scan_bar.close()

    if not entries or target_wave is None:
        raise GridBuildError(f"No readable spectra found in {save_path}")

    # Determine interpolation axes (>=2 unique values) vs fixed parameters (1 unique value)
    preferred_order = ("teff", "logg", "feh", "alpha", "cm", "vmicro")
    all_keys = [k for k in preferred_order if all(k in e[0] for e in entries)]
    for k in sorted(entries[0][0].keys()):
        if k not in all_keys and all(k in e[0] for e in entries):
            all_keys.append(k)

    axis_names: list[str] = []
    axes: dict[str, np.ndarray] = {}
    index_maps: dict[str, dict[float, int]] = {}
    fixed_params: dict[str, float] = {}

    for key in all_keys:
        vals = np.unique([_canonical_axis_key(e[0][key]) for e in entries])
        if vals.size >= 2:
            axis_names.append(key)
            axes[key] = vals.astype(np.float64)
            index_maps[key] = {_canonical_axis_key(v): i for i, v in enumerate(vals)}
        elif vals.size == 1:
            fixed_params[key] = float(vals[0])

    if not axis_names:
        raise GridBuildError(
            "Every parameter axis has only 1 unique value; widen at least one range to build a grid."
        )

    grid_shape = tuple(axes[k].size for k in axis_names)
    n_wave = int(target_wave.size)
    out_dtype = np.dtype(dtype)
    chunk_wave = min(n_wave, 65536)
    chunks = (1,) * len(grid_shape) + (chunk_wave,)

    tmp_h5 = out_path.with_name(out_path.name + ".tmp")
    if tmp_h5.exists():
        tmp_h5.unlink()

    valid_mask = np.zeros(grid_shape, dtype=bool)
    grid_parameters = {k: np.full(grid_shape, np.nan, dtype=np.float64) for k in axis_names}

    # Deduplicate raw file tasks up front and choose worker count
    raw_tasks: list[tuple[TaskRecord, Path]] = []
    if not use_processed:
        seen_raw_paths: set[Path] = set()
        for _params, _npy, raw_info in entries:
            assert raw_info is not None
            rec, raw_path = raw_info
            if raw_path not in seen_raw_paths:
                seen_raw_paths.add(raw_path)
                raw_tasks.append((rec, raw_path))

    has_multi_spectrum = any(
        rec.extra.get("multi_spectrum") == "true" for rec, _ in raw_tasks
    )
    if use_processed or has_multi_spectrum or len(raw_tasks) < 2:
        eff_workers = 1
    elif workers is None:
        eff_workers = min(8, os.cpu_count() or 1) if len(raw_tasks) >= 16 else 1
    else:
        eff_workers = max(1, min(int(workers), len(raw_tasks)))

    comp_label = f"gzip:{int(compression_level)}" if norm_comp == "gzip" else (norm_comp or "none")
    if progress:
        _emit_status(
            f"[build] Assembling {grid_id} -> {out_path} "
            f"(axes={axis_names}, shape={grid_shape}, n_wave={n_wave}, "
            f"spectra={len(entries)}, workers={eff_workers}, compression={comp_label})"
        )

    write_bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            write_bar = tqdm(
                total=len(entries),
                desc=f"Building {out_path.name}",
                unit="spec",
                file=sys.stderr,
                dynamic_ncols=True,
            )
        except ImportError:
            write_bar = None

    flux_dset_kwargs: dict[str, Any] = {
        "shape": grid_shape + (n_wave,),
        "dtype": out_dtype,
        "fillvalue": np.nan,
        "chunks": chunks,
    }
    if norm_comp == "gzip":
        flux_dset_kwargs.update(
            compression="gzip",
            compression_opts=int(compression_level),
            shuffle=True,
        )
    elif norm_comp == "lzf":
        flux_dset_kwargs.update(compression="lzf", shuffle=True)

    try:
        with h5py.File(tmp_h5, "w") as h5:
            h5.create_dataset("wave", data=target_wave)
            flux_dset = h5.create_dataset("flux_tensor", **flux_dset_kwargs)

            seen_params: dict[tuple[int, ...], dict[str, float]] = {}

            def _record_index(idx: tuple[int, ...], params_map: dict[str, float]) -> bool:
                """Return False if an identical duplicate node was already written; raise on collision."""
                if idx in seen_params:
                    prev = seen_params[idx]
                    if any(
                        not np.isclose(prev[k], params_map[k], rtol=1e-6, atol=1e-9)
                        for k in axis_names
                    ):
                        raise GridBuildError(
                            f"Parameter rounding collision at grid index {idx}: "
                            f"{prev} vs {params_map}"
                        )
                    return False
                seen_params[idx] = params_map
                return True

            def _write_spectrum(cparams: dict[str, float], log_flux: np.ndarray) -> None:
                idx = tuple(index_maps[k][_canonical_axis_key(cparams[k])] for k in axis_names)
                if not _record_index(idx, cparams):
                    if write_bar is not None:
                        write_bar.update(1)
                    return
                flux_dset[idx] = log_flux
                valid_mask[idx] = bool(np.all(np.isfinite(log_flux)))
                for k in axis_names:
                    grid_parameters[k][idx] = cparams[k]
                if write_bar is not None:
                    write_bar.update(1)

            if use_processed:
                assert stored_wave is not None
                for params, npy_path, _ in entries:
                    idx = tuple(index_maps[k][_canonical_axis_key(params[k])] for k in axis_names)
                    if not _record_index(idx, params):
                        if write_bar is not None:
                            write_bar.update(1)
                        continue
                    arr = np.asarray(np.load(npy_path), dtype=np.float64)
                    if arr.size != stored_wave.size:
                        raise GridBuildError(
                            f"{npy_path}: spectrum length {arr.size} != stored wave {stored_wave.size}"
                        )
                    if processed_regrid:
                        lin_all = np.power(10.0, arr)
                        if norm_wr is not None:
                            if wave_spec is not None and wave_spec.kind != "native":
                                w_use, lin_flux = bracket_wave(stored_wave, lin_all, norm_wr)
                            else:
                                m = (stored_wave >= norm_wr[0]) & (stored_wave <= norm_wr[1])
                                w_use, lin_flux = stored_wave[m], lin_all[m]
                        else:
                            w_use, lin_flux = stored_wave, lin_all
                        resampled = resample_spectrum(w_use, lin_flux, target_wave)
                        arr_out = _to_log10_flux(
                            resampled, zero_policy=zero_policy, dtype=dtype
                        )
                    else:
                        arr_out = np.asarray(arr, dtype=out_dtype)
                    flux_dset[idx] = arr_out
                    valid_mask[idx] = bool(np.all(np.isfinite(arr_out)))
                    for k in axis_names:
                        grid_parameters[k][idx] = params[k]
                    if write_bar is not None:
                        write_bar.update(1)
            elif eff_workers > 1:
                # Parallel raw decompression/parsing/resampling; single main-process HDF5 writer
                # with bounded in-flight tasks to keep RAM O(workers * n_wave).
                max_in_flight = eff_workers * 2
                task_iter = iter(raw_tasks)
                with ProcessPoolExecutor(
                    max_workers=eff_workers,
                    initializer=_init_build_worker,
                    initargs=(
                        source_name,
                        saved_family,
                        shared_wave,
                        target_wave,
                        wave_spec,
                        norm_wr,
                        active_raw_filters,
                        explicit_canon_filters,
                        zero_policy,
                        dtype,
                    ),
                ) as pool:
                    pending = set()

                    def _submit_next() -> bool:
                        try:
                            rec, raw_path = next(task_iter)
                        except StopIteration:
                            return False
                        pending.add(
                            pool.submit(_run_build_worker, (_record_to_item(rec), str(raw_path)))
                        )
                        return True

                    for _ in range(max_in_flight):
                        if not _submit_next():
                            break

                    while pending:
                        done_futs, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            for cparams, log_flux in fut.result():
                                _write_spectrum(cparams, log_flux)
                            _submit_next()
            else:
                # Stream raw files once per file (handles multi-spectrum archives in O(1) RAM)
                for rec, raw_path in raw_tasks:
                    item = _record_to_item(rec)
                    for spec_params, wave, flux in src.iter_spectra(
                        raw_path, item, shared_wave, filters=active_raw_filters
                    ):
                        cparams = _canonicalize_params(spec_params)
                        if explicit_canon_filters is not None and not params_match(cparams, explicit_canon_filters):
                            continue
                        if norm_wr is not None:
                            if wave_spec is not None and wave_spec.kind != "native":
                                wave_use, flux_use = bracket_wave(wave, flux, norm_wr)
                            else:
                                m = (wave >= norm_wr[0]) & (wave <= norm_wr[1])
                                wave_use, flux_use = wave[m], flux[m]
                        else:
                            wave_use, flux_use = wave, flux
                        resampled = resample_spectrum(wave_use, flux_use, target_wave)
                        log_flux = _to_log10_flux(
                            resampled, zero_policy=zero_policy, dtype=dtype
                        )
                        _write_spectrum(cparams, log_flux)

            h5.create_dataset("valid_mask", data=valid_mask)
            for k in axis_names:
                h5.create_dataset(f"axes/{k}", data=axes[k])
            gp_group = h5.create_group("grid_parameters")
            for k, arr in grid_parameters.items():
                gp_group.create_dataset(k, data=arr)

            h5.attrs["axis_names"] = [str(n) for n in axis_names]
            h5.attrs["format_version"] = 2

            wave_range_meta = [float(target_wave[0]), float(target_wave[-1])]
            axes_range_meta = {
                k: [float(axes[k][0]), float(axes[k][-1])] for k in axis_names
            }
            grid_hash = hashlib.sha256(
                json.dumps(
                    {
                        "source": src_meta.name,
                        "resolution": res_tag,
                        "axis_names": axis_names,
                        "axes": {k: [round(float(v), 6) for v in axes[k]] for k in axis_names},
                        "wave_range": [round(wave_range_meta[0], 6), round(wave_range_meta[1], 6)],
                        "n_wave": n_wave,
                        "n_valid": int(valid_mask.sum()),
                        "fixed_parameters": fixed_params,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()

            metadata = {
                "id": grid_id,
                "kind": "archive",
                "source": src_meta.name,
                "archive": src_meta.name,
                "resolution": res_tag,
                "homepage": src_meta.homepage,
                "citations": list(src_meta.citations),
                "reference": src_meta.citations[0] if src_meta.citations else "",
                "flux_scale": "log10",
                "flux_units": src_meta.flux_units,
                "flux_quantity": src_meta.flux_quantity,
                "flux_kind": "surface",
                "raw_flux_units": src_meta.raw_flux_units,
                "wavelength_units": src_meta.wavelength_units,
                "wave_medium": src_meta.wave_frame,
                "wave_frame": src_meta.wave_frame,
                "wave_air_threshold_aa": src_meta.wave_air_threshold_aa,
                "wave_frame_note": src_meta.wave_frame_note,
                "wave_sampling": _detect_sampling(target_wave),
                "wave_range": wave_range_meta,
                "axes_range": axes_range_meta,
                "abundance_scale": src_meta.abundance_scale,
                "storage": "dense",
                "fixed_parameters": fixed_params,
                "n_nodes": int(valid_mask.size),
                "n_valid": int(valid_mask.sum()),
                "grid_hash": grid_hash,
                "is_derived": False,
                "creation_date": datetime.datetime.now().isoformat(),
            }
            for k, v in metadata.items():
                if v is None:
                    continue
                h5.attrs[k] = _encode_attr(v)

        os.replace(tmp_h5, out_path)
    except Exception:
        tmp_h5.unlink(missing_ok=True)
        raise
    finally:
        if write_bar is not None:
            write_bar.close()

    if register:
        _register_grid(grid_id, out_path, src_meta, res_tag)

    elapsed = time.monotonic() - t0
    h5_size = out_path.stat().st_size if out_path.is_file() else 0
    if progress:
        reg_note = f", registered as '{grid_id}'" if register else ""
        _emit_status(
            f"[build] Done: {out_path} ({format_bytes(h5_size)}, "
            f"shape={grid_shape}, valid={int(valid_mask.sum())}/{int(valid_mask.size)}, "
            f"elapsed={elapsed:.1f}s{reg_note})"
        )
    logger.info("Built HDF5 grid: %s (shape=%s, n_wave=%d, valid=%d/%d)",
                out_path, grid_shape, n_wave, int(valid_mask.sum()), int(valid_mask.size))
    return out_path


def _register_grid(grid_id: str, target: Path, src_meta: SourceMeta, res_tag: str) -> None:
    try:
        from .. import registry

        reg = registry.get_registry()
        reg.register_h5(target, model_id=grid_id, overwrite=True, autosave=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not register %s in ModelRegistry: %s", grid_id, exc)
