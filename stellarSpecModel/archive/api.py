"""End-to-end orchestration: select -> discover -> download -> build -> register."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .. import config, registry
from ..grid import SpecGrid
from ..excepts import (
    ConfirmationRequired,
    DownloadError,
    GridBuildError,
    SelectionError,
)
from .base import DownloadPlan, format_bytes
from .cache import CacheStore
from .http import HttpFetcher, checksum_file
from .registry import describe_archive, get_adapter, list_archives
from ..preprocess.builder import PREPROCESS_VERSION, GridBuilder
from ..preprocess.wave import wave_spec_from_user

logger = logging.getLogger(__name__)

__all__ = [
    'from_archive', 'list_archives', 'describe_archive', 'get_adapter',
]


class DownloadCancelled(Exception):
    """Raised when the interactive confirmation is declined."""


def from_archive(
    archive: str,
    *,
    teff: tuple[float, float] | None = None,
    logg: tuple[float, float] | None = None,
    metallicity: tuple[float, float] | None = None,
    feh: tuple[float, float] | None = None,
    alpha: float | None = None,
    carbon: float | None = None,
    nitrogen: float | None = None,
    microturbulence: float | None = None,
    resolution: str | None = None,
    wave_range: tuple[float, float] | None = None,
    resample: dict | None = None,
    download: bool = True,
    cache_dir: str | Path | None = None,
    grid_dir: str | Path | None = None,
    overwrite: bool = False,
    allow_partial: bool = True,
    allow_large: bool = False,
    allow_full: bool = False,
    confirm=None,
    progress: bool = True,
    snapshot: str | None = None,
    zero_policy: str = 'floor',
    offline: bool = False,
    workers: int = 6,
    refresh: bool = False,
    hash_files: bool | None = None,
    max_bytes: int | None = None,
    grid_cls=None,
    plan_only: bool = False,
    fetch_only: bool = False,
):
    """Build (or load) an interpolatable grid from a public archive.

    Parameters are intentionally close to ``SpecModel.get_flux``: the resulting
    grid has ``teff``, ``logg`` and ``feh`` interpolation axes.

    ``metallicity`` is an alias of ``feh``.  Secondary parameters
    (``alpha``, ``carbon``, ``nitrogen``, ``microturbulence``) are *fixed* for
    one grid; multi-value families are a future v2 feature.

    Large downloads require confirmation: pass ``confirm=callable`` (the CLI
    does this interactively) or ``allow_large=True``.
    """
    adapter = get_adapter(archive)
    spec = adapter.spec
    grid_cls = grid_cls or SpecGrid

    if metallicity is not None and feh is not None:
        raise SelectionError("pass only one of 'metallicity' and 'feh'")

    ranges = {}
    if teff is not None:
        ranges['teff'] = _pair(teff, 'teff')
    if logg is not None:
        ranges['logg'] = _pair(logg, 'logg')
    metal = feh if feh is not None else metallicity
    if metal is not None:
        ranges['feh'] = _pair(metal, 'metallicity')

    fixed = {}
    if alpha is not None:
        fixed['alpha'] = float(alpha)
    if carbon is not None:
        fixed['carbon'] = float(carbon)
    if nitrogen is not None:
        fixed['nitrogen'] = float(nitrogen)
    if microturbulence is not None:
        fixed['vmicro'] = float(microturbulence)

    if not ranges and not allow_full:
        raise SelectionError(
            "refusing to build a whole archive by default.  Pass at least one "
            "of teff=, logg=, metallicity= (or allow_full=True if you really "
            "want the full grid).  Use describe_archive() to inspect the "
            "available parameter ranges."
        )

    selection = adapter.normalize_selection(ranges, fixed, resolution)
    cache = CacheStore(cache_dir, spec.name, spec.release)
    fetcher = HttpFetcher(offline=offline, workers=workers)

    digest = _selection_digest(selection)
    cache_name = f"{selection.resolution}-{digest}"
    manifest = None if refresh else cache.load_manifest(cache_name)
    if manifest is None:
        with cache.lock(cache_name):
            manifest = cache.load_manifest(cache_name) if not refresh else None
            if manifest is None:
                logger.info("Discovering %s (%s) ...", spec.name, selection.resolution)
                manifest = adapter.discover(selection, cache, fetcher)
                cache.save_manifest(cache_name, manifest)

    plan = _make_plan(adapter, cache, selection, manifest)
    if plan_only:
        return plan
    logger.info("Download plan:\n%s", plan.summary())

    if fetch_only:
        _check_confirmation(plan, confirm, allow_large)
        if download:
            return _fetch_missing(adapter, cache, fetcher, plan, progress=progress,
                                  hash_files=hash_files)
        missing = [f for f in plan.files if not cache.is_cached(f)]
        if missing:
            raise DownloadError(
                f"{len(missing)} file(s) are not cached and download=False."
            )
        return {f.key: cache.path_for(f) for f in plan.files}

    wave_spec = wave_spec_from_user(resample)
    if wave_spec is None:
        adapter_resample = adapter.default_resample(selection)
        if adapter_resample is not None:
            wave_spec = wave_spec_from_user(dict(adapter_resample))

    grid_id = _grid_id(spec, selection, manifest, wave_spec)
    target_dir = Path(grid_dir or config.grid_PATH).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{grid_id}.h5"

    if target.exists() and not overwrite:
        logger.info("Grid already exists, loading: %s", target)
        loaded = grid_cls.from_hdf5(target, lazy=False)
        _register(grid_id, target, spec, manifest,
                  _grid_hash(manifest, selection, wave_spec),
                  loaded.metadata.get('snapshot',
                                      snapshot or (manifest.created[:10] if manifest.created else _today())))
        return loaded

    if download:
        _check_confirmation(plan, confirm, allow_large)
        paths = _fetch_missing(adapter, cache, fetcher, plan, progress=progress,
                               hash_files=hash_files)
    else:
        missing = [f for f in plan.files if not cache.is_cached(f)]
        if missing:
            raise DownloadError(
                f"{len(missing)} file(s) are not cached and download=False. "
                f"Run with download=True once, or fetch them manually into "
                f"{cache.raw_dir}"
            )
        paths = {f.key: cache.path_for(f) for f in plan.files}

    native_wave = None
    if wave_spec is None or wave_spec.kind == 'native':
        native_wave = adapter.common_wave(selection, cache, fetcher)

    builder = GridBuilder(
        spec, selection,
        wave_spec=wave_spec,
        wave_range=_pair(wave_range, 'wave_range') if wave_range else None,
        native_wave=native_wave,
        zero_policy=zero_policy,
        max_bytes=max_bytes,
        expected_total=len(plan.files),
    )
    _read_into(builder, adapter, plan, paths, cache, fetcher, selection, progress)
    grid = builder.build()

    snapshot_label = snapshot or (manifest.created[:10] if manifest.created else _today())
    grid.metadata.update({
        'id': grid_id,
        'manifest_hash': manifest.fingerprint,
        'grid_hash': _grid_hash(manifest, selection, wave_spec),
        'archive_revision': snapshot_label,
        'snapshot': snapshot_label,
    })

    if not allow_partial and not bool(grid.valid_mask.all()):
        missing = int(grid.valid_mask.size - grid.valid_mask.sum())
        raise GridBuildError(
            f"selection leaves {missing} invalid node(s) (archive holes); "
            f"pass allow_partial=True to keep them as NaN, or narrow the range"
        )

    if target.exists() and overwrite:
        target.unlink()

    grid.to_hdf5(target, format_version=2)
    _write_provenance(target, manifest, spec, grid, cache)
    _register(grid_id, target, spec, manifest, grid.metadata['grid_hash'],
              grid.metadata['snapshot'])
    logger.info("Wrote %s (%s)", target, format_bytes(target.stat().st_size))
    return grid


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pair(value, name: str) -> tuple[float, float]:
    try:
        low, high = value
    except (TypeError, ValueError) as exc:
        raise SelectionError(f"{name} must be a (min, max) pair, got {value!r}") from exc
    low, high = float(low), float(high)
    return (low, high) if low <= high else (high, low)


def _selection_digest(selection) -> str:
    payload = json.dumps(selection.as_dict(), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def _make_plan(adapter, cache: CacheStore, selection, manifest) -> DownloadPlan:
    total = 0
    cached = 0
    for remote in manifest.files:
        size = remote.size or adapter.estimate_file_size(remote) or 0
        if cache.is_cached(remote):
            cached += 1
        else:
            total += size
    return DownloadPlan(
        archive=adapter.spec.name,
        release=adapter.spec.release,
        selection=selection,
        files=manifest.files,
        estimated_bytes=total,
        cached_files=cached,
    )


def _check_confirmation(plan: DownloadPlan, confirm, allow_large: bool) -> None:
    if confirm is not None:
        if not confirm(plan):
            raise DownloadCancelled("download cancelled by the user")
        return
    if plan.estimated_bytes > config.DOWNLOAD_WARN_BYTES and not allow_large:
        raise ConfirmationRequired(
            "This download is larger than "
            f"{format_bytes(config.DOWNLOAD_WARN_BYTES)} "
            f"({format_bytes(plan.estimated_bytes)} for {plan.n_files} files). "
            "Pass confirm=callable (the CLI prompts) or allow_large=True.",
            plan=plan,
        )


def _fetch_missing(adapter, cache: CacheStore, fetcher: HttpFetcher,
                   plan: DownloadPlan, *, progress: bool, hash_files: bool | None):
    missing = [remote for remote in plan.files if not cache.is_cached(remote)]
    jobs = [(remote.url, cache.path_for(remote)) for remote in missing]
    # Only exact sizes known from the listing are used as integrity checks;
    # adapter estimates are for the pre-download warning only.
    sizes = [remote.size for remote in missing]
    checksums = [remote.checksum for remote in missing]

    progress_cb = None
    bar = None
    if progress and missing:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(missing), desc='Downloading', unit='file')
            progress_cb = lambda done, total: bar.update(1)  # noqa: E731
        except ImportError:
            def progress_cb(done, total):
                if done % 100 == 0 or done == total:
                    print(f"  downloaded {done}/{total}")

    if missing:
        try:
            fetcher.download_many(jobs, expected_sizes=sizes, checksums=checksums,
                                  progress=progress_cb)
        finally:
            if bar is not None:
                bar.close()

    for remote in missing:
        path = cache.path_for(remote)
        entry = {
            'size': path.stat().st_size,
            'fetched_at': datetime.now(timezone.utc).isoformat(),
        }
        do_hash = hash_files if hash_files is not None else entry['size'] <= 8 * 1024 ** 2
        if do_hash:
            entry['sha256'] = checksum_file(path, 'sha256')
        cache.record(remote.key, **entry)
    cache.save_state()
    return {remote.key: cache.path_for(remote) for remote in plan.files}


def _read_into(builder: GridBuilder, adapter, plan: DownloadPlan, paths, cache,
               fetcher, selection, progress: bool) -> None:
    files = plan.files
    iterator = files
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(files, desc='Reading spectra', unit='file')
        except ImportError:
            pass
    for remote in iterator:
        path = paths[remote.key]
        for raw in adapter.read(remote, path, cache=cache, fetcher=fetcher,
                                selection=selection):
            builder.add(raw)


def _grid_id(spec, selection, manifest, wave_spec) -> str:
    parts = [spec.name, spec.release.replace('/', '_'), selection.resolution]
    for key, (low, high) in selection.ranges.items():
        if abs(high - low) < 1e-9:
            parts.append(f"{key}{low:+.2f}")
    for key in ('feh', 'alpha', 'carbon', 'nitrogen', 'vmicro'):
        if key in selection.fixed:
            parts.append(f"{key}{selection.fixed[key]:+.2f}")
    payload = json.dumps({
        'selection': selection.as_dict(),
        'manifest': manifest.fingerprint,
        'preprocess': PREPROCESS_VERSION,
        'wave': None if wave_spec is None else [wave_spec.kind, str(wave_spec.value)],
    }, sort_keys=True, separators=(',', ':'))
    parts.append(hashlib.sha256(payload.encode('utf-8')).hexdigest()[:8])
    return '-'.join(parts)


def _grid_hash(manifest, selection, wave_spec) -> str:
    payload = json.dumps({
        'manifest': manifest.fingerprint,
        'selection': selection.as_dict(),
        'preprocess': PREPROCESS_VERSION,
        'wave': None if wave_spec is None else [wave_spec.kind, str(wave_spec.value)],
    }, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _write_provenance(path: Path, manifest, spec, grid, cache=None) -> None:
    import h5py
    import numpy as np

    try:
        with h5py.File(path, 'r+') as handle:
            group = handle.create_group('provenance')
            group.attrs['archive'] = spec.name
            group.attrs['release'] = spec.release
            group.attrs['manifest_fingerprint'] = manifest.fingerprint
            group.attrs['manifest_created'] = manifest.created
            group.attrs['snapshot'] = grid.metadata.get('snapshot', '')

            files = group.create_group('files')
            files.create_dataset('key', data=np.array([f.key for f in manifest.files],
                                                       dtype=h5py.string_dtype()))
            files.create_dataset('url', data=np.array([f.url for f in manifest.files],
                                                       dtype=h5py.string_dtype()))
            state = cache.state if cache is not None else {}
            sizes = []
            hashes = []
            for remote in manifest.files:
                entry = state.get(remote.key, {})
                sizes.append(int(entry.get('size') or remote.size or 0))
                hashes.append(str(entry.get('sha256', '')))
            files.create_dataset('size', data=np.array(sizes, dtype=np.int64))
            files.create_dataset('sha256', data=np.array(hashes,
                                                          dtype=h5py.string_dtype()))
    except Exception as exc:  # noqa: BLE001 - provenance must not destroy a valid grid
        logger.warning("Could not write provenance to %s: %s", path, exc)


def _register(grid_id: str, target: Path, spec, manifest, grid_hash, snapshot) -> None:
    try:
        reg = registry.get_registry()
        metadata = {
            'archive': spec.name,
            'release': spec.release,
            'homepage': spec.homepage,
            'doi': spec.doi or '',
            'license': spec.license,
            'citations': list(spec.citations),
            'snapshot': snapshot,
        }
        if reg.exists(grid_id):
            reg.update(grid_id, {
                'status': 'available',
                'filename': target.name,
                'path': str(target.parent),
                'metadata': metadata,
                'manifest_hash': manifest.fingerprint,
                'grid_hash': grid_hash,
            })
        else:
            reg.add_archive(
                model_id=grid_id,
                filename=target.name,
                metadata=metadata,
                archive=spec.name,
                release=spec.release,
                manifest_hash=manifest.fingerprint,
                grid_hash=grid_hash,
            )
            reg.update(grid_id, {'path': str(target.parent)})
        reg.save()
    except Exception as exc:  # noqa: BLE001 - registry must not break the build
        logger.warning("Could not register %s in the model registry: %s", grid_id, exc)
