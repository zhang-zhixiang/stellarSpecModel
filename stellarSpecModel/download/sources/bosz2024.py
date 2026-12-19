"""BOSZ 2024 synthetic stellar spectra (Mészáros et al. 2024, MAST HLSP)."""

from __future__ import annotations

import gzip
import io
import os
import re
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...excepts import DiscoveryError, ParseError
from . import SourceMeta, TaskItem, params_match, select_resolution_tier

_BASE = "https://archive.stsci.edu/hlsps/bosz/bosz2024"
_METALS: tuple[float, ...] = tuple(round(-2.50 + 0.25 * i, 2) for i in range(14))  # -2.50..+0.75

_NAME_RE = re.compile(
    r"^bosz2024_(mp|ms|ap)_t(\d{4,5})_g([+-]\d\.\d)_m([+-]\d\.\d\d)"
    r"_a([+-]\d\.\d\d)_c([+-]\d\.\d\d)_v(\d)_r(\d+|orig)_(resam|noresam|lineid)\.txt\.gz$"
)
_CURL_RE = re.compile(r'--output "([^"]+)" "([^"]+)"')

_RESOLUTIONS: dict[int, str] = {
    500: "r500",
    1000: "r1000",
    2000: "r2000",
    5000: "r5000",
    10000: "r10000",
    20000: "r20000",
    50000: "r50000",
    500000: "rorig",
}


def _cached_text(url: str, cache_file: Path, fetcher, *, refresh: bool) -> str:
    if cache_file.is_file() and not refresh:
        return cache_file.read_text(encoding="utf-8", errors="replace")
    text = fetcher.get_text(url, allow_404=False)
    if text is None:
        raise DiscoveryError(f"BOSZ 2024 bulk script not found: {url}")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, cache_file)
    return text


def _prefer_marcs(items: list[TaskItem]) -> list[TaskItem]:
    """Deduplicate the 7500-8000 K MARCS/ATLAS9 overlap, preferring MARCS."""
    rank = {"mp": 0, "ms": 0, "ap": 1}
    best: dict[tuple, TaskItem] = {}
    for item in items:
        key = tuple(
            round(item.params[k], 6)
            for k in ("teff", "logg", "mh", "alpha", "cm", "vmicro")
        )
        atmos = item.extra.get("atmosphere", "ap")
        if key not in best or rank.get(atmos, 9) < rank.get(best[key].extra.get("atmosphere", "ap"), 9):
            best[key] = item
    return list(best.values())


class BOSZ2024Source:
    """BOSZ 2024 synthetic spectral library via MAST HLSP."""

    meta = SourceMeta(
        name="bosz2024",
        display_name="BOSZ 2024 Synthetic Stellar Spectra (MAST HLSP)",
        homepage="https://archive.stsci.edu/hlsp/bosz",
        citations=(
            "Mészáros et al. 2024, A&A 688, A197",
            "Bohlin et al. 2017, AJ 153, 234",
        ),
        wave_frame="mixed",
        wave_air_threshold_aa=2000.0,
        wave_frame_note=(
            "Vacuum for lambda < 2000 A; air for lambda >= 2000 A "
            "(H-alpha at 6562.82 A; convert only lambda >= 2000 A when unifying to vacuum)."
        ),
        flux_quantity="surface_flux_flambda",
        raw_flux_units="Eddington flux H in erg/s/cm^2/AA (converted F = 4*pi*H)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[M/H]",
        coverage=(500.0, 320000.0),
        resolutions=_RESOLUTIONS,
        default_resolution=50000,
        file_format="gzip",
        param_info={
            "teff": "2800..16000 K (MARCS 2800-8000, ATLAS9 7500-16000)",
            "logg": "-0.5..5.5 dex (step 0.5, Teff-dependent lower limit)",
            "mh": "-2.50..+0.75 step 0.25 ([M/H])",
            "alpha": "[-0.25, 0.0, +0.25, +0.50] (default 0.0)",
            "cm": "[-0.75, -0.50, -0.25, 0.0, +0.25, +0.50] (default 0.0)",
            "vmicro": "[0, 1, 2, 4] km/s (default 2.0)",
        },
    )

    def select_resolution(self, target: int | str | None) -> str:
        return select_resolution_tier(
            self.meta.resolutions, self.meta.default_resolution, target
        )

    @staticmethod
    def parse_filename(relative: str) -> tuple[dict[str, float], dict[str, str]] | None:
        name = relative.rsplit("/", 1)[-1]
        match = _NAME_RE.match(name)
        if match is None:
            return None
        atmos, teff, logg, metal, alpha, carbon, vmicro, insbroad, product = match.groups()
        if product == "lineid":
            return None
        params = {
            "teff": float(teff),
            "logg": float(logg),
            "mh": float(metal),
            "alpha": float(alpha),
            "cm": float(carbon),
            "vmicro": float(vmicro),
        }
        extra = {
            "atmosphere": atmos,
            "product": product,
            "insbroad": insbroad,
        }
        return params, extra

    def list_items(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool = False,
    ) -> list[TaskItem]:
        # Default secondary composition axes to solar / vmicro=2 to prevent 336x4 explosion
        effective_filters = dict(filters)
        effective_filters.setdefault("alpha", (0.0, 0.0))
        effective_filters.setdefault("cm", (0.0, 0.0))
        effective_filters.setdefault("vmicro", (2.0, 2.0))

        mh_lo, mh_hi = effective_filters.get("mh", (-2.50, 0.75))
        metals = [f"m{v:+.2f}" for v in _METALS if mh_lo - 1e-6 <= v <= mh_hi + 1e-6]
        if not metals:
            raise DiscoveryError(
                f"mh range [{mh_lo}, {mh_hi}] does not overlap BOSZ 2024 [{min(_METALS)}, {max(_METALS)}]"
            )

        targets: list[tuple[str, Path, bool]] = [
            (
                f"{_BASE}/download_scripts/hlsp_bosz_bosz2024_sim_{resolution}_{metal}_v1_bulkdl.sh",
                meta_dir / f"bosz2024_{resolution}_{metal}_bulkdl.sh",
                False,
            )
            for metal in metals
        ]
        if hasattr(fetcher, "fetch_texts"):
            fetched = fetcher.fetch_texts(
                targets,
                desc=f"BOSZ2024 ({resolution}) index",
                refresh=refresh,
            )
        else:
            fetched = {
                cache_file: _cached_text(url, cache_file, fetcher, refresh=refresh)
                for url, cache_file, _ in targets
            }

        items: list[TaskItem] = []
        for _url, cache_file, _ in targets:
            text = fetched.get(cache_file)
            if not text:
                continue
            for rel, file_url in _CURL_RE.findall(text):
                parsed = self.parse_filename(rel)
                if parsed is None:
                    continue
                params, extra = parsed
                if not params_match(params, effective_filters):
                    continue
                items.append(
                    TaskItem(
                        task_id=rel,
                        url=file_url,
                        filename=rel,
                        params=params,
                        resolution=resolution,
                        expected_size=None,
                        extra=extra,
                    )
                )

        items = _prefer_marcs(items)
        if not items:
            raise DiscoveryError(
                "No BOSZ 2024 spectra match the requested parameter filters."
            )
        items.sort(key=lambda x: x.task_id)
        return items

    def shared_wave_spec(self, resolution: str) -> tuple[str, str] | None:
        """Return ``(url, filename)`` for the shared wavelength file if needed."""
        if resolution == "rorig":
            return None
        fname = f"bosz2024_wave_{resolution}.txt"
        return (f"{_BASE}/wavelength_grids/{fname}", fname)

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray | None:
        if resolution == "rorig":
            return None
        fname = f"bosz2024_wave_{resolution}.txt"
        url = f"{_BASE}/wavelength_grids/{fname}"
        dest = shared_dir / fname
        fetcher.download_file(
            url, dest, expected_format="text", progress_desc=f"BOSZ2024 wave ({resolution})"
        )
        wave = np.loadtxt(dest, dtype=np.float64)
        if wave.ndim != 1 or wave.size < 2:
            raise ParseError(f"Unexpected BOSZ 2024 wavelength grid shape in {dest}")
        return wave

    def iter_spectra(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        product = item.extra.get("product", "resam")
        try:
            with gzip.open(raw_path, "rb") as fh:
                raw_bytes = fh.read()
            if product == "resam":
                if shared_wave is None:
                    raise ParseError("BOSZ 2024 resam spectrum requires shared wavelength grid")
                col0 = np.loadtxt(io.BytesIO(raw_bytes), usecols=(0,), dtype=np.float64)
                if col0.ndim != 1 or col0.size != shared_wave.size:
                    raise ParseError(
                        f"{raw_path}: {col0.size} rows != wavelength length {shared_wave.size}"
                    )
                wave = shared_wave
                flux = 4.0 * np.pi * col0
            else:
                data = np.loadtxt(io.BytesIO(raw_bytes), usecols=(0, 1), dtype=np.float64)
                if data.ndim != 2 or data.shape[1] != 2:
                    raise ParseError(f"Unexpected BOSZ 2024 rorig column count in {raw_path}")
                wave = data[:, 0]
                flux = 4.0 * np.pi * data[:, 1]
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to parse BOSZ 2024 spectrum {raw_path}: {exc}") from exc

        yield dict(item.params), wave, flux
