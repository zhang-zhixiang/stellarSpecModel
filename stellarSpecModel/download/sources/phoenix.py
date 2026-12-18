"""PHOENIX-ACES-AGSS-COND-2011 (Husser et al. 2013) via GWDG HTTPS mirror."""

from __future__ import annotations

import os
import re
import urllib.parse
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...excepts import DiscoveryError, ParseError
from . import SourceMeta, TaskItem, params_match, select_resolution_tier

_ROOT = "https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS"
_GRID = "PHOENIX-ACES-AGSS-COND-2011"
_BASE = f"{_ROOT}/{_GRID}"
_WAVE_URL = f"{_ROOT}/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
_WAVE_FILENAME = "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
_EXPECTED_FLUX_SIZE = 6_287_040
_EXPECTED_WAVE_SIZE = 12_556_800

_NAME_RE = re.compile(
    r"^(n?lte)(\d{5})-([0-9.]+)-([+-]?[0-9.]+)\.PHOENIX-ACES-AGSS-COND-2011-HiRes\.fits$"
)
_HREF_RE = re.compile(r'href="([^"]+HiRes\.fits)"')

_Z_DIRS: dict[float, str] = {
    -4.0: "Z-4.0",
    -3.0: "Z-3.0",
    -2.0: "Z-2.0",
    -1.5: "Z-1.5",
    -1.0: "Z-1.0",
    -0.5: "Z-0.5",
    0.0: "Z-0.0",
    0.5: "Z+0.5",
    1.0: "Z+1.0",
}
_ALPHAS: tuple[float, ...] = tuple(round(-0.2 + 0.2 * i, 2) for i in range(8))  # -0.2 .. +1.2

# PHOENIX BUNIT is 'erg/s/cm^2/cm'; 1 cm = 1e8 Angstrom -> multiply by 1e-8 for erg/s/cm^2/AA
_PER_CM_TO_PER_AA = 1e-8


def _cached_text(url: str, cache_file: Path, fetcher, *, refresh: bool, allow_404: bool = False) -> str | None:
    if cache_file.is_file() and not refresh:
        return cache_file.read_text(encoding="utf-8", errors="replace")
    text = fetcher.get_text(url, allow_404=allow_404)
    if text is None:
        return None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, cache_file)
    return text


def _prefer_lte(items: list[TaskItem]) -> list[TaskItem]:
    best: dict[tuple, TaskItem] = {}
    for item in items:
        key = tuple(round(item.params[k], 6) for k in ("teff", "logg", "mh", "alpha"))
        prefix = item.extra.get("prefix", "lte")
        if key not in best or (prefix == "lte" and best[key].extra.get("prefix") != "lte"):
            best[key] = item
    return list(best.values())


class PhoenixSource:
    """PHOENIX-ACES-AGSS-COND-2011 source adapter (Göttingen / GWDG HTTPS)."""

    meta = SourceMeta(
        name="phoenix",
        display_name="PHOENIX-ACES-AGSS-COND-2011 (Göttingen / GWDG)",
        homepage="https://phoenix.astro.physik.uni-goettingen.de/",
        citations=("Husser et al. 2013, A&A 553, A6",),
        wave_frame="vacuum",
        wave_frame_note="Vacuum wavelengths throughout (500-55000 A; H-alpha at 6564.63 A).",
        flux_quantity="surface_flux_flambda",
        raw_flux_units="erg/s/cm^2/cm (converted x1e-8 to erg/s/cm2/AA)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[Fe/H]",
        coverage=(500.0, 55000.0),
        resolutions={500000: "HiRes"},
        default_resolution=500000,
        file_format="fits",
        param_info={
            "teff": "2300..12000 K (step 100 K <=7000, 200 K >7000)",
            "logg": "0.0..6.0 dex (step 0.5)",
            "mh": "[-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, +0.5, +1.0] ([Fe/H])",
            "alpha": "-0.2..+1.2 step 0.2 (sub-grid only for -3<=[Fe/H]<=0, 3500-8000 K; default 0.0)",
        },
    )

    def select_resolution(self, target: int | str | None) -> str:
        return select_resolution_tier(
            self.meta.resolutions, self.meta.default_resolution, target
        )

    def list_items(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool = False,
    ) -> list[TaskItem]:
        mh_lo, mh_hi = filters.get("mh", (-4.0, 1.0))
        zdirs = [
            (zval, zname)
            for zval, zname in _Z_DIRS.items()
            if mh_lo - 1e-6 <= zval <= mh_hi + 1e-6
        ]
        if not zdirs:
            raise DiscoveryError(
                f"mh range [{mh_lo}, {mh_hi}] does not overlap PHOENIX [{min(_Z_DIRS)}, {max(_Z_DIRS)}]"
            )

        # Default alpha to (0.0, 0.0) if unconstrained so we don't fetch all 43 alpha subgrids
        alpha_lo, alpha_hi = filters.get("alpha", (0.0, 0.0))
        alphas = [a for a in _ALPHAS if alpha_lo - 1e-6 <= a <= alpha_hi + 1e-6]
        if not alphas:
            raise DiscoveryError(
                f"alpha range [{alpha_lo}, {alpha_hi}] does not overlap PHOENIX {list(_ALPHAS)}"
            )

        targets: list[tuple[str, Path, bool, str, float]] = []
        for _zval, zname in zdirs:
            for alpha in alphas:
                subdir = zname if abs(alpha) < 1e-9 else f"{zname}.Alpha={alpha:+.2f}"
                url = f"{_BASE}/{urllib.parse.quote(subdir, safe='')}/"
                cache_file = meta_dir / f"phoenix_{subdir.replace('=', '_')}.html"
                targets.append((url, cache_file, True, subdir, alpha))

        if hasattr(fetcher, "fetch_texts"):
            fetched = fetcher.fetch_texts(
                [(u, p, a404) for u, p, a404, _, _ in targets],
                desc="PHOENIX index",
                refresh=refresh,
            )
        else:
            fetched = {
                p: _cached_text(u, p, fetcher, refresh=refresh, allow_404=a404)
                for u, p, a404, _, _ in targets
            }

        items: list[TaskItem] = []
        for _url, cache_file, _a404, subdir, alpha in targets:
            html = fetched.get(cache_file)
            if html is None:
                continue
            for fname in _HREF_RE.findall(html):
                match = _NAME_RE.match(fname)
                if match is None:
                    continue
                prefix, teff_s, logg_s, feh_s = match.groups()
                params = {
                    "teff": float(teff_s),
                    "logg": float(logg_s),
                    "mh": float(feh_s),
                    "alpha": float(alpha),
                }
                if not params_match(params, filters):
                    continue
                rel = f"{subdir}/{fname}"
                items.append(
                    TaskItem(
                        task_id=rel,
                        url=f"{_BASE}/{urllib.parse.quote(subdir, safe='')}/{fname}",
                        filename=rel,
                        params=params,
                        resolution=resolution,
                        expected_size=_EXPECTED_FLUX_SIZE,
                        extra={"prefix": prefix, "subgrid": subdir},
                    )
                )

        items = _prefer_lte(items)
        if not items:
            raise DiscoveryError(
                "No PHOENIX-ACES spectra match the requested parameter filters."
            )
        items.sort(key=lambda x: x.task_id)
        return items

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray:
        wave_path = shared_dir / _WAVE_FILENAME
        fetcher.download_file(
            _WAVE_URL,
            wave_path,
            expected_size=_EXPECTED_WAVE_SIZE,
            expected_format="fits",
            progress_desc="PHOENIX wave",
        )
        from astropy.io import fits

        with fits.open(wave_path, memmap=False) as hdul:
            wave = np.asarray(hdul[0].data, dtype=np.float64)
        if wave.ndim != 1 or wave.size < 2:
            raise ParseError(f"Unexpected PHOENIX wavelength grid shape in {wave_path}")
        return wave

    def iter_spectra(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        if shared_wave is None:
            raise ParseError("PHOENIX spectra require the shared wavelength array")
        from astropy.io import fits

        try:
            with fits.open(raw_path, memmap=False) as hdul:
                flux = np.asarray(hdul[0].data, dtype=np.float64)
                bunit = str(hdul[0].header.get("BUNIT", "erg/s/cm^2/cm")).strip().lower()
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to read PHOENIX FITS {raw_path}: {exc}") from exc

        if flux.size != shared_wave.size:
            raise ParseError(
                f"{raw_path}: flux length {flux.size} != wavelength length {shared_wave.size}"
            )

        # Convert erg/s/cm^2/cm -> erg/s/cm^2/AA (1 cm = 1e8 AA)
        if "/cm" in bunit and "/a" not in bunit and "ang" not in bunit:
            flux = flux * _PER_CM_TO_PER_AA

        yield dict(item.params), shared_wave, flux
