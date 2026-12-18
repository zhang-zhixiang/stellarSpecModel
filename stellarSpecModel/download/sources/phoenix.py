"""PHOENIX-ACES-AGSS-COND-2011 (Husser et al. 2013) via GWDG HTTPS mirror.

Supports three resolution tiers hosted under ``https://ftp.gwdg.de/pub/misc/phoenix/``:

* ``A1`` (``MedResFITS/A1FITS/``): FWHM = 1 A (0.1 A linear sampling, optical
  3000-10000 A, ~195 MB per ``[Fe/H]`` zip).
* ``R10000`` (**default**, ``MedResFITS/R10000FITS/``): R = 10,000 (3000-25000 A,
  ``dln(lambda) = 1e-5`` log sampling, ~585 MB per ``[Fe/H]`` zip).
* ``HiRes`` (``HiResFITS/``): native R ~ 500,000 (500-55000 A, 6.3 MB per individual
  FITS spectrum + shared ``WAVE_PHOENIX-ACES-AGSS-COND-2011.fits``).

All three tiers are empirically verified to use **vacuum** wavelengths (H-alpha
at 6564.61 A, even where MedResFITS FITS headers say ``AWAV``/``AWAV-LOG``) and
raw flux ``BUNIT='erg/s/cm^2/cm'``, converted ``* 1e-8`` to ``erg/s/cm2/AA``.
"""

from __future__ import annotations

import io
import os
import re
import urllib.parse
import zipfile
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...excepts import DiscoveryError, ParseError
from . import SourceMeta, TaskItem, params_match, select_resolution_tier

_MIRROR_ROOT = "https://ftp.gwdg.de/pub/misc/phoenix"
_ROOT = f"{_MIRROR_ROOT}/HiResFITS"
_GRID = "PHOENIX-ACES-AGSS-COND-2011"
_BASE = f"{_ROOT}/{_GRID}"
_WAVE_URL = f"{_ROOT}/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
_WAVE_FILENAME = "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
_EXPECTED_FLUX_SIZE = 6_287_040
_EXPECTED_WAVE_SIZE = 12_556_800

_MEDRES_DIRS: dict[str, str] = {
    "A1": f"{_MIRROR_ROOT}/MedResFITS/A1FITS",
    "R10000": f"{_MIRROR_ROOT}/MedResFITS/R10000FITS",
}

_RESOLUTIONS: dict[int, str] = {
    5000: "A1",
    10000: "R10000",
    500000: "HiRes",
}

_NAME_RE = re.compile(
    r"^(n?lte)(\d{5})-([0-9.]+)([+-][0-9.]+)(?:\.Alpha=([+-][0-9.]+))?"
    r"\.PHOENIX-ACES-AGSS-COND-2011-[^/]+\.fits$"
)
_HREF_RE = re.compile(r'href="([^"]+HiRes\.fits)"')
_ZIP_LINE_RE = re.compile(
    r'href="([^"]+\.zip)"[^>]*>.*?</a>\s+\S+\s+\S+\s+(\d+)'
)
_ZIP_NAME_RE = re.compile(
    r"^PHOENIX-ACES-AGSS-COND-2011_(?:R10000FITS|A1FITS)_"
    r"Z([+-][0-9.]+)(?:\.Alpha=([+-][0-9.]+))?\.zip$"
)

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


def _wcs_wave_from_header(header, n_pix: int) -> np.ndarray:
    """Reconstruct wavelength array (Angstrom) from a PHOENIX MedResFITS WCS header."""
    crval = float(header["CRVAL1"])
    cdelt = float(header["CDELT1"])
    crpix = float(header.get("CRPIX1", 1.0))
    ctype = str(header.get("CTYPE1", "")).upper()
    idx = np.arange(n_pix, dtype=np.float64) - (crpix - 1.0)
    if "LOG" in ctype:
        return np.exp(crval + idx * cdelt)
    return crval + idx * cdelt


def _convert_phoenix_flux(flux: np.ndarray, bunit: str) -> np.ndarray:
    low = bunit.strip().lower()
    if "/cm" in low and "/a" not in low and "ang" not in low:
        return flux * _PER_CM_TO_PER_AA
    return flux


class PhoenixSource:
    """PHOENIX-ACES-AGSS-COND-2011 source adapter (Göttingen / GWDG HTTPS)."""

    meta = SourceMeta(
        name="phoenix",
        display_name="PHOENIX-ACES-AGSS-COND-2011 (Göttingen / GWDG)",
        homepage="https://phoenix.astro.physik.uni-goettingen.de/",
        citations=("Husser et al. 2013, A&A 553, A6",),
        wave_frame="vacuum",
        wave_frame_note="Vacuum wavelengths throughout (H-alpha at 6564.61 A across A1/R10000/HiRes).",
        flux_quantity="surface_flux_flambda",
        raw_flux_units="erg/s/cm^2/cm (converted x1e-8 to erg/s/cm2/AA)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[Fe/H]",
        coverage=(500.0, 55000.0),
        resolutions=_RESOLUTIONS,
        default_resolution=10000,
        file_format="fits",
        param_info={
            "teff": "2300..12000 K (step 100 K <=7000, 200 K >7000)",
            "logg": "0.0..6.0 dex (step 0.5)",
            "mh": "[-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, +0.5, +1.0] ([Fe/H])",
            "alpha": "-0.2..+1.2 step 0.2 (sub-grid only for -3<=[Fe/H]<=0, 3500-8000 K; default 0.0)",
            "resolution": (
                "A1 (FWHM=1 A, 3000-10000 A, ~195 MB/zip); "
                "R10000 (default, R=10000, 3000-25000 A, ~585 MB/zip); "
                "HiRes (R~500000, 500-55000 A, 6.3 MB/file)"
            ),
        },
    )

    def select_resolution(self, target: int | str | None) -> str:
        if isinstance(target, str):
            low = target.strip().lower()
            if low in ("a1", "a1fits", "1a"):
                return "A1"
            if low in ("r10000", "r10000fits", "medres"):
                return "R10000"
            if low in ("hires", "hiresfits"):
                return "HiRes"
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
        if resolution in _MEDRES_DIRS:
            return self._list_medres_zips(filters, resolution, fetcher, meta_dir, refresh=refresh)
        return self._list_hires_fits(filters, resolution, fetcher, meta_dir, refresh=refresh)

    def _list_medres_zips(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool,
    ) -> list[TaskItem]:
        mh_lo, mh_hi = filters.get("mh", (-4.0, 1.0))
        alpha_lo, alpha_hi = filters.get("alpha", (0.0, 0.0))

        base_url = _MEDRES_DIRS[resolution]
        index_url = f"{base_url}/"
        cache_file = meta_dir / f"phoenix_{resolution}_index.html"
        if hasattr(fetcher, "fetch_texts"):
            html = fetcher.fetch_texts(
                [(index_url, cache_file, False)],
                desc=f"PHOENIX ({resolution}) index",
                refresh=refresh,
            ).get(cache_file)
        else:
            html = _cached_text(index_url, cache_file, fetcher, refresh=refresh, allow_404=False)
        if not html:
            raise DiscoveryError(f"PHOENIX {resolution} index not found: {index_url}")

        items: list[TaskItem] = []
        for raw_href, size_s in _ZIP_LINE_RE.findall(html):
            decoded = urllib.parse.unquote(raw_href)
            m = _ZIP_NAME_RE.match(decoded)
            if m is None:
                continue
            mh_val = float(m.group(1))
            alpha_val = float(m.group(2)) if m.group(2) is not None else 0.0
            if not (mh_lo - 1e-6 <= mh_val <= mh_hi + 1e-6):
                continue
            if not (alpha_lo - 1e-6 <= alpha_val <= alpha_hi + 1e-6):
                continue
            rel = f"{resolution}/{decoded}"
            items.append(
                TaskItem(
                    task_id=rel,
                    url=f"{base_url}/{raw_href}",
                    filename=rel,
                    params={"mh": mh_val, "alpha": alpha_val},
                    resolution=resolution,
                    expected_size=int(size_s),
                    extra={
                        "file_format": "zip",
                        "multi_spectrum": "true",
                        "tier": resolution,
                        "alpha": str(alpha_val),
                    },
                )
            )

        if not items:
            raise DiscoveryError(
                f"No PHOENIX {resolution} archives match mh=[{mh_lo}, {mh_hi}], alpha=[{alpha_lo}, {alpha_hi}]."
            )
        items.sort(key=lambda x: x.task_id)
        return items

    def _list_hires_fits(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool,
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
            for raw_href in _HREF_RE.findall(html):
                fname = urllib.parse.unquote(raw_href)
                match = _NAME_RE.match(fname)
                if match is None:
                    continue
                prefix, teff_s, logg_s, feh_s, alpha_s = match.groups()
                feh_val = float(feh_s)
                if feh_val == 0.0:
                    feh_val = 0.0
                alpha_val = float(alpha_s) if alpha_s is not None else float(alpha)
                if alpha_val == 0.0:
                    alpha_val = 0.0
                params = {
                    "teff": float(teff_s),
                    "logg": float(logg_s),
                    "mh": feh_val,
                    "alpha": alpha_val,
                }
                if not params_match(params, filters):
                    continue
                rel = f"{subdir}/{fname}"
                items.append(
                    TaskItem(
                        task_id=rel,
                        url=f"{_BASE}/{urllib.parse.quote(subdir, safe='')}/{raw_href}",
                        filename=rel,
                        params=params,
                        resolution=resolution,
                        expected_size=_EXPECTED_FLUX_SIZE,
                        extra={"prefix": prefix, "subgrid": subdir, "file_format": "fits"},
                    )
                )

        items = _prefer_lte(items)
        if not items:
            raise DiscoveryError(
                "No PHOENIX-ACES spectra match the requested parameter filters."
            )
        items.sort(key=lambda x: x.task_id)
        return items

    def shared_wave_spec(self, resolution: str) -> tuple[str, str] | None:
        """Return ``(url, filename)`` for the shared wavelength file if needed."""
        if resolution in _MEDRES_DIRS:
            return None
        return (_WAVE_URL, _WAVE_FILENAME)

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray | None:
        if resolution in _MEDRES_DIRS:
            # MedResFITS (R10000 / A1) stores exact WCS CRVAL1/CDELT1 in every FITS header
            return None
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
        if item.resolution in _MEDRES_DIRS or str(raw_path).lower().endswith(".zip"):
            yield from self._iter_medres_zip(raw_path, item, filters=filters)
            return

        if shared_wave is None:
            raise ParseError("PHOENIX HiRes spectra require the shared wavelength array")
        from astropy.io import fits

        try:
            with fits.open(raw_path, memmap=False) as hdul:
                flux = np.asarray(hdul[0].data, dtype=np.float64)
                bunit = str(hdul[0].header.get("BUNIT", "erg/s/cm^2/cm"))
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to read PHOENIX FITS {raw_path}: {exc}") from exc

        if flux.size != shared_wave.size:
            raise ParseError(
                f"{raw_path}: flux length {flux.size} != wavelength length {shared_wave.size}"
            )

        yield dict(item.params), shared_wave, _convert_phoenix_flux(flux, bunit)

    @staticmethod
    def _select_medres_members(
        zf: zipfile.ZipFile,
        item: TaskItem,
        filters: Mapping[str, tuple[float, float]] | None,
    ) -> list[tuple[str, dict[str, float]]]:
        """Select matching FITS members from a PHOENIX MedRes zip central directory."""
        filters = filters or {}
        default_alpha = float(item.extra.get("alpha", item.params.get("alpha", 0.0)))
        selected: dict[tuple, tuple[str, str, dict[str, float]]] = {}
        for member in zf.namelist():
            base = member.rsplit("/", 1)[-1]
            match = _NAME_RE.match(base)
            if match is None:
                continue
            prefix, teff_s, logg_s, feh_s, alpha_s = match.groups()
            feh_val = float(feh_s)
            if feh_val == 0.0:
                feh_val = 0.0
            alpha_val = float(alpha_s) if alpha_s is not None else default_alpha
            if alpha_val == 0.0:
                alpha_val = 0.0
            params = {
                "teff": float(teff_s),
                "logg": float(logg_s),
                "mh": feh_val,
                "alpha": alpha_val,
            }
            if filters and not params_match(params, filters):
                continue
            key = tuple(round(params[k], 6) for k in ("teff", "logg", "mh", "alpha"))
            if key not in selected or (prefix == "lte" and selected[key][1] != "lte"):
                selected[key] = (member, prefix, params)
        return [(selected[k][0], selected[k][2]) for k in sorted(selected)]

    def inspect_file(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
        *,
        need_wave: bool = False,
    ) -> tuple[list[dict[str, float]], np.ndarray | None]:
        """Inspect params (and optionally wavelength) without full archive decompression."""
        if item.resolution in _MEDRES_DIRS or str(raw_path).lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(raw_path, "r") as zf:
                    selected = self._select_medres_members(zf, item, filters)
                    params_list = [p for _, p in selected]
                    wave: np.ndarray | None = None
                    if need_wave and selected:
                        from astropy.io import fits

                        first_member = selected[0][0]
                        with fits.open(io.BytesIO(zf.read(first_member)), memmap=False) as hdul:
                            hdr = hdul[0].header
                            n_pix = int(hdr.get("NAXIS1", 0)) or int(np.asarray(hdul[0].data).size)
                            wave = _wcs_wave_from_header(hdr, n_pix)
                    return params_list, wave
            except ParseError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ParseError(f"Failed to inspect PHOENIX MedRes zip {raw_path}: {exc}") from exc

        if need_wave and shared_wave is None:
            raise ParseError("PHOENIX HiRes spectra require the shared wavelength array")
        return [dict(item.params)], (shared_wave if need_wave else None)

    def _iter_medres_zip(
        self,
        zip_path: Path,
        item: TaskItem,
        *,
        filters: Mapping[str, tuple[float, float]] | None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        from astropy.io import fits

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                selected = self._select_medres_members(zf, item, filters)
                for member, params in selected:
                    raw_bytes = zf.read(member)
                    with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
                        flux = np.asarray(hdul[0].data, dtype=np.float64)
                        hdr = hdul[0].header
                        wave = _wcs_wave_from_header(hdr, flux.size)
                        bunit = str(hdr.get("BUNIT", "erg/s/cm^2/cm"))
                    yield params, wave, _convert_phoenix_flux(flux, bunit)
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to read PHOENIX MedRes zip {zip_path}: {exc}") from exc
