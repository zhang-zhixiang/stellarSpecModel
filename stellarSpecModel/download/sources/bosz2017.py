"""BOSZ 2017 (Kurucz ATLAS9, Bohlin et al. 2017) via MAST HLSP (.asc.bz2)."""

from __future__ import annotations

import bz2
import io
import os
import re
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...excepts import DiscoveryError, ParseError
from . import SourceMeta, TaskItem, params_match, select_resolution_tier

_BASE = "https://archive.stsci.edu/hlsps/bosz/bosz2017/ascii"

_METALS: tuple[float, ...] = tuple(round(-2.50 + 0.25 * i, 2) for i in range(14))   # -2.50..+0.75
_CARBONS: tuple[float, ...] = (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50)
_ALPHAS: tuple[float, ...] = (-0.25, 0.0, 0.25, 0.50)

_RESOLUTIONS: dict[int, str] = {
    200: "insbroad_000200",
    500: "insbroad_000500",
    1000: "insbroad_001000",
    2000: "insbroad_002000",
    5000: "insbroad_005000",
    10000: "insbroad_010000",
    20000: "insbroad_020000",
    50000: "insbroad_050000",
    100000: "insbroad_100000",
    300000: "insbroad_300000",
}

# Real filenames on MAST: amp00cp00op00t5750g45v20modrt0b50000rs.asc.bz2
# (also tolerate optional 'bosz2017_' prefix mentioned in README)
_NAME_RE = re.compile(
    r"^(?:bosz2017_)?am([mp])(\d{2})c([mp])(\d{2})o([mp])(\d{2})"
    r"t(\d{4,5})g(\d{2})v(\d{2})modrt(\d+)b(\d+)rs\.asc\.bz2$"
)
_HREF_RE = re.compile(r'href="([^"]+\.asc\.bz2)"')


def _cached_text(url: str, cache_file: Path, fetcher, *, refresh: bool) -> str | None:
    if cache_file.is_file() and not refresh:
        return cache_file.read_text(encoding="utf-8", errors="replace")
    text = fetcher.get_text(url, allow_404=True)
    if text is None:
        return None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, cache_file)
    return text


def _decode_rounded_dex(sign_char: str, digits: str) -> float:
    """Decode Bohlin+2017 2-digit rounded abundance tokens (e.g. m13 -> -1.25, p03 -> +0.25)."""
    sign = -1.0 if sign_char == "m" else 1.0
    raw = int(digits) / 10.0
    # Snap to nearest 0.25 dex grid point
    return round(sign * round(raw * 4.0) / 4.0, 2)


class BOSZ2017Source:
    """BOSZ 2017 Kurucz ATLAS9 synthetic spectra (.asc.bz2) via MAST HLSP."""

    meta = SourceMeta(
        name="bosz2017",
        display_name="BOSZ 2017 Kurucz ATLAS9 Spectra (MAST HLSP, .asc.bz2)",
        homepage="https://archive.stsci.edu/hlsp/bosz",
        citations=("Bohlin et al. 2017, AJ 153, 234",),
        wave_frame="vacuum",
        wave_frame_note="Vacuum wavelengths throughout (1000-320000 A; H-alpha at 6564.58 A).",
        flux_quantity="surface_flux_flambda",
        raw_flux_units="Kurucz astrophysical flux F/pi in erg/s/cm^2/AA (converted F = pi * col1)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[M/H]",
        coverage=(1000.0, 320000.0),
        resolutions=_RESOLUTIONS,
        default_resolution=50000,
        file_format="bz2",
        param_info={
            "teff": "3500..35000 K",
            "logg": "0.0..5.0 dex (step 0.5)",
            "mh": "-2.50..+0.75 step 0.25 ([M/H])",
            "cm": "[-0.75, -0.50, -0.25, 0.0, +0.25, +0.50] (default 0.0)",
            "alpha": "[-0.25, 0.0, +0.25, +0.50] (default 0.0)",
            "vmicro": "2.0 km/s",
        },
    )

    def select_resolution(self, target: int | str | None) -> str:
        if isinstance(target, str):
            low = target.strip().lower()
            # Support shorthand like "b50000" or "R50000"
            if low.startswith("b") and low[1:].isdigit():
                target = int(low[1:])
        return select_resolution_tier(
            self.meta.resolutions, self.meta.default_resolution, target
        )

    @staticmethod
    def parse_filename(
        fname: str,
        *,
        dir_mh: float | None = None,
        dir_cm: float | None = None,
        dir_alpha: float | None = None,
    ) -> dict[str, float] | None:
        match = _NAME_RE.match(fname.rsplit("/", 1)[-1])
        if match is None:
            return None
        ms, md, cs, cd, osign, od, teff_s, logg_s, v_s, _rot, _b = match.groups()
        # Prefer exact directory-level values when available (avoids filename rounding ambiguity)
        mh = dir_mh if dir_mh is not None else _decode_rounded_dex(ms, md)
        cm = dir_cm if dir_cm is not None else _decode_rounded_dex(cs, cd)
        alpha = dir_alpha if dir_alpha is not None else _decode_rounded_dex(osign, od)
        return {
            "teff": float(teff_s),
            "logg": int(logg_s) / 10.0,
            "mh": float(mh),
            "cm": float(cm),
            "alpha": float(alpha),
            "vmicro": int(v_s) / 10.0,
        }

    def list_items(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool = False,
    ) -> list[TaskItem]:
        effective = dict(filters)
        effective.setdefault("alpha", (0.0, 0.0))
        effective.setdefault("cm", (0.0, 0.0))

        mh_lo, mh_hi = effective.get("mh", (-2.50, 0.75))
        cm_lo, cm_hi = effective["cm"]
        a_lo, a_hi = effective["alpha"]

        metals = [m for m in _METALS if mh_lo - 1e-6 <= m <= mh_hi + 1e-6]
        carbons = [c for c in _CARBONS if cm_lo - 1e-6 <= c <= cm_hi + 1e-6]
        alphas = [a for a in _ALPHAS if a_lo - 1e-6 <= a <= a_hi + 1e-6]

        if not metals or not carbons or not alphas:
            raise DiscoveryError(
                "Requested mh/cm/alpha range does not overlap the BOSZ 2017 grid."
            )

        targets: list[tuple[str, Path, bool, str, float, float, float]] = []
        for m in metals:
            for c in carbons:
                for a in alphas:
                    sub = f"{resolution}/metal_{m:+.2f}/carbon_{c:+.2f}/alpha_{a:+.2f}"
                    url = f"{_BASE}/{sub}/"
                    cache_name = f"bosz2017_{resolution}_m{m:+.2f}_c{c:+.2f}_a{a:+.2f}.html"
                    targets.append((url, meta_dir / cache_name, True, sub, m, c, a))

        if hasattr(fetcher, "fetch_texts"):
            fetched = fetcher.fetch_texts(
                [(u, p, a404) for u, p, a404, _, _, _, _ in targets],
                desc=f"BOSZ2017 ({resolution}) index",
                refresh=refresh,
            )
        else:
            fetched = {
                p: _cached_text(u, p, fetcher, refresh=refresh)
                for u, p, _, _, _, _, _ in targets
            }

        items: list[TaskItem] = []
        for _url, cache_file, _a404, sub, m, c, a in targets:
            html = fetched.get(cache_file)
            if html is None:
                continue
            for fname in sorted(set(_HREF_RE.findall(html))):
                params = self.parse_filename(
                    fname, dir_mh=m, dir_cm=c, dir_alpha=a
                )
                if params is None:
                    continue
                if not params_match(params, effective):
                    continue
                rel = f"{sub}/{fname}"
                items.append(
                    TaskItem(
                        task_id=rel,
                        url=f"{_BASE}/{rel}",
                        filename=rel,
                        params=params,
                        resolution=resolution,
                        expected_size=None,
                    )
                )

        if not items:
            raise DiscoveryError(
                "No BOSZ 2017 spectra match the requested parameter filters."
            )
        items.sort(key=lambda x: x.task_id)
        return items

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray | None:
        # BOSZ 2017 .asc.bz2 includes wavelength in column 0 of every file.
        return None

    def iter_spectra(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        try:
            with bz2.open(raw_path, "rb") as fh:
                raw_bytes = fh.read()
            data = np.loadtxt(io.BytesIO(raw_bytes), usecols=(0, 1), dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to parse BOSZ 2017 spectrum {raw_path}: {exc}") from exc

        if data.ndim != 2 or data.shape[1] != 2:
            raise ParseError(f"Unexpected BOSZ 2017 column count in {raw_path}")

        wave = data[:, 0]
        # BOSZ 2017 ASCII column 1 is Kurucz astrophysical flux F/pi (verified: int(pi*col1) == sigma*T^4)
        flux = np.pi * data[:, 1]
        yield dict(item.params), wave, flux
