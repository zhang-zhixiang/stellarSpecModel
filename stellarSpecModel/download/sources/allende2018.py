"""Allende Prieto et al. (2018) ATLAS9 + ASSET synthetic grids (FERRE .dat.bz2).

Hosted by the IAC FTP repository (``ftp://carlos:allende@ftp.ll.iac.es/collection/``;
overridable via ``stellarSpecModel_allende2018_URL``).

Two grid families are available (selectable via ``grid_family``):

* ``"ns"`` (**default**, fine 5D grid under ``/collection/ns/``):
  ``[Fe/H]`` (0.25 dex), ``[alpha/Fe]`` (0.25 dex), ``vmicro`` (0.5..8 km/s),
  ``Teff``, ``logg`` (0.5 dex); available at ``R=10,000`` (``ns``) and
  ``R=50,000`` (``mns``), covering 2000-25000 A.
* ``"nsc"`` (coarse 3D grid under ``/collection/nsc/``):
  ``[Fe/H]`` (0.5 dex), ``Teff``, ``logg`` (1.0 dex); available at
  ``R=10,000`` (``nsc``), ``R=100,000`` (``hnsc``), ``R=300,000`` (``uhnsc``),
  covering 1300-65000 A.

Files are streamed line-by-line from ``.dat.bz2`` so multi-GB uncompressed
grids never need to fit in memory.
"""

from __future__ import annotations

import bz2
import itertools
import os
import re
from pathlib import Path
from typing import Iterator, Literal, Mapping

import numpy as np

from ...excepts import DiscoveryError, ParseError, SelectionError
from . import SourceMeta, TaskItem, params_match, select_resolution_tier

_DEFAULT_ROOT = "ftp://carlos:allende@ftp.ll.iac.es/collection"

_NS_RESOLUTIONS: dict[int, str] = {
    10000: "ns",
    50000: "mns",
}

_NSC_RESOLUTIONS: dict[int, str] = {
    10000: "nsc",
    100000: "hnsc",
    300000: "uhnsc",
}

# Five Teff blocks published in both /collection/ns/ and /collection/nsc/
_BLOCKS: tuple[tuple[int, float, float], ...] = (
    (1, 3500.0, 6000.0),
    (2, 5750.0, 8000.0),
    (3, 7000.0, 12000.0),
    (4, 10000.0, 20000.0),
    (5, 20000.0, 30000.0),
)

# Verified exact compressed sizes (bytes) from live ftp.ll.iac.es listings
_BLOCK_SIZES: dict[str, int] = {
    # Fine 5D grids (/collection/ns/)
    "f_ns1.dat.bz2": 30_936_708_717,
    "f_ns2.dat.bz2": 22_957_349_531,
    "f_ns3.dat.bz2": 19_640_724_566,
    "f_ns4.dat.bz2": 14_267_448_478,
    "f_ns5.dat.bz2": 8_622_793_847,
    "f_mns1.dat.bz2": 146_898_067_935,
    "f_mns2.dat.bz2": 117_801_646_239,
    "f_mns3.dat.bz2": 93_962_456_349,
    "f_mns4.dat.bz2": 72_230_424_344,
    "f_mns5.dat.bz2": 45_418_814_772,
    # Coarse 3D grids (/collection/nsc/)
    "f_nsc1.dat.bz2": 158_004_765,
    "f_nsc2.dat.bz2": 128_868_874,
    "f_nsc3.dat.bz2": 102_539_424,
    "f_nsc4.dat.bz2": 77_786_534,
    "f_nsc5.dat.bz2": 26_089_034,
    "f_hnsc1.dat.bz2": 1_430_284_037,
    "f_hnsc2.dat.bz2": 1_159_906_320,
    "f_hnsc3.dat.bz2": 913_976_329,
    "f_hnsc4.dat.bz2": 695_827_559,
    "f_hnsc5.dat.bz2": 234_598_400,
    "f_uhnsc1.dat.bz2": 2_596_690_648,
    "f_uhnsc2.dat.bz2": 2_067_630_039,
    "f_uhnsc3.dat.bz2": 1_605_227_763,
    "f_uhnsc4.dat.bz2": 1_221_970_143,
    "f_uhnsc5.dat.bz2": 411_096_450,
}

_LABEL_MAP = {
    "metals": "mh",
    "[m/h]": "mh",
    "[fe/h]": "mh",
    "feh": "mh",
    "teff": "teff",
    "logg": "logg",
    "alpha": "alpha",
    "[a/m]": "alpha",
    "o mg si s ca ti": "alpha",
    "o_fe": "alpha",
    "log10vdop": "vmicro",
    "log10micro": "vmicro",
}

_LOG10_LABELS = frozenset({"log10vdop", "log10micro"})
_LABEL_RE = re.compile(r"^LABEL\((\d+)\)\s*=\s*'([^']+)'", re.IGNORECASE)
_KV_RE = re.compile(r"^([A-Z0-9_]+)\s*=\s*(.+)$", re.IGNORECASE)


def parse_ferre_header(lines: list[str]) -> dict:
    """Parse a FERRE ``&SYNTH ... /`` Fortran namelist header."""
    raw: dict[str, str] = {}
    labels: dict[int, str] = {}
    for line in lines:
        s = line.strip()
        if not s or s.startswith("&") or s == "/":
            continue
        ml = _LABEL_RE.match(s)
        if ml:
            labels[int(ml.group(1))] = ml.group(2).strip()
            continue
        mk = _KV_RE.match(s)
        if mk:
            raw[mk.group(1).upper()] = mk.group(2).strip()

    try:
        ndim = int(raw["N_OF_DIM"])
        n_p = [int(x) for x in raw["N_P"].split()]
        llimits = [float(x) for x in raw["LLIMITS"].split()]
        steps = [float(x) for x in raw["STEPS"].split()]
        npix = int(raw["NPIX"])
        wave_vals = [float(x) for x in raw["WAVE"].split()]
        logw = int(raw.get("LOGW", "0"))
    except (KeyError, ValueError) as exc:
        raise ParseError(f"Malformed FERRE header: {exc}") from exc

    if len(n_p) != ndim or len(llimits) != ndim or len(steps) != ndim:
        raise ParseError("FERRE header dimension mismatch between N_OF_DIM, N_P, LLIMITS, STEPS")

    axis_names = []
    axis_values = []
    for i in range(1, ndim + 1):
        raw_lbl = labels.get(i, f"axis{i}").strip().lower()
        canonical = _LABEL_MAP.get(raw_lbl, raw_lbl)
        axis_names.append(canonical)
        vals = [llimits[i - 1] + k * steps[i - 1] for k in range(n_p[i - 1])]
        if raw_lbl in _LOG10_LABELS:
            # Convert log10(vmicro) (e.g. -0.30103..+0.90309) to physical km/s (0.5..8.0)
            vals = [round(10.0 ** v, 4) for v in vals]
        else:
            vals = [round(v, 6) for v in vals]
        axis_values.append(vals)

    w0, dw = wave_vals[0], wave_vals[1]
    if logw == 1:
        wave = 10.0 ** (w0 + np.arange(npix, dtype=np.float64) * dw)
    elif logw == 2:
        wave = np.exp(w0 + np.arange(npix, dtype=np.float64) * dw)
    else:
        wave = w0 + np.arange(npix, dtype=np.float64) * dw

    return {
        "ndim": ndim,
        "axis_names": axis_names,
        "axis_values": axis_values,
        "npix": npix,
        "wave": wave,
        "logw": logw,
    }


def _build_meta(grid_family: Literal["ns", "nsc"]) -> SourceMeta:
    if grid_family == "ns":
        return SourceMeta(
            name="allende2018",
            display_name="Allende Prieto et al. (2018) ATLAS9+ASSET Fine 5D Grid (IAC ns/)",
            homepage="https://arxiv.org/abs/1807.06049",
            citations=("Allende Prieto et al. 2018, A&A 618, A25",),
            wave_frame="mixed",
            wave_air_threshold_aa=2000.0,
            wave_frame_note=(
                "Vacuum for lambda < 2000 A; air for lambda >= 2000 A "
                "(H-alpha at 6562.71 A; convert only lambda >= 2000 A when unifying to vacuum)."
            ),
            flux_quantity="surface_flux_flambda",
            raw_flux_units="Eddington flux H in erg/s/cm^2/AA (converted F = 4*pi*H)",
            flux_units="erg/s/cm2/AA",
            wavelength_units="Angstrom",
            abundance_scale="[Fe/H]",
            coverage=(2000.0, 25000.0),
            resolutions=_NS_RESOLUTIONS,
            default_resolution=50000,
            file_format="bz2",
            param_info={
                "grid_family": "'ns' (default, fine 5D: 0.25 dex [Fe/H], 0.5 dex logg) or 'nsc' (coarse 3D, R up to 300k)",
                "teff": "3500..30000 K across 5 blocks (1:3500-6000, 2:5750-8000, 3:7000-12000, 4:10000-20000, 5:20000-30000)",
                "logg": "0.0..5.0 dex (step 0.5 in ns/)",
                "mh": "-5.0..+1.0 dex (step 0.25 in ns/, [Fe/H])",
                "alpha": "-1.0..+1.0 dex (step 0.25 in ns/, [alpha/Fe])",
                "vmicro": "[0.5, 1.0, 2.0, 4.0, 8.0] km/s (in ns/)",
                "resolution": "ns/: 10000 (ns), 50000 (mns, default); nsc/: 10000 (nsc), 100000 (hnsc), 300000 (uhnsc)",
            },
        )
    return SourceMeta(
        name="allende2018",
        display_name="Allende Prieto et al. (2018) ATLAS9+ASSET Coarse 3D Grid (IAC nsc/)",
        homepage="https://arxiv.org/abs/1807.06049",
        citations=("Allende Prieto et al. 2018, A&A 618, A25",),
        wave_frame="mixed",
        wave_air_threshold_aa=2000.0,
        wave_frame_note=(
            "Vacuum for lambda < 2000 A; air for lambda >= 2000 A "
            "(H-alpha at 6562.71 A; convert only lambda >= 2000 A when unifying to vacuum)."
        ),
        flux_quantity="surface_flux_flambda",
        raw_flux_units="Eddington flux H in erg/s/cm^2/AA (converted F = 4*pi*H)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[Fe/H]",
        coverage=(1300.0, 65000.0),
        resolutions=_NSC_RESOLUTIONS,
        default_resolution=100000,
        file_format="bz2",
        param_info={
            "grid_family": "'nsc' (coarse 3D) or 'ns' (default fine 5D)",
            "teff": "3500..30000 K across 5 blocks",
            "logg": "0.0..5.0 dex (step 1.0 in nsc/)",
            "mh": "-5.0..+0.5 dex (step 0.5 in nsc/, [Fe/H])",
            "resolution": "10000 (nsc), 100000 (hnsc, default), 300000 (uhnsc)",
        },
    )


class Allende2018Source:
    """Allende Prieto et al. (2018) ATLAS9 + ASSET source (default fine ``ns/`` grid)."""

    meta: SourceMeta = _build_meta("ns")

    def __init__(
        self,
        *,
        grid_family: Literal["ns", "nsc"] = "ns",
        base_url: str | None = None,
    ):
        family = str(grid_family).strip().lower()
        if family not in ("ns", "nsc"):
            raise SelectionError(
                f"grid_family for allende2018 must be 'ns' or 'nsc', got {grid_family!r}"
            )
        self.grid_family: Literal["ns", "nsc"] = family  # type: ignore[assignment]
        self.meta = _build_meta(self.grid_family)
        root = (
            base_url
            or os.getenv("stellarSpecModel_allende2018_URL")
            or _DEFAULT_ROOT
        ).rstrip("/")
        # Allow passing either /collection or /collection/ns directly
        if root.endswith(f"/{self.grid_family}"):
            self.base_url = root
        else:
            self.base_url = f"{root}/{self.grid_family}"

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
        teff_lo, teff_hi = filters.get("teff", (3500.0, 30000.0))
        # If a single block already spans [teff_lo, teff_hi], pick it to avoid pulling redundant neighbors
        covering = [
            b for b in _BLOCKS if b[1] - 1e-6 <= teff_lo and teff_hi <= b[2] + 1e-6
        ]
        if covering:
            # Prefer the smallest compressed block among covering blocks
            selected = [
                min(
                    covering,
                    key=lambda b: _BLOCK_SIZES.get(f"f_{resolution}{b[0]}.dat.bz2", 10**18),
                )
            ]
        else:
            selected = [
                b for b in _BLOCKS if not (b[2] < teff_lo - 1e-6 or b[1] > teff_hi + 1e-6)
            ]

        items: list[TaskItem] = []
        for block_id, b_lo, b_hi in selected:
            fname = f"f_{resolution}{block_id}.dat.bz2"
            rel = f"{self.grid_family}/{resolution}/{fname}"
            items.append(
                TaskItem(
                    task_id=rel,
                    url=f"{self.base_url}/{fname}",
                    filename=rel,
                    params={"teff_min": b_lo, "teff_max": b_hi},
                    resolution=resolution,
                    expected_size=_BLOCK_SIZES.get(fname),
                    extra={
                        "block": str(block_id),
                        "grid_family": self.grid_family,
                        "multi_spectrum": "true",
                    },
                )
            )
        if not items:
            raise DiscoveryError(
                f"teff range [{teff_lo}, {teff_hi}] does not overlap Allende2018 [3500, 30000] K."
            )
        return items

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray | None:
        return None

    def _effective_filters(
        self, filters: Mapping[str, tuple[float, float]] | None
    ) -> dict[str, tuple[float, float]]:
        effective_filters = dict(filters or {})
        if self.grid_family == "ns":
            # Default secondary axes in 5D fine grid to solar alpha / vmicro=2 unless specified
            effective_filters.setdefault("alpha", (0.0, 0.0))
            effective_filters.setdefault("vmicro", (2.0, 2.0))
        return effective_filters

    def inspect_file(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
        *,
        need_wave: bool = False,
    ) -> tuple[list[dict[str, float]], np.ndarray | None]:
        """Read only the tiny FERRE ASCII header (<1 KB) without decompressing flux rows."""
        effective_filters = self._effective_filters(filters)
        opener = bz2.open if str(raw_path).endswith(".bz2") else open
        try:
            with opener(raw_path, "rt", encoding="ascii", errors="replace") as fh:
                header_lines: list[str] = []
                for line in fh:
                    header_lines.append(line)
                    if line.strip() == "/":
                        break
                else:
                    raise ParseError(f"{raw_path}: FERRE header terminator '/' not found")

            hdr = parse_ferre_header(header_lines)
            axis_names = hdr["axis_names"]
            axis_values = hdr["axis_values"]
            matched: list[dict[str, float]] = []
            for combo in itertools.product(*axis_values):
                params = {name: float(val) for name, val in zip(axis_names, combo)}
                if effective_filters and not params_match(params, effective_filters):
                    continue
                matched.append(params)
            return matched, (hdr["wave"] if need_wave else None)
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to inspect FERRE grid {raw_path}: {exc}") from exc

    def iter_spectra(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        """Stream a FERRE ``.dat.bz2`` file line-by-line, yielding matching spectra."""
        effective_filters = self._effective_filters(filters)

        opener = bz2.open if str(raw_path).endswith(".bz2") else open
        try:
            with opener(raw_path, "rt", encoding="ascii", errors="replace") as fh:
                header_lines: list[str] = []
                for line in fh:
                    header_lines.append(line)
                    if line.strip() == "/":
                        break
                else:
                    raise ParseError(f"{raw_path}: FERRE header terminator '/' not found")

                hdr = parse_ferre_header(header_lines)
                axis_names = hdr["axis_names"]
                axis_values = hdr["axis_values"]
                wave = hdr["wave"]
                npix = hdr["npix"]

                for combo in itertools.product(*axis_values):
                    line = fh.readline()
                    if not line:
                        break
                    params = {name: float(val) for name, val in zip(axis_names, combo)}
                    if effective_filters and not params_match(params, effective_filters):
                        continue
                    eddington = np.fromstring(line, sep=" ", dtype=np.float64)
                    if eddington.size != npix:
                        raise ParseError(
                            f"{raw_path}: spectrum {params} has {eddington.size} pixels, expected {npix}"
                        )
                    # Convert Eddington flux H -> surface flux F = 4*pi*H (erg/s/cm2/AA)
                    flux = 4.0 * np.pi * eddington
                    yield params, wave, flux
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"Failed to stream FERRE grid {raw_path}: {exc}") from exc
