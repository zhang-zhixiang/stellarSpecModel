"""Lightweight unified protocol and flat registry for spectral grid sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal, Mapping, Protocol

import numpy as np

from ...excepts import UnknownArchiveError


@dataclass(frozen=True)
class SourceMeta:
    """Explicit scientific metadata declared by every spectral grid source.

    Every source normalizes its output spectra to linear surface flux in
    ``erg/s/cm2/AA`` and Angstrom wavelengths, while explicitly declaring its
    native wavelength frame (vacuum / air / mixed) and raw flux convention so
    downstream resampling and HDF5 grids never suffer silent systematic errors.
    """

    name: str
    display_name: str
    homepage: str
    citations: tuple[str, ...]
    wave_frame: Literal["vacuum", "air", "mixed"]
    wave_frame_note: str
    flux_quantity: str
    raw_flux_units: str
    wave_air_threshold_aa: float | None = None
    flux_units: str = "erg/s/cm2/AA"
    wavelength_units: str = "Angstrom"
    abundance_scale: str = "[M/H]"
    coverage: tuple[float, float] | None = None
    resolutions: Mapping[int, str] = field(default_factory=dict)
    default_resolution: int = 50000
    file_format: Literal["fits", "gzip", "bz2", "zip", "text", "any"] = "any"
    param_info: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskItem:
    """One remote downloadable file plus its pre-parsed physical parameters."""

    task_id: str
    url: str
    filename: str
    params: dict[str, float]
    resolution: str
    expected_size: int | None = None
    extra: dict[str, str] = field(default_factory=dict)


def select_resolution_tier(
    resolutions: Mapping[int, str],
    default_resolution: int,
    target: int | str | None,
) -> str:
    """Choose the source tier closest to and >= ``target`` (or exact string match)."""
    if target is None:
        return resolutions[default_resolution]

    if isinstance(target, str):
        key = target.strip().lower()
        # Accept exact tier string (e.g. "r50000", "b50000", "hires")
        for tier in resolutions.values():
            if tier.lower() == key:
                return tier
        # Accept strings like "R50000", "50000", "b50000"
        digits = key.lstrip("rb")
        if digits.isdigit():
            target = int(digits)
        else:
            raise ValueError(
                f"Unknown resolution {target!r}. Available tiers: "
                f"{sorted(resolutions.items())}"
            )

    target_r = int(target)
    available = sorted(resolutions.keys())
    for r in available:
        if r >= target_r:
            return resolutions[r]
    # Requested R exceeds all available tiers -> fall back to highest available
    return resolutions[available[-1]]


def params_match(
    params: Mapping[str, float],
    filters: Mapping[str, tuple[float, float]],
    *,
    tol: float = 1e-5,
) -> bool:
    """Return True if all constrained parameters fall within their ``(lo, hi)`` bounds."""
    for name, (lo, hi) in filters.items():
        if name not in params:
            continue
        val = float(params[name])
        if val < lo - tol or val > hi + tol:
            return False
    return True


class GridSource(Protocol):
    """Minimal flat protocol every spectral template source implements."""

    meta: SourceMeta

    def select_resolution(self, target: int | str | None) -> str:
        """Map a target resolution (int or tier name) to a source tier tag."""
        ...

    def list_items(
        self,
        filters: Mapping[str, tuple[float, float]],
        resolution: str,
        fetcher,
        meta_dir: Path,
        *,
        refresh: bool = False,
    ) -> list[TaskItem]:
        """Discover and pre-filter remote files matching ``filters``."""
        ...

    def fetch_shared_wave(
        self,
        resolution: str,
        fetcher,
        shared_dir: Path,
    ) -> np.ndarray | None:
        """Download/load the shared wavelength grid if the source uses one."""
        ...

    def iter_spectra(
        self,
        raw_path: Path,
        item: TaskItem,
        shared_wave: np.ndarray | None,
        filters: Mapping[str, tuple[float, float]] | None = None,
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        """Yield ``(params, wave_angstrom, surface_flux_erg_s_cm2_AA)`` from ``raw_path``."""
        ...


# ---------------------------------------------------------------------------
# Flat source registry (no metaclasses or factories)
# ---------------------------------------------------------------------------
_SOURCES: dict[str, GridSource] = {}

_ALIASES: dict[str, str] = {
    "phoenix-aces": "phoenix",
    "phoenix_aces": "phoenix",
    "bosz": "bosz2024",
    "bosz-2024": "bosz2024",
    "bosz_2024": "bosz2024",
    "bosz-2017": "bosz2017",
    "bosz_2017": "bosz2017",
    "allende": "allende2018",
    "allende-2018": "allende2018",
    "allende_2018": "allende2018",
    "asset": "allende2018",
}


def _ensure_loaded() -> dict[str, GridSource]:
    if not _SOURCES:
        from .allende2018 import Allende2018Source
        from .bosz2017 import BOSZ2017Source
        from .bosz2024 import BOSZ2024Source
        from .phoenix import PhoenixSource

        for cls in (PhoenixSource, BOSZ2024Source, BOSZ2017Source, Allende2018Source):
            inst = cls()
            _SOURCES[inst.meta.name] = inst
    return _SOURCES


def get_source(name: str) -> GridSource:
    """Resolve a source name or alias to its ``GridSource`` instance."""
    sources = _ensure_loaded()
    key = str(name).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in sources:
        raise UnknownArchiveError(
            f"Unknown source {name!r}. Available sources: {sorted(sources)}"
        )
    return sources[key]


def list_sources() -> list[SourceMeta]:
    """Return metadata for all built-in spectral sources."""
    return [src.meta for src in _ensure_loaded().values()]


def describe_source(name: str) -> SourceMeta:
    """Return the ``SourceMeta`` of a named source."""
    return get_source(name).meta
