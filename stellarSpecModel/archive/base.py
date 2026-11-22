"""Shared data structures for the archive adapters.

The classes here are deliberately dependency-free (numpy only) so that they can
be imported and unit-tested without touching the network.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator, Mapping, Sequence

import numpy as np

from ..excepts import SelectionError


#: Names of the axes that take part in interpolation.  Every grid produced by
#: the archive pipeline uses exactly these names so that ``SpecModel.get_flux``
#: keeps working with the existing public API.
CANONICAL_AXES = ("teff", "logg", "feh")

AXIS_ALIASES = {
    "teff": ("teff", "t_eff", "temperature", "temp"),
    "logg": ("logg", "log_g", "logg_cgs"),
    "feh": ("feh", "fe_h", "metallicity", "m_h", "metal", "z"),
}

FIXED_ALIASES = {
    "alpha": ("alpha", "afe", "alpha_fe", "a_fe"),
    "carbon": ("carbon", "cfe", "c_fe"),
    "nitrogen": ("nitrogen", "nfe", "n_fe"),
    "vmicro": ("vmicro", "vturb", "microturbulence", "micro"),
}


def canonical_axis_name(name: str) -> str | None:
    """Map a user-facing parameter name to its canonical axis name."""
    key = str(name).strip().lower()
    for canonical, aliases in AXIS_ALIASES.items():
        if key in aliases:
            return canonical
    return None


def canonical_fixed_name(name: str) -> str | None:
    key = str(name).strip().lower()
    for canonical, aliases in FIXED_ALIASES.items():
        if key in aliases:
            return canonical
    return None


@dataclass(frozen=True)
class AxisSpec:
    """Description of one interpolation axis."""

    name: str
    unit: str
    native: str
    aliases: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class ArchiveSpec:
    """Static description of an archive adapter."""

    name: str
    display_name: str
    homepage: str
    release: str
    doi: str | None
    license: str
    citations: tuple[str, ...]
    axes: Mapping[str, AxisSpec]
    fixed_axes: Mapping[str, float]
    resolutions: Mapping[str, str]
    default_resolution: str
    flux_units: str = "erg/s/cm2/AA"
    flux_kind: str = "surface"
    wave_medium: str = "vacuum"
    coverage: tuple[float, float] | None = None
    default_resample: Mapping[str, object] | None = None
    abundance_scale: str = ""
    description: str = ""
    notes: str = ""

    def axis(self, name: str) -> AxisSpec:
        return self.axes[name]


@dataclass(frozen=True)
class RemoteFile:
    """One downloadable archive product."""

    key: str
    url: str
    params: Mapping[str, float]
    resolution: str
    size: int | None = None
    checksum: str | None = None
    attrs: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Selection:
    """A parameter selection pushed down to the archive."""

    ranges: Mapping[str, tuple[float, float]]
    fixed: Mapping[str, float]
    resolution: str

    def matches(self, params: Mapping[str, float], *, tol: float = 1e-6) -> bool:
        for name, (low, high) in self.ranges.items():
            if name not in params:
                return False
            value = float(params[name])
            if value < low - tol or value > high + tol:
                return False
        for name, expected in self.fixed.items():
            if name not in params:
                continue
            if abs(float(params[name]) - float(expected)) > max(tol, 1e-3):
                return False
        return True

    def as_dict(self) -> dict:
        return {
            "ranges": {k: list(v) for k, v in self.ranges.items()},
            "fixed": dict(self.fixed),
            "resolution": self.resolution,
        }


def make_selection(spec: ArchiveSpec, ranges: Mapping[str, tuple[float, float]] | None,
                   fixed: Mapping[str, float] | None, resolution: str | None) -> Selection:
    """Validate and canonicalise a user selection for ``spec``."""
    ranges = dict(ranges or {})
    fixed = dict(fixed or {})

    for name in list(ranges):
        canonical = canonical_axis_name(name)
        if canonical is None or canonical not in spec.axes:
            raise SelectionError(
                f"Axis {name!r} is not available for archive {spec.name!r}. "
                f"Available axes: {sorted(spec.axes)}"
            )
        low, high = ranges.pop(name)
        if low > high:
            low, high = high, low
        ranges[canonical] = (float(low), float(high))

    for name in list(fixed):
        canonical = canonical_fixed_name(name)
        if canonical is None or canonical not in spec.fixed_axes:
            raise SelectionError(
                f"Fixed parameter {name!r} is not available for archive {spec.name!r}. "
                f"Available fixed parameters: {sorted(spec.fixed_axes)}"
            )
        fixed[canonical] = float(fixed.pop(name))

    for name, default in spec.fixed_axes.items():
        fixed.setdefault(name, float(default))

    resolution = resolution or spec.default_resolution
    if resolution not in spec.resolutions:
        raise SelectionError(
            f"Unknown resolution {resolution!r} for archive {spec.name!r}. "
            f"Available: {sorted(spec.resolutions)}"
        )

    return Selection(ranges=ranges, fixed=fixed, resolution=resolution)


@dataclass
class Manifest:
    """A pinned list of remote products plus their provenance."""

    archive: str
    release: str
    files: tuple[RemoteFile, ...]
    fingerprint: str
    source_urls: tuple[str, ...]
    created: str

    @classmethod
    def create(cls, archive: str, release: str, files: Sequence[RemoteFile],
               source_urls: Sequence[str]) -> "Manifest":
        files = tuple(files)
        fingerprint = _fingerprint(files)
        return cls(
            archive=archive,
            release=release,
            files=files,
            fingerprint=fingerprint,
            source_urls=tuple(source_urls),
            created=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict:
        return {
            "archive": self.archive,
            "release": self.release,
            "created": self.created,
            "fingerprint": self.fingerprint,
            "source_urls": list(self.source_urls),
            "files": [
                {
                    "key": f.key,
                    "url": f.url,
                    "params": dict(f.params),
                    "resolution": f.resolution,
                    "size": f.size,
                    "checksum": f.checksum,
                    "attrs": dict(f.attrs),
                }
                for f in self.files
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Manifest":
        files = tuple(
            RemoteFile(
                key=item["key"],
                url=item["url"],
                params={k: float(v) for k, v in item["params"].items()},
                resolution=item["resolution"],
                size=item.get("size"),
                checksum=item.get("checksum"),
                attrs=dict(item.get("attrs") or {}),
            )
            for item in data["files"]
        )
        return cls(
            archive=data["archive"],
            release=data["release"],
            files=files,
            fingerprint=data["fingerprint"],
            source_urls=tuple(data.get("source_urls") or ()),
            created=data.get("created", ""),
        )


def _fingerprint(files: Sequence[RemoteFile]) -> str:
    payload = []
    for f in files:
        payload.append({
            "key": f.key,
            "url": f.url,
            "params": {k: round(float(v), 6) for k, v in sorted(f.params.items())},
            "resolution": f.resolution,
        })
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class RawSpectrum:
    """A parsed spectrum in canonical physical units.

    ``flux`` is always linear, in ``erg s^-1 cm^-2 A^-1``.
    """

    wave: np.ndarray
    flux: np.ndarray
    params: Mapping[str, float]
    flux_kind: str = "surface"
    wave_medium: str = "vacuum"
    meta: Mapping[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        wave = np.asarray(self.wave, dtype=np.float64)
        flux = np.asarray(self.flux, dtype=np.float64)
        if wave.ndim != 1 or flux.ndim != 1 or wave.size != flux.size:
            raise ValueError("wave and flux must be 1D arrays of the same length")
        if wave.size < 2:
            raise ValueError("spectrum needs at least two wavelength points")
        if not np.all(np.isfinite(wave)):
            raise ValueError("non-finite wavelength values")
        if np.any(np.diff(wave) <= 0):
            raise ValueError("wavelength array must be strictly increasing")


@dataclass
class DownloadPlan:
    """Everything the user needs to decide whether a download is acceptable."""

    archive: str
    release: str
    selection: Selection
    files: tuple[RemoteFile, ...]
    estimated_bytes: int
    cached_files: int = 0

    @property
    def n_files(self) -> int:
        return len(self.files)

    def summary(self) -> str:
        fixed = ", ".join(f"{k}={v:g}" for k, v in sorted(self.selection.fixed.items()))
        ranges = ", ".join(
            f"{k}=[{lo:g}, {hi:g}]" for k, (lo, hi) in sorted(self.selection.ranges.items())
        )
        lines = [
            f"archive      : {self.archive} ({self.release})",
            f"resolution   : {self.selection.resolution}",
            f"parameters   : {ranges or '(archive default)'}",
            f"fixed        : {fixed or '(none)'}",
            f"files        : {self.n_files} ({self.cached_files} already cached)",
            f"estimated    : {format_bytes(self.estimated_bytes)}",
        ]
        return "\n".join(lines)


def format_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


class ArchiveAdapter:
    """Interface implemented by every archive adapter."""

    spec: ArchiveSpec

    #: Extra help shown by the CLI.
    help_text: str = ""

    def normalize_selection(self, ranges, fixed, resolution) -> Selection:
        return make_selection(self.spec, ranges, fixed, resolution)

    def discover(self, selection: Selection, cache, fetcher) -> Manifest:
        raise NotImplementedError

    def read(self, remote: RemoteFile, path) -> Iterator[RawSpectrum]:
        raise NotImplementedError

    def default_resample(self, selection: Selection):
        """Default wavelength resampling for this selection (or None)."""
        return self.spec.default_resample

    def common_wave(self, selection: Selection, cache, fetcher) -> np.ndarray | None:
        """Return the archive-native common wavelength grid, if it has one."""
        return None

    def estimate_file_size(self, remote: RemoteFile) -> int | None:
        return remote.size

    def coverage(self) -> tuple[float, float] | None:
        return self.spec.coverage

    def parameter_space(self) -> dict:
        """Human-readable ranges/values of the archive parameters (for the CLI)."""
        return {}
