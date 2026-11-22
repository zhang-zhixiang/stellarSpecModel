"""Wavelength grid specification and flux-conserving resampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..excepts import SelectionError


@dataclass(frozen=True)
class WaveSpec:
    """Desired output wavelength grid.

    ``kind`` is one of ``native``, ``dln``, ``R``, ``linear``, ``array``.
    """

    kind: str = "native"
    value: float | np.ndarray | None = None
    range: tuple[float, float] | None = None

    def build(self, *, native: np.ndarray | None = None,
              default_range: tuple[float, float] | None = None) -> np.ndarray:
        bounds = self.range or default_range
        if self.kind == "native":
            if native is None:
                raise SelectionError("native wavelength grid requested but none is available")
            return crop_wave(native, bounds)

        if bounds is None:
            raise SelectionError(f"a wavelength range is required for '{self.kind}' resampling")
        low, high = float(bounds[0]), float(bounds[1])
        if low <= 0 or high <= low:
            raise SelectionError(f"invalid wavelength range {bounds}")

        if self.kind == "array":
            grid = np.asarray(self.value, dtype=np.float64)
            return crop_wave(grid, (low, high))

        if self.kind in ("dln", "R"):
            step = float(self.value)
            if self.kind == "R":
                if step <= 0:
                    raise SelectionError("R must be positive")
                step = 1.0 / step
            if step <= 0:
                raise SelectionError("wavelength step must be positive")
            n = int(np.floor(np.log(high / low) / step)) + 1
            n = max(n, 2)
            grid = low * np.exp(np.arange(n) * step)
            return grid

        if self.kind == "linear":
            step = float(self.value)
            if step <= 0:
                raise SelectionError("wavelength step must be positive")
            n = int(np.floor((high - low) / step)) + 1
            n = max(n, 2)
            return np.linspace(low, high, n)

        raise SelectionError(f"unknown wavelength specification kind {self.kind!r}")


def crop_wave(wave: np.ndarray, bounds: tuple[float, float] | None) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float64)
    if bounds is None:
        return wave
    low, high = bounds
    mask = (wave >= low) & (wave <= high)
    if not np.any(mask):
        raise SelectionError(
            f"wavelength range [{low}, {high}] does not overlap the spectrum "
            f"[{wave.min():g}, {wave.max():g}]"
        )
    return wave[mask]


def wave_spec_from_user(spec: Mapping | WaveSpec | None) -> WaveSpec | None:
    """Normalise the public ``resample=`` argument."""
    if spec is None or isinstance(spec, WaveSpec):
        return spec
    if not isinstance(spec, Mapping):
        raise SelectionError(
            "resample must be a dict like {'method': 'log', 'step': 1e-4}, "
            "{'grid': array}, or a WaveSpec"
        )
    if "grid" in spec:
        return WaveSpec(kind="array", value=np.asarray(spec["grid"], dtype=np.float64))
    method = spec.get("method")
    if method is None:
        if "dln" in spec:
            return WaveSpec(kind="dln", value=float(spec["dln"]))
        if "R" in spec:
            return WaveSpec(kind="R", value=float(spec["R"]))
        raise SelectionError("resample dict needs 'method' (log/linear) or 'grid'")
    method = str(method).lower()
    if method in ("log", "dln"):
        if "step" not in spec and "dln" not in spec:
            raise SelectionError("log resampling needs 'step' (delta ln lambda)")
        return WaveSpec(kind="dln", value=float(spec["step"] if "step" in spec else spec["dln"]))
    if method in ("linear", "lin"):
        if "step" not in spec:
            raise SelectionError("linear resampling needs 'step' (Angstrom)")
        return WaveSpec(kind="linear", value=float(spec["step"]))
    if method in ("r", "R"):
        return WaveSpec(kind="R", value=float(spec["step"]))
    raise SelectionError(f"unsupported resampling method {method!r}")
