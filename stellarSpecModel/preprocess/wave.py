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


def bracket_wave(
    wave: np.ndarray,
    flux: np.ndarray,
    bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(wave, flux)`` to ``bounds`` plus 1 bracketing source pixel on each side.

    Used before flux-conserving resampling so the outermost bins of a target
    grid spanning ``bounds`` retain full bin-edge coverage when the input
    spectrum extends beyond ``bounds``.
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    low, high = float(bounds[0]), float(bounds[1])
    if wave.size == 0 or wave[-1] < low or wave[0] > high:
        raise SelectionError(
            f"wavelength range [{low}, {high}] does not overlap the spectrum "
            f"[{float(wave[0]):g}, {float(wave[-1]):g}]"
        )
    lo_idx = max(0, int(np.searchsorted(wave, low, side="right")) - 2)
    hi_idx = min(wave.size - 1, int(np.searchsorted(wave, high, side="left")) + 1)
    return wave[lo_idx : hi_idx + 1], flux[lo_idx : hi_idx + 1]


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
    res_val = spec.get("resolution") if spec.get("resolution") is not None else spec.get("R")
    if method is None:
        if "dln" in spec:
            return WaveSpec(kind="dln", value=float(spec["dln"]))
        if res_val is not None:
            return WaveSpec(kind="R", value=float(res_val))
        raise SelectionError("resample dict needs 'method' (log/linear), 'resolution'/'R', or 'grid'")
    method = str(method).lower()
    if method in ("log", "dln"):
        if res_val is not None:
            if "step" in spec or "dln" in spec:
                raise SelectionError("cannot specify both 'step'/'dln' and 'resolution'/'R'")
            return WaveSpec(kind="R", value=float(res_val))
        if "step" not in spec and "dln" not in spec:
            raise SelectionError("log resampling needs 'step' (delta ln lambda) or 'resolution'")
        return WaveSpec(kind="dln", value=float(spec["step"] if "step" in spec else spec["dln"]))
    if method in ("linear", "lin"):
        if res_val is not None:
            raise SelectionError("'resolution' is only supported with logarithmic resampling")
        if "step" not in spec:
            raise SelectionError("linear resampling needs 'step' (Angstrom)")
        return WaveSpec(kind="linear", value=float(spec["step"]))
    if method in ("r", "R"):
        val = res_val if res_val is not None else spec.get("step")
        if val is None:
            raise SelectionError("R resampling needs 'resolution' or 'step'")
        return WaveSpec(kind="R", value=float(val))
    raise SelectionError(f"unsupported resampling method {method!r}")


# ---------------------------------------------------------------------------
# Vacuum <-> Air wavelength conversions (Ciddor 1996 / IAU standard)
# ---------------------------------------------------------------------------
def _ciddor_refractive_index(wave_vac_aa: np.ndarray) -> np.ndarray:
    """Refractive index of standard air ``n(lambda_vac)`` (Ciddor 1996, Appl. Opt. 35, 1566)."""
    sigma2 = (1.0e4 / wave_vac_aa) ** 2  # wavenumber squared in um^-2
    return 1.0 + 0.05792105 / (238.0185 - sigma2) + 0.00167917 / (57.362 - sigma2)


def vacuum_to_air(
    wave_vac: np.ndarray,
    *,
    threshold_aa: float = 2000.0,
) -> np.ndarray:
    """Convert vacuum wavelengths (Angstrom) to standard air wavelengths (Angstrom).

    Uses the Ciddor (1996) / IAU dispersion relation.  Wavelengths strictly
    below ``threshold_aa`` (default ``2000.0`` Angstrom) are returned unchanged
    in vacuum, following standard astronomical convention.
    """
    wave = np.asarray(wave_vac, dtype=np.float64)
    out = wave.copy()
    mask = np.isfinite(wave) & (wave >= float(threshold_aa))
    if np.any(mask):
        w = wave[mask]
        out[mask] = w / _ciddor_refractive_index(w)
    return out


def air_to_vacuum(
    wave_air: np.ndarray,
    *,
    threshold_aa: float = 2000.0,
) -> np.ndarray:
    """Convert standard air wavelengths (Angstrom) to vacuum wavelengths (Angstrom).

    Inverts the Ciddor (1996) / IAU relation via fixed-point iteration to
    machine precision (< 1e-12 A).  Wavelengths strictly below ``threshold_aa``
    (default ``2000.0`` Angstrom) are returned unchanged.
    """
    wave = np.asarray(wave_air, dtype=np.float64)
    out = wave.copy()
    mask = np.isfinite(wave) & (wave >= float(threshold_aa))
    if np.any(mask):
        w_air = wave[mask]
        w_vac = w_air * _ciddor_refractive_index(w_air)
        # 2 fixed-point iterations converge to < 1e-12 Angstrom
        w_vac = w_air * _ciddor_refractive_index(w_vac)
        w_vac = w_air * _ciddor_refractive_index(w_vac)
        out[mask] = w_vac
    return out


def to_vacuum(
    wave: np.ndarray,
    wave_frame: str,
    *,
    air_threshold_aa: float | None = 2000.0,
) -> np.ndarray:
    """Unify wavelengths to vacuum Angstroms according to ``wave_frame``.

    - ``"vacuum"``: returned as a float64 copy unchanged.
    - ``"air"`` or ``"mixed"``: converts wavelengths ``>= air_threshold_aa``
      (default ``2000.0`` A) from air to vacuum using :func:`air_to_vacuum`,
      leaving UV wavelengths ``< air_threshold_aa`` untouched.
    """
    frame = str(wave_frame).strip().lower()
    arr = np.asarray(wave, dtype=np.float64)
    if frame == "vacuum":
        return arr.copy()
    if frame in ("air", "mixed"):
        thresh = 2000.0 if air_threshold_aa is None else float(air_threshold_aa)
        return air_to_vacuum(arr, threshold_aa=thresh)
    raise ValueError(
        f"Unsupported wave_frame {wave_frame!r}; expected 'vacuum', 'air', or 'mixed'."
    )
