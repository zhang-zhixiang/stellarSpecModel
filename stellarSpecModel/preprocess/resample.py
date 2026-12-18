"""Flux-conserving resampling onto a new wavelength grid."""

from __future__ import annotations

import numpy as np


def rebin_conserving(wave: np.ndarray, flux: np.ndarray,
                     new_wave: np.ndarray) -> np.ndarray:
    """Rebin a spectrum by exact pixel-overlap integration onto ``new_wave``.

    Each input pixel ``i`` is treated as a piecewise-constant bin bounded by
    its bin edges ``old_edges[i:i+2]`` (the same physical pixel-overlap model
    as ``spectool.pyrebin.rebin(..., interp_kind='linear')``).  Evaluating the
    cumulative integral on ``old_edges`` and interpolating linearly onto
    ``new_edges`` gives the exact analytical overlap average over every target
    bin:

    - Exact flux conservation over overlapping wavelength coverage.
    - Exact identity preservation (no artificial ``[0.25, 0.5, 0.25]``
      smoothing when ``new_wave`` is close to ``wave``).
    - Safe handling of unsorted inputs, non-finite pixels, and out-of-bounds
      target bins (returned as ``NaN`` instead of silently padding with zeros
      or edge constants).
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    new_wave = np.asarray(new_wave, dtype=np.float64)

    if wave.ndim != 1 or flux.ndim != 1 or wave.size != flux.size:
        raise ValueError("wave and flux must be 1D arrays of the same length")
    if wave.size < 2:
        raise ValueError("wave must contain at least two points")
    if new_wave.ndim != 1 or new_wave.size < 2:
        raise ValueError("new_wave must contain at least two points")
    if not np.all(np.isfinite(new_wave)) or np.any(new_wave[1:] <= new_wave[:-1]):
        raise ValueError("new_wave must be finite and strictly increasing")

    # Fast path: skip masking / sorting when inputs are already finite & sorted.
    if not (np.all(np.isfinite(wave)) and np.all(np.isfinite(flux))):
        keep = np.isfinite(wave) & np.isfinite(flux)
        wave = wave[keep]
        flux = flux[keep]
        if wave.size < 2:
            raise ValueError("at least two finite (wave, flux) points are required")

    if np.any(wave[1:] < wave[:-1]):
        order = np.argsort(wave)
        wave = wave[order]
        flux = flux[order]

    old_edges = _bin_edges(wave)
    new_edges = _bin_edges(new_wave)

    # Exact piecewise-linear cumulative integral on input bin edges
    cdf = np.empty(wave.size + 1, dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(flux * np.diff(old_edges), out=cdf[1:])

    clipped = np.clip(new_edges, old_edges[0], old_edges[-1])
    widths = np.diff(clipped)
    c_edges = np.interp(clipped, old_edges, cdf)

    out = np.full(new_wave.size, np.nan, dtype=np.float64)
    covered = widths > 0.0
    out[covered] = (c_edges[1:][covered] - c_edges[:-1][covered]) / widths[covered]
    return out


def _bin_edges(wave: np.ndarray) -> np.ndarray:
    """Compute N+1 bin edges for an N-point (linear, log, or arbitrary) grid."""
    edges = np.empty(wave.size + 1, dtype=np.float64)
    log_spaced = False
    if wave[0] > 0 and wave.size >= 3:
        # O(1) pre-check before allocating a full ratio array on large grids
        r0 = wave[1] / wave[0]
        r_mid = wave[wave.size // 2] / wave[wave.size // 2 - 1]
        r_end = wave[-1] / wave[-2]
        if (
            abs(r_mid - r0) <= 1e-5 * r0
            and abs(r_end - r0) <= 1e-5 * r0
        ):
            ratios = wave[1:] / wave[:-1]
            log_spaced = bool(np.max(np.abs(ratios - r0)) <= 1e-6 * r0)

    if log_spaced:
        edges[1:-1] = np.sqrt(wave[:-1] * wave[1:])
        sqrt_ratio = np.sqrt(wave[1] / wave[0])
        edges[0] = wave[0] / sqrt_ratio
        edges[-1] = wave[-1] * sqrt_ratio
    else:
        edges[1:-1] = 0.5 * (wave[:-1] + wave[1:])
        edges[0] = wave[0] - 0.5 * (wave[1] - wave[0])
        edges[-1] = wave[-1] + 0.5 * (wave[-1] - wave[-2])
    return edges


def resample_spectrum(wave: np.ndarray, flux: np.ndarray,
                      new_wave: np.ndarray) -> np.ndarray:
    """Resample ``flux`` onto ``new_wave``, avoiding work when grids match."""
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    new_wave = np.asarray(new_wave, dtype=np.float64)

    if wave.shape == new_wave.shape and np.allclose(wave, new_wave, rtol=1e-12, atol=0):
        return flux.copy()

    w_min = float(wave.min())
    w_max = float(wave.max())
    if not (np.isfinite(w_min) and np.isfinite(w_max)):
        w_min = float(np.nanmin(wave))
        w_max = float(np.nanmax(wave))
    lo = max(w_min, float(new_wave[0]))
    hi = min(w_max, float(new_wave[-1]))
    if hi <= lo:
        raise ValueError("spectrum and target grid do not overlap")

    result = rebin_conserving(wave, flux, new_wave)
    result[(new_wave < w_min) | (new_wave > w_max)] = np.nan
    return result
