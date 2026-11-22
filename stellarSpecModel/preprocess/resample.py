"""Flux-conserving resampling onto a new wavelength grid."""

from __future__ import annotations

import numpy as np


def rebin_conserving(wave: np.ndarray, flux: np.ndarray,
                     new_wave: np.ndarray) -> np.ndarray:
    """Rebin a spectrum by integrating the flux over the new wavelength bins.

    The returned value for ``new_wave[i]`` is the average flux in the bin
    centred on that wavelength, so that ``sum(F_new * dlambda)`` is conserved
    for the overlapping range.  This is the same *physical* operation as
    ``spectool.pyrebin.rebin_padvalue`` but without edge padding: bins that
    fall outside the input range are returned as ``NaN`` instead of being
    silently padded with the edge values.
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    new_wave = np.asarray(new_wave, dtype=np.float64)

    if wave.size != flux.size:
        raise ValueError("wave and flux must have the same length")
    if new_wave.size < 2:
        raise ValueError("new_wave must contain at least two points")

    # Limiting range of the target grid.
    order = np.argsort(wave)
    wave = wave[order]
    flux = flux[order]
    keep = np.isfinite(wave) & np.isfinite(flux)
    wave = wave[keep]
    flux = flux[keep]

    # cumulative trapezoidal integral C(lambda) = int_{wave[0]}^{lambda} F dlambda
    cumulative = np.concatenate(
        ([0.0], np.cumsum(0.5 * (flux[1:] + flux[:-1]) * np.diff(wave)))
    )

    edges = _bin_edges(new_wave)
    edges = np.clip(edges, wave[0], wave[-1])
    widths = np.diff(edges)
    if np.any(widths <= 0):
        raise ValueError("new_wave must be strictly increasing")

    c_edges = np.interp(edges, wave, cumulative)
    return (c_edges[1:] - c_edges[:-1]) / widths


def _bin_edges(wave: np.ndarray) -> np.ndarray:
    """Bin edges for a (possibly log-spaced) wavelength grid."""
    ratios = wave[1:] / wave[:-1]
    log_spaced = np.allclose(ratios, ratios[0], rtol=1e-6)
    edges = np.empty(wave.size + 1, dtype=np.float64)
    if log_spaced:
        edges[1:-1] = np.sqrt(wave[:-1] * wave[1:])
        ratio = ratios[0]
        edges[0] = wave[0] / ratio
        edges[-1] = wave[-1] * ratio
    else:
        edges[1:-1] = 0.5 * (wave[:-1] + wave[1:])
        edges[0] = wave[0] - 0.5 * (wave[1] - wave[0])
        edges[-1] = wave[-1] + 0.5 * (wave[-1] - wave[-2])
    return edges


def resample_spectrum(wave: np.ndarray, flux: np.ndarray,
                      new_wave: np.ndarray) -> np.ndarray:
    """Resample ``flux`` onto ``new_wave``, avoiding work when grids match."""
    if wave.shape == new_wave.shape and np.allclose(wave, new_wave, rtol=1e-12, atol=0):
        return np.asarray(flux, dtype=np.float64)
    lo = max(wave[0], new_wave[0])
    hi = min(wave[-1], new_wave[-1])
    if hi <= lo:
        raise ValueError("spectrum and target grid do not overlap")
    mask = (new_wave >= lo) & (new_wave <= hi)
    result = np.full(new_wave.shape, np.nan, dtype=np.float64)
    result[mask] = rebin_conserving(wave, flux, new_wave[mask])
    return result
