"""Assemble a list of spectra into a :class:`SpecGrid`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from .. import config
from ..excepts import GridBuildError, SelectionError
from ..grid import SpecGrid
from .resample import resample_spectrum
from .wave import WaveSpec, bracket_wave, crop_wave

PREPROCESS_VERSION = "2"
CANONICAL_AXES = ("teff", "logg", "feh")
_LOG_EPS = np.finfo(np.float64).tiny


def _canonical_axis_key(v: float) -> float:
    """Scale-invariant 7-sig-fig key merging float32/float64 noise without colliding small scales."""
    val = float(f"{float(v):.7g}")
    return 0.0 if val == 0.0 else val


@dataclass
class RawSpectrum:
    """A single spectrum in canonical linear surface-flux units (``erg/s/cm2/AA``)."""

    wave: np.ndarray
    flux: np.ndarray
    params: Mapping[str, float]
    flux_units: str = "erg/s/cm2/AA"
    wavelength_units: str = "Angstrom"
    flux_kind: str = "surface"
    wave_frame: str = "vacuum"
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


class GridBuilder:
    """Collect spectra in memory and build a dense ``(axes..., n_wave)`` log10-flux cube."""

    def __init__(
        self,
        *,
        wave_spec: WaveSpec | None = None,
        wave_range: tuple[float, float] | None = None,
        native_wave: np.ndarray | None = None,
        zero_policy: str = "floor",
        dtype=np.float32,
        max_bytes: int | None = None,
        progress: Callable[[int, int | None], None] | None = None,
        expected_total: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ):
        if zero_policy not in ("floor", "nan"):
            raise ValueError("zero_policy must be 'floor' or 'nan'")
        self.wave_spec = wave_spec
        self.wave_range = wave_range
        self.native_wave = None if native_wave is None else np.asarray(native_wave, dtype=float)
        self.zero_policy = zero_policy
        self.dtype = np.dtype(dtype)
        self.max_bytes = int(max_bytes or config.GRID_BUILD_MAX_BYTES)
        self.progress = progress
        self.expected_total = expected_total
        self.extra_metadata = dict(metadata or {})

        self._rows: list[tuple[dict[str, float], np.ndarray]] = []
        self._target_wave: np.ndarray | None = None
        self._wave_frame: str | None = None
        self._n_zero = 0

    @property
    def target_wave(self) -> np.ndarray | None:
        return self._target_wave

    @property
    def n_spectra(self) -> int:
        return len(self._rows)

    def add(self, spectrum: RawSpectrum) -> None:
        spectrum.validate()
        wave = np.asarray(spectrum.wave, dtype=np.float64)
        flux = np.asarray(spectrum.flux, dtype=np.float64)
        if self._wave_frame is None:
            self._wave_frame = spectrum.wave_frame

        if self.wave_range is not None:
            if self.wave_spec is not None and self.wave_spec.kind != "native":
                wave, flux = bracket_wave(wave, flux, self.wave_range)
            else:
                mask = (wave >= self.wave_range[0]) & (wave <= self.wave_range[1])
                if not np.any(mask):
                    raise SelectionError(
                        f"spectrum for {dict(spectrum.params)} has no overlap with "
                        f"wave_range={self.wave_range}"
                    )
                wave, flux = wave[mask], flux[mask]

        if self._target_wave is None:
            self._target_wave = self._initialise_target(wave)

        flux = resample_spectrum(wave, flux, self._target_wave)

        with np.errstate(divide="ignore", invalid="ignore"):
            if self.zero_policy == "floor":
                finite = np.isfinite(flux)
                positive = flux[finite & (flux > 0)]
                floor = float(np.median(positive)) * 1e-30 if positive.size else _LOG_EPS
                bad_zero = finite & (flux <= 0)
                self._n_zero += int(np.count_nonzero(bad_zero))
                # Floor ONLY finite non-positive pixels; preserve NaN (out-of-coverage bins) as NaN.
                flux = np.where(bad_zero, floor, np.where(finite, flux, np.nan))
                log_flux = np.log10(flux)
            else:
                flux = np.where(np.isfinite(flux) & (flux > 0), flux, np.nan)
                log_flux = np.log10(flux)

        log_flux = np.asarray(log_flux, dtype=self.dtype)
        params = {
            ("feh" if str(k) == "mh" else str(k)): float(v)
            for k, v in spectrum.params.items()
        }
        self._rows.append((params, log_flux))

        if self.progress is not None:
            self.progress(len(self._rows), self.expected_total)

        estimated = (2 * len(self._rows) + 1) * log_flux.size * self.dtype.itemsize
        if estimated > self.max_bytes:
            raise GridBuildError(
                f"Building this grid would need about "
                f"{estimated / 1024 ** 3:.2f} GiB, above the configured limit "
                f"({self.max_bytes / 1024 ** 3:.2f} GiB)."
            )

    def _initialise_target(self, first_wave: np.ndarray) -> np.ndarray:
        if self.wave_spec is None or self.wave_spec.kind == "native":
            if self.native_wave is not None:
                target = crop_wave(self.native_wave, self.wave_range)
                mask = (target >= first_wave[0]) & (target <= first_wave[-1])
                target = target[mask]
                if target.size >= 2:
                    return target
            return crop_wave(first_wave, self.wave_range)

        bounds = self.wave_range or (float(first_wave[0]), float(first_wave[-1]))
        low = max(float(bounds[0]), float(first_wave[0]))
        high = min(float(bounds[1]), float(first_wave[-1]))
        if high <= low:
            raise SelectionError(
                f"requested wavelength range {bounds} does not overlap the "
                f"spectrum coverage [{first_wave[0]:g}, {first_wave[-1]:g}]"
            )
        return self.wave_spec.build(native=self.native_wave, default_range=(low, high))

    def build(self) -> SpecGrid:
        if not self._rows:
            raise GridBuildError("no spectra were collected")

        axis_names, singleton = self._axis_names()
        axes = {}
        index_maps = {}
        for name in axis_names:
            unique = np.unique([_canonical_axis_key(row[0][name]) for row in self._rows])
            axes[name] = unique.astype(np.float64)
            index_maps[name] = {_canonical_axis_key(v): i for i, v in enumerate(unique)}

        shape = tuple(axes[name].size for name in axis_names)
        n_wave = self._target_wave.size
        tensor = np.full(shape + (n_wave,), np.nan, dtype=self.dtype)
        grid_parameters = {
            name: np.full(shape, np.nan, dtype=np.float64) for name in axis_names
        }

        seen = set()
        for params, log_flux in self._rows:
            index = tuple(index_maps[name][_canonical_axis_key(params[name])] for name in axis_names)
            if index in seen:
                raise GridBuildError(
                    "duplicate parameter combination after rounding: "
                    + ", ".join(f"{n}={params[n]:g}" for n in axis_names)
                )
            seen.add(index)
            tensor[index] = log_flux
            for name in axis_names:
                grid_parameters[name][index] = params[name]

        valid_mask = np.all(np.isfinite(tensor), axis=-1)
        wave_frame = self._wave_frame or "vacuum"

        metadata = {
            "kind": "archive",
            "flux_scale": "log10",
            "flux_units": "erg/s/cm2/AA",
            "flux_kind": "surface",
            "wavelength_units": "Angstrom",
            "wave_medium": wave_frame,
            "wave_frame": wave_frame,
            "wave_sampling": _detect_sampling(self._target_wave),
            "storage": "dense",
            "fixed_parameters": singleton,
            "preprocessing_version": PREPROCESS_VERSION,
            "n_nodes": int(np.prod(shape)),
            "n_valid": int(valid_mask.sum()),
            "n_zero_floored": int(self._n_zero),
            "is_derived": False,
        }
        metadata.update(self.extra_metadata)

        return SpecGrid(
            wave=self._target_wave,
            axes=axes,
            axis_names=axis_names,
            flux_tensor=tensor,
            valid_mask=valid_mask,
            grid_parameters=grid_parameters,
            metadata=metadata,
        )

    def _axis_names(self) -> tuple[tuple[str, ...], dict[str, float]]:
        ordered = [k for k in CANONICAL_AXES if all(k in row[0] for row in self._rows)]
        for k in sorted(self._rows[0][0].keys()):
            if k not in ordered and all(k in row[0] for row in self._rows):
                ordered.append(k)
        if not ordered:
            raise GridBuildError("no common parameter axes found across spectra")

        names = []
        singleton: dict[str, float] = {}
        for name in ordered:
            values = np.unique([_canonical_axis_key(row[0][name]) for row in self._rows])
            if values.size >= 2:
                names.append(name)
            elif values.size == 1:
                singleton[name] = float(values[0])
        if not names:
            raise GridBuildError(
                "every axis contains only one unique value; widen at least one range"
            )
        return tuple(names), singleton


def _detect_sampling(wave: np.ndarray) -> str:
    if wave.size < 3:
        return "custom"
    dlog = np.diff(np.log(wave))
    if np.allclose(dlog, dlog[0], rtol=1e-4):
        return "log"
    dwave = np.diff(wave)
    if np.allclose(dwave, dwave[0], rtol=1e-5):
        return "linear"
    return "custom"
