import numpy as np
import pytest

from stellarSpecModel.excepts import GridBuildError
from stellarSpecModel.preprocess.builder import GridBuilder, RawSpectrum
from stellarSpecModel.preprocess.resample import _bin_edges, rebin_conserving, resample_spectrum
from stellarSpecModel.preprocess.wave import WaveSpec, wave_spec_from_user


def _raw(wave, teff, logg, feh):
    flux = 1e5 + 1e4 * np.sin(wave / 200.0 + teff / 1000.0)
    return RawSpectrum(
        wave=np.array(wave, dtype=float),
        flux=flux,
        params={"teff": teff, "logg": logg, "feh": feh, "alpha": 0.0},
    )


def test_rebin_conserves_integral():
    rng = np.random.default_rng(0)
    wave = np.linspace(3000, 8000, 2000)
    flux = 1000 + 500 * np.sin(wave / 300) + rng.normal(0, 1, wave.size)
    new_wave = np.geomspace(3000, 8000, 500)
    out = rebin_conserving(wave, flux, new_wave)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    integral_old = trapz(flux, wave)
    integral_new = trapz(out, new_wave)
    assert abs(integral_new / integral_old - 1) < 5e-3


def test_resample_identity():
    wave = np.geomspace(3000, 8000, 100)
    flux = np.linspace(1.0, 2.0, 100)
    np.testing.assert_allclose(resample_spectrum(wave, flux, wave), flux)


def test_rebin_conserving_identity_no_smoothing():
    """rebin_conserving onto the identical grid must preserve sharp lines with zero smoothing."""
    wave = np.linspace(6550.0, 6575.0, 251)
    flux = 1.0 - 0.8 * np.exp(-0.5 * ((wave - 6563.0) / 0.12) ** 2)
    out = rebin_conserving(wave, flux, wave)
    np.testing.assert_allclose(out, flux, rtol=1e-12, atol=1e-12)


def test_log_bin_edges_outer_width_matches_interior():
    """Outer log-spaced bin edges must use sqrt(ratio) so every pixel has equal d(ln lambda)."""
    wave = np.geomspace(3000.0, 10000.0, 200)
    edges = _bin_edges(wave)
    ratio = wave[1] / wave[0]
    bin_ratios = edges[1:] / edges[:-1]
    np.testing.assert_allclose(bin_ratios, ratio, rtol=1e-12)


def test_rebin_downsampling_narrow_line_accuracy():
    """High-R to Med-R downsampling of a narrow Gaussian line matches exact bin averages."""
    from scipy.special import erf

    w_hi = np.geomspace(5000.0, 7000.0, 50000)
    f_hi = 1.0 - 0.8 * np.exp(-0.5 * ((w_hi - 6563.0) / 0.3) ** 2)
    w_med = np.geomspace(5100.0, 6900.0, 5000)

    out = resample_spectrum(w_hi, f_hi, w_med)
    edges = _bin_edges(w_med)
    exact_cdf = edges - 0.8 * 0.3 * np.sqrt(np.pi / 2.0) * erf(
        (edges - 6563.0) / (0.3 * np.sqrt(2.0))
    )
    exact = np.diff(exact_cdf) / np.diff(edges)
    assert np.max(np.abs(out - exact)) < 1e-4


def test_rebin_handles_unsorted_nan_and_out_of_bounds():
    wave = np.linspace(4000.0, 6000.0, 201)
    flux = np.full_like(wave, 5.0)
    # Introduce an interior NaN and reverse the order
    flux[50] = np.nan
    rev_wave = wave[::-1].copy()
    rev_flux = flux[::-1].copy()

    target = np.linspace(3500.0, 6500.0, 61)
    out = resample_spectrum(rev_wave, rev_flux, target)

    # Out-of-bounds pixels must be NaN (never padded with 0 or edge constant)
    assert np.all(np.isnan(out[target < 4000.0]))
    assert np.all(np.isnan(out[target > 6000.0]))
    # In-bounds pixels must remain finite and equal to 5.0 despite the single input NaN
    in_bounds = (target >= 4000.0) & (target <= 6000.0)
    np.testing.assert_allclose(out[in_bounds], 5.0, rtol=1e-12)


def test_wave_spec_log():
    spec = WaveSpec(kind="dln", value=1e-4, range=(3000, 10000))
    wave = spec.build()
    dlog = np.diff(np.log(wave))
    assert np.allclose(dlog, 1e-4, rtol=1e-6)
    assert wave[0] == pytest.approx(3000)
    assert wave[-1] <= 10000


def test_wave_spec_from_user_forms():
    assert wave_spec_from_user(None) is None
    assert wave_spec_from_user({"method": "log", "step": 1e-4}).kind == "dln"
    assert wave_spec_from_user({"method": "linear", "step": 1.0}).kind == "linear"
    grid = np.linspace(4000, 5000, 10)
    assert wave_spec_from_user({"grid": grid}).kind == "array"


def test_builder_missing_combination_becomes_nan():
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder()
    for teff in (3000.0, 4000.0):
        for logg in (2.0, 4.0):
            if (teff, logg) == (4000.0, 4.0):
                continue
            builder.add(_raw(wave, teff, logg, 0.0))
    grid = builder.build()
    assert grid.shape == (2, 2)
    assert grid.valid_mask.sum() == 3
    assert np.isnan(grid.flux_tensor[1, 1]).all()
    with pytest.raises(ValueError):
        from stellarSpecModel.specmodel import SpecModel
        SpecModel(grid).get_flux(teff=4000.0, logg=4.0, feh=0.0)


def test_builder_singleton_axis_becomes_fixed():
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder()
    for teff in (3000.0, 4000.0):
        for logg in (2.0, 4.0):
            builder.add(_raw(wave, teff, logg, 0.0))
    grid = builder.build()
    assert grid.axis_names == ("teff", "logg")
    assert grid.metadata["fixed_parameters"]["feh"] == 0.0


def test_builder_duplicate_raises():
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder()
    builder.add(_raw(wave, 3000.0, 2.0, 0.0))
    builder.add(_raw(wave, 3000.0, 2.0, 0.0))
    builder.add(_raw(wave, 4000.0, 4.0, 0.0))
    with pytest.raises(GridBuildError):
        builder.build()


def test_zero_policy_floor_keeps_finite_values():
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder(zero_policy="floor")
    for teff in (3000.0, 4000.0):
        for logg in (2.0, 4.0):
            spectrum = _raw(wave, teff, logg, 0.0)
            spectrum.flux[0:2] = 0.0
            builder.add(spectrum)
    grid = builder.build()
    assert np.all(np.isfinite(grid.flux_tensor))
    assert grid.valid_mask.all()
