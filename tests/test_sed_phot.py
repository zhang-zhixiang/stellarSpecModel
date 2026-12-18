import importlib
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from stellarSpecModel.grid import SpecGrid
from stellarSpecModel.specmodel import SpecModel


class _FakeQuantity:
    def __init__(self, value):
        self.value = value
        self.magnitude = value

    def to(self, _unit):
        return self


class _FakeFilter:
    def __init__(self, wave_aa, leff_aa, width_aa, vega_f0=3.6e-9):
        self.wavelength = _FakeQuantity(np.asarray(wave_aa, dtype=np.float64))
        self.transmit = np.ones_like(wave_aa, dtype=np.float64)
        self.leff = _FakeQuantity(float(leff_aa))
        self.width = _FakeQuantity(float(width_aa))
        self.Vega_zero_flux = _FakeQuantity(float(vega_f0))


class _FakePyphotLib:
    def __init__(self):
        self._filters = {
            "SDSS_g": _FakeFilter(np.linspace(4200.0, 5200.0, 21), 4700.0, 1000.0),
            "SDSS_r": _FakeFilter(np.linspace(5600.0, 6800.0, 21), 6200.0, 1200.0),
            "2MASS_J": _FakeFilter(np.linspace(11500.0, 13500.0, 21), 12500.0, 2000.0, vega_f0=3.1e-10),
            "GROUND_JOHNSON_V": _FakeFilter(np.linspace(5000.0, 6000.0, 21), 5500.0, 900.0, vega_f0=3.6e-9),
        }
        self.content = list(self._filters.keys())

    def __getitem__(self, key):
        return self._filters[key]


@pytest.fixture
def sed_modules(monkeypatch):
    """Import phot_util, SED_model and binary_SED_model with lightweight pyphot/extinction stubs."""
    fake_pyphot = types.ModuleType("pyphot")
    lib = _FakePyphotLib()
    fake_pyphot.get_library = lambda: lib

    fake_ext = types.ModuleType("extinction")
    fake_ext.fitzpatrick99 = lambda wave, av, rv: np.zeros_like(wave, dtype=np.float64)
    fake_ext.apply = lambda ext, flux: np.asarray(flux, dtype=np.float64) * 10.0 ** (-0.4 * ext)

    monkeypatch.setitem(sys.modules, "pyphot", fake_pyphot)
    monkeypatch.setitem(sys.modules, "extinction", fake_ext)
    monkeypatch.setitem(sys.modules, "spectool", None)

    for mod_name in (
        "stellarSpecModel.phot_util",
        "stellarSpecModel.SED_model",
        "stellarSpecModel.binary_SED_model",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    phot_util = importlib.import_module("stellarSpecModel.phot_util")
    sed_mod = importlib.import_module("stellarSpecModel.SED_model")
    bin_mod = importlib.import_module("stellarSpecModel.binary_SED_model")
    return phot_util, sed_mod, bin_mod


def _make_wide_specmodel():
    wave = np.geomspace(3000.0, 15000.0, 400)
    axes = {
        "teff": np.array([4000.0, 6000.0]),
        "logg": np.array([3.5, 4.5]),
        "feh": np.array([-0.5, 0.0]),
    }
    slope = 7.0 - 0.5 * (wave - 3000.0) / 12000.0
    flux = np.broadcast_to(slope, (2, 2, 2, wave.size)).astype(np.float32).copy()
    grid = SpecGrid(wave, axes, ("teff", "logg", "feh"), flux, metadata={"id": "sed_test"})
    return SpecModel(grid)


def test_phot_util_flux_to_mag_maps_filter_aliases(sed_modules):
    phot_util, _, _ = sed_modules

    # Alias names like 'SDSSr' and '2MASSJ' must map via filtername2pyphotname before checking _lib.content
    for alias in ("SDSSr", "2MASSJ", "JV"):
        flux, ferr = phot_util.mag_to_flux(15.0, 0.05, alias)
        mag, merr = phot_util.flux_to_mag(flux, ferr, alias)
        assert mag == pytest.approx(15.0, rel=1e-6)
        assert merr == pytest.approx(0.05, rel=1e-6)

    # Unknown filter still returns (nan, nan)
    m_unk, e_unk = phot_util.flux_to_mag(1e-15, 1e-16, "NOT_A_FILTER")
    assert np.isnan(m_unk) and np.isnan(e_unk)


def test_sed_and_observed_sed_with_modern_specmodel(sed_modules):
    _, sed_mod, _ = sed_modules
    model = _make_wide_specmodel()

    # 1. SEDModel accepts modern SpecModel and plots onto a caller-provided Axes
    sed = sed_mod.SEDModel(
        bands=["SDSSg", "SDSSr", "2MASSJ"],
        teff=5000.0,
        logg=4.0,
        feh=0.0,
        R=1.0,
        distance=10.0,
        Av=0.0,
        specmodel=model,
    )
    waves, fluxes = sed.get_SED()
    assert waves.shape == (3,)
    assert np.all(np.isfinite(fluxes)) and np.all(fluxes > 0)

    fig, ax = plt.subplots()
    try:
        ret_ax = sed.plot(ax=ax, show=False)
        assert ret_ax is ax
        assert len(ax.lines) > 0
    finally:
        plt.close(fig)

    # 2. ObservedSEDModel initializes sys_errs properly, computes chisq & log_likelihood, and plots on ax
    obs = sed_mod.ObservedSEDModel(
        bands=["SDSSg", "SDSSr"],
        teff=5000.0,
        logg=4.0,
        feh=0.0,
        R=1.0,
        distance=10.0,
        Av=0.0,
        specmodel=model,
        observed_fluxes=list(fluxes[:2] * 1.02),
        observed_errors=list(fluxes[:2] * 0.05),
    )
    assert len(obs.sys_errs) == 2
    chisq = obs.get_chisq()
    assert np.isfinite(chisq) and chisq > 0
    lnl = obs.get_log_likelihood()
    assert np.isfinite(lnl)

    # Adding multiple bands keeps sys_errs aligned
    obs.add_data(["2MASSJ"], obs_fluxes=[fluxes[2]], obs_flux_errs=[fluxes[2] * 0.05])
    assert len(obs.sys_errs) == 3
    assert np.isfinite(obs.get_log_likelihood())

    fig2, ax2 = plt.subplots()
    try:
        assert obs.plot(ax=ax2, show=False) is ax2
    finally:
        plt.close(fig2)


def test_binary_sed_model_with_modern_specmodel_and_scaled_yerr(sed_modules):
    _, _, bin_mod = sed_modules
    model = _make_wide_specmodel()

    bsed = bin_mod.BinarySEDModel(
        teff1=5500.0,
        feh1=0.0,
        logg1=4.0,
        R1=1.0,
        D=10.0,
        Av=0.0,
        teff2=4500.0,
        feh2=0.0,
        logg2=4.5,
        R2=0.8,
        specmodel=model,
    )
    bsed.add_data(
        ["SDSSg", "SDSSr"],
        obs_fluxes=[1e-12, 8e-13],
        obs_fluxerrs=[1e-13, 8e-14],
    )
    w, f_comb = bsed.get_SED()
    assert w.shape == (2,)
    assert np.all(np.isfinite(f_comb))

    fig, ax = plt.subplots()
    try:
        ret_ax = bsed.plot(ax=ax, show=False)
        assert ret_ax is ax
        # Check the last LineCollection (vertical errorbar segments for Observed data)
        # has y-span = 2 * wave_SED * fluxerr_obs (not unscaled 2 * fluxerr_obs)
        obs_err_segs = ax.collections[-1].get_segments()
        assert len(obs_err_segs) == 2
        half_span_0 = 0.5 * abs(obs_err_segs[0][1, 1] - obs_err_segs[0][0, 1])
        expected_half_span_0 = 4700.0 * 1e-13
        assert half_span_0 == pytest.approx(expected_half_span_0, rel=1e-6)
    finally:
        plt.close(fig)
