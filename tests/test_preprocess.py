import numpy as np
import pytest

from stellarSpecModel.archive.base import ArchiveSpec, AxisSpec, Selection
from stellarSpecModel.excepts import GridBuildError
from stellarSpecModel.preprocess.builder import GridBuilder
from stellarSpecModel.preprocess.resample import rebin_conserving, resample_spectrum
from stellarSpecModel.preprocess.wave import WaveSpec, wave_spec_from_user


def _spec():
    spec = ArchiveSpec(
        name='test', display_name='test', homepage='', release='1',
        doi=None, license='', citations=('paper',),
        axes={'teff': AxisSpec('teff', 'K', 'TEFF'),
              'logg': AxisSpec('logg', 'dex', 'LOGG'),
              'feh': AxisSpec('feh', 'dex', 'M_H')},
        fixed_axes={'alpha': 0.0},
        resolutions={'R': 'R'}, default_resolution='R',
        coverage=(3000.0, 10000.0),
    )
    return spec


def test_rebin_conserves_integral():
    rng = np.random.default_rng(0)
    wave = np.linspace(3000, 8000, 2000)
    flux = 1000 + 500 * np.sin(wave / 300) + rng.normal(0, 1, wave.size)
    new_wave = np.geomspace(3000, 8000, 500)
    out = rebin_conserving(wave, flux, new_wave)
    integral_old = np.trapz(flux, wave)
    integral_new = np.trapz(out, new_wave)
    assert abs(integral_new / integral_old - 1) < 5e-3


def test_resample_identity():
    wave = np.geomspace(3000, 8000, 100)
    flux = np.linspace(1.0, 2.0, 100)
    np.testing.assert_allclose(resample_spectrum(wave, flux, wave), flux)


def test_wave_spec_log():
    spec = WaveSpec(kind='dln', value=1e-4, range=(3000, 10000))
    wave = spec.build()
    dlog = np.diff(np.log(wave))
    assert np.allclose(dlog, 1e-4, rtol=1e-6)
    assert wave[0] == pytest.approx(3000)
    assert wave[-1] <= 10000


def test_wave_spec_from_user_forms():
    assert wave_spec_from_user(None) is None
    assert wave_spec_from_user({'method': 'log', 'step': 1e-4}).kind == 'dln'
    assert wave_spec_from_user({'method': 'linear', 'step': 1.0}).kind == 'linear'
    grid = np.linspace(4000, 5000, 10)
    assert wave_spec_from_user({'grid': grid}).kind == 'array'


def test_builder_missing_combination_becomes_nan():
    spec = _spec()
    selection = Selection(ranges={'teff': (3000, 4000), 'logg': (2.0, 4.0)},
                          fixed={'alpha': 0.0}, resolution='R')
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder(spec, selection)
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
    spec = _spec()
    selection = Selection(ranges={'teff': (3000, 4000), 'logg': (2.0, 4.0), 'feh': (0.0, 0.0)},
                          fixed={'alpha': 0.0}, resolution='R')
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder(spec, selection)
    for teff in (3000.0, 4000.0):
        for logg in (2.0, 4.0):
            builder.add(_raw(wave, teff, logg, 0.0))
    grid = builder.build()
    assert grid.axis_names == ('teff', 'logg')
    assert grid.metadata['fixed_parameters']['feh'] == 0.0


def test_builder_duplicate_raises():
    spec = _spec()
    selection = Selection(ranges={'teff': (3000, 4000), 'logg': (2.0, 4.0)},
                          fixed={'alpha': 0.0}, resolution='R')
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder(spec, selection)
    builder.add(_raw(wave, 3000.0, 2.0, 0.0))
    builder.add(_raw(wave, 3000.0, 2.0, 0.0))
    builder.add(_raw(wave, 4000.0, 4.0, 0.0))
    with pytest.raises(GridBuildError):
        builder.build()


def test_zero_policy_floor_keeps_finite_values():
    spec = _spec()
    selection = Selection(ranges={'teff': (3000, 4000), 'logg': (2.0, 4.0)},
                          fixed={'alpha': 0.0}, resolution='R')
    wave = np.linspace(4000, 5000, 10)
    builder = GridBuilder(spec, selection, zero_policy='floor')
    for teff in (3000.0, 4000.0):
        for logg in (2.0, 4.0):
            spectrum = _raw(wave, teff, logg, 0.0)
            spectrum.flux[0:2] = 0.0
            builder.add(spectrum)
    grid = builder.build()
    assert np.all(np.isfinite(grid.flux_tensor))
    assert grid.valid_mask.all()


def _raw(wave, teff, logg, feh):
    from stellarSpecModel.archive.base import RawSpectrum
    flux = 1e5 + 1e4 * np.sin(wave / 200.0 + teff / 1000.0)
    return RawSpectrum(wave=np.array(wave, dtype=float), flux=flux,
                       params={'teff': teff, 'logg': logg, 'feh': feh, 'alpha': 0.0})
