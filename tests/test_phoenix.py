import numpy as np
import pytest

from stellarSpecModel.archive.base import Selection
from stellarSpecModel.archive.phoenix import PhoenixAdapter, _BASE

from .conftest import DummyCache, DummyFetcher

HTML = """<html><body>
<a href="lte03900-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
<a href="lte04000-5.00-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
<a href="lte06000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
</body></html>"""


def _selection():
    return Selection(ranges={'teff': (3900, 4000), 'logg': (4.5, 5.0), 'feh': (0.0, 0.0)},
                     fixed={'alpha': 0.0}, resolution='HiRes')


def test_discover_parses_listing():
    adapter = PhoenixAdapter()
    cache = DummyCache(texts={f"{_BASE}/Z-0.0/": HTML})
    manifest = adapter.discover(_selection(), cache, DummyFetcher())
    assert len(manifest.files) == 2
    assert manifest.files[0].params == {'teff': 3900.0, 'logg': 4.5, 'feh': 0.0, 'alpha': 0.0}
    assert manifest.files[0].size == 6_287_040


def test_discover_empty_subgrid_is_skipped():
    adapter = PhoenixAdapter()
    cache = DummyCache(texts={f"{_BASE}/Z-0.0/": HTML})
    selection = Selection(ranges={'teff': (6000, 6000), 'logg': (4.5, 4.5), 'feh': (-1.0, -1.0)},
                          fixed={'alpha': 0.0}, resolution='HiRes')
    with pytest.raises(Exception):
        adapter.discover(selection, cache, DummyFetcher())


def test_read_uses_shared_wavelength_grid(tmp_path):
    from astropy.io import fits
    adapter = PhoenixAdapter()
    wave = np.linspace(5000, 5100, 6)
    adapter._wave_cache = wave
    flux = np.linspace(100.0, 200.0, 6).astype(np.float32)
    path = tmp_path / 'model.fits'
    hdu = fits.PrimaryHDU(flux)
    hdu.header['BUNIT'] = 'erg/s/cm^2/cm'
    hdu.writeto(path)

    from stellarSpecModel.archive.base import RemoteFile
    remote = RemoteFile(key='Z-0.0/model.fits', url='',
                        params={'teff': 3900.0, 'logg': 4.5, 'feh': 0.0, 'alpha': 0.0},
                        resolution='HiRes')
    spectra = list(adapter.read(remote, path, cache=DummyCache(), fetcher=DummyFetcher()))
    np.testing.assert_allclose(spectra[0].wave, wave)
    np.testing.assert_allclose(spectra[0].flux, flux, rtol=1e-6)
    assert spectra[0].wave_medium == 'vacuum'
