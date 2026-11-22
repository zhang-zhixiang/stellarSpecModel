import numpy as np
from stellarSpecModel.archive.apogee import ApogeeAdapter, _BASE, _token
from stellarSpecModel.archive.base import Selection

from .conftest import DummyCache, DummyFetcher


def test_token_encoding():
    assert _token(0.0) == 'p00'
    assert _token(0.2) == 'p02'
    assert _token(-0.5) == 'm05'
    assert _token(2.4) == 'p24'


HTML = """<html><body>
<a href="ap00cp00np00vp24.fits">x</a>
<a href="ap00cp00np00vp12.fits">x</a>
<a href="ap02cp00np00vp24.fits">x</a>
</body></html>"""


def test_discover_selects_one_composition_file():
    adapter = ApogeeAdapter()
    cache = DummyCache(texts={f"{_BASE}/solarisotopes/sdF_200921lte/": HTML})
    selection = Selection(ranges={'teff': (5500, 6000), 'logg': (3.0, 4.0), 'feh': (0.0, 0.5)},
                          fixed={'alpha': 0.0, 'carbon': 0.0, 'nitrogen': 0.0, 'vmicro': 2.4},
                          resolution='sdF')
    manifest = adapter.discover(selection, cache, DummyFetcher())
    assert len(manifest.files) == 1
    assert manifest.files[0].key == 'sdF/ap00cp00np00vp24.fits'


def test_read_cube_filters_selection(tmp_path):
    from astropy.io import fits
    adapter = ApogeeAdapter()
    wave = 15100.0 + np.arange(5) * 0.05
    # (n_M, n_logg, n_Teff, n_wave)
    data = np.arange(2 * 2 * 2 * 5, dtype=np.float64).reshape(2, 2, 2, 5) + 1.0
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header['CRVAL1'] = 15100.0
    header['CDELT1'] = 0.05
    header['NAXIS1'] = 5
    header['CRVAL2'] = 5500.0
    header['CDELT2'] = 250.0
    header['NAXIS2'] = 2
    header['CRVAL3'] = 3.0
    header['CDELT3'] = 0.5
    header['NAXIS3'] = 2
    header['CRVAL4'] = 0.0
    header['CDELT4'] = 0.5
    header['NAXIS4'] = 2
    path = tmp_path / 'cube.fits'
    hdu.writeto(path)

    from stellarSpecModel.archive.base import RemoteFile
    remote = RemoteFile(key='sdF/cube.fits', url='',
                        params={'alpha': 0.0, 'carbon': 0.0, 'nitrogen': 0.0, 'vmicro': 2.4},
                        resolution='sdF')
    selection = Selection(ranges={'teff': (5500, 5500), 'logg': (3.0, 3.0), 'feh': (0.0, 0.0)},
                          fixed={'alpha': 0.0, 'carbon': 0.0, 'nitrogen': 0.0, 'vmicro': 2.4},
                          resolution='sdF')
    spectra = list(adapter.read(remote, path, selection=selection))
    assert len(spectra) == 1
    assert spectra[0].params['teff'] == 5500.0
    assert spectra[0].params['logg'] == 3.0
    np.testing.assert_allclose(spectra[0].wave, wave)
    np.testing.assert_allclose(spectra[0].flux, data[0, 0, 0])
