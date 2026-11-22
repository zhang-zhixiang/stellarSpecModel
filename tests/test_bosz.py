import gzip

import numpy as np
import pytest

from stellarSpecModel.archive.base import Selection
from stellarSpecModel.archive.bosz import BOSZ2024Adapter, _metal_dirs

from .conftest import DummyCache, DummyFetcher

BULK_URL = ('https://archive.stsci.edu/hlsps/bosz/bosz2024/download_scripts/'
            'hlsp_bosz_bosz2024_sim_r500_m+0.00_v1_bulkdl.sh')

SCRIPT = '\n'.join([
    '#!/bin/sh',
    'curl -f --create-dirs --output "r500/m+0.00/bosz2024_mp_t3900_g+4.0_m+0.00_a+0.00_c+0.00_v2_r500_resam.txt.gz" '
    '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t3900_g+4.0_m+0.00_a+0.00_c+0.00_v2_r500_resam.txt.gz"',
    'curl -f --create-dirs --output "r500/m+0.00/bosz2024_mp_t4000_g+4.5_m+0.00_a+0.00_c+0.00_v2_r500_resam.txt.gz" '
    '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t4000_g+4.5_m+0.00_a+0.00_c+0.00_v2_r500_resam.txt.gz"',
    'curl -f --create-dirs --output "r500/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.25_c+0.00_v2_r500_resam.txt.gz" '
    '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.25_c+0.00_v2_r500_resam.txt.gz"',
    'curl -f --create-dirs --output "r500/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz" '
    '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz"',
    'curl -f --create-dirs --output "r500/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.00_c+0.00_v2_rorig_lineid.txt.gz" '
    '"https://archive.stsci.edu/hlsps/bosz/bosz2024/rorig/m+0.00/bosz2024_mp_t4000_g+4.0_m+0.00_a+0.00_c+0.00_v2_rorig_lineid.txt.gz"',
])


def _selection(**kwargs):
    base = dict(ranges={'teff': (3900, 4000), 'logg': (4.0, 4.5), 'feh': (0.0, 0.0)},
                fixed={'alpha': 0.0, 'carbon': 0.0, 'vmicro': 2.0},
                resolution='R500')
    base.update(kwargs)
    return Selection(**base)


def test_metal_dirs():
    assert _metal_dirs(-1.0, 0.5) == ['m-1.00', 'm-0.75', 'm-0.50', 'm-0.25', 'm+0.00',
                                      'm+0.25', 'm+0.50']
    assert _metal_dirs(0.0, 0.0) == ['m+0.00']


def test_discover_uses_bulk_script_and_filters():
    adapter = BOSZ2024Adapter()
    cache = DummyCache(texts={BULK_URL: SCRIPT})
    manifest = adapter.discover(_selection(), cache, DummyFetcher())

    keys = [f.key for f in manifest.files]
    assert len(keys) == 2  # alpha=0, vmicro=2 only, correct teff/logg
    assert all('_a+0.00_' in key for key in keys)
    assert all('_v2_' in key for key in keys)
    assert manifest.files[0].params['teff'] == 3900.0


def test_discover_rejects_unmatched_selection():
    from stellarSpecModel.excepts import DiscoveryError
    adapter = BOSZ2024Adapter()
    cache = DummyCache(texts={BULK_URL: SCRIPT})
    selection = _selection(fixed={'alpha': 0.5, 'carbon': 0.0, 'vmicro': 2.0})
    with pytest.raises(DiscoveryError):
        adapter.discover(selection, cache, DummyFetcher())


def test_read_resam_converts_eddington_to_flux(tmp_path):
    adapter = BOSZ2024Adapter()
    wave = np.linspace(4000, 4100, 8)
    adapter._wave_cache['R500'] = wave
    path = tmp_path / 'sample.txt.gz'
    with gzip.open(path, 'wt') as handle:
        for eddington in np.linspace(10.0, 20.0, 8):
            handle.write(f"{eddington} {eddington * 1.1}\n")

    from stellarSpecModel.archive.base import RemoteFile
    remote = RemoteFile(
        key='r500/m+0.00/sample.txt.gz', url='',
        params={'teff': 4000.0, 'logg': 4.0, 'feh': 0.0,
                'alpha': 0.0, 'carbon': 0.0, 'vmicro': 2.0},
        resolution='R500', attrs={'product': 'resam'},
    )
    spectra = list(adapter.read(remote, path, cache=DummyCache(), fetcher=DummyFetcher()))
    assert len(spectra) == 1
    np.testing.assert_allclose(spectra[0].flux, 4 * np.pi * np.linspace(10.0, 20.0, 8))
    assert spectra[0].flux_kind == 'surface'


def test_rorig_read_uses_wavelength_column(tmp_path):
    adapter = BOSZ2024Adapter()
    path = tmp_path / 'rorig.txt.gz'
    wave = np.linspace(4000, 4100, 5)
    with gzip.open(path, 'wt') as handle:
        for w in wave:
            handle.write(f"{w} 100.0 110.0\n")
    from stellarSpecModel.archive.base import RemoteFile
    remote = RemoteFile(
        key='rorig/x.txt.gz', url='', params={'teff': 4000.0, 'logg': 4.0, 'feh': 0.0,
                                              'alpha': 0.0, 'carbon': 0.0, 'vmicro': 2.0},
        resolution='rorig', attrs={'product': 'noresam'},
    )
    spectra = list(adapter.read(remote, path, cache=DummyCache(), fetcher=DummyFetcher()))
    np.testing.assert_allclose(spectra[0].wave, wave)
    np.testing.assert_allclose(spectra[0].flux, 4 * np.pi * 100.0)
