import h5py
import numpy as np
from stellarSpecModel.SpecGrid import SpecGrid
from stellarSpecModel.specmodel import SpecModel


def test_v2_roundtrip_preserves_grid_parameters(tiny_grid, tmp_path):
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    loaded = SpecGrid.from_hdf5(path, lazy=False)

    assert loaded.shape == tiny_grid.shape
    assert loaded.n_wave == tiny_grid.n_wave
    assert set(loaded.grid_parameters) == {'teff', 'filename'}
    np.testing.assert_allclose(loaded.flux_tensor, tiny_grid.flux_tensor)
    np.testing.assert_allclose(loaded.wave, tiny_grid.wave)


def test_v2_semantic_attributes(tiny_grid, tmp_path):
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    with h5py.File(path, 'r') as handle:
        assert handle.attrs['format_version'] == 2
        assert handle.attrs['flux_scale'] == 'log10'
        assert handle.attrs['flux_units'] == 'erg/s/cm2/AA'
        assert handle.attrs['flux_kind'] == 'surface'
        assert handle.attrs['wave_medium'] == 'vacuum'
        assert 'axis_names' in handle.attrs
        assert 'flux_tensor' in handle
        assert handle['flux_tensor'].compression == 'gzip'


def test_metadata_json_roundtrip(tiny_grid, tmp_path):
    tiny_grid.metadata['citations'] = ['Paper A', 'Paper B']
    tiny_grid.metadata['selection'] = {'ranges': {'teff': [3000, 5000]}}
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    loaded = SpecGrid.from_hdf5(path, lazy=False)
    assert loaded.metadata['citations'] == ['Paper A', 'Paper B']
    assert loaded.metadata['selection']['ranges']['teff'] == [3000, 5000]


def test_lazy_load_keeps_handle_open(tiny_grid, tmp_path):
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    loaded = SpecGrid.from_hdf5(path, lazy=True)
    assert isinstance(loaded.flux_tensor, h5py.Dataset)
    loaded.close()
    assert loaded._h5_file is None


def test_v1_reader_can_read_v2_file(tiny_grid, tmp_path):
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    # Simulate a v1 reader: only the keys that existed before v1.1.
    with h5py.File(path, 'r') as handle:
        wave = handle['wave'][:]
        axis_names = tuple(handle.attrs['axis_names'])
        flux = handle['flux_tensor'][:]
        mask = handle['valid_mask'][:]
    assert wave.size == tiny_grid.n_wave
    assert axis_names == tiny_grid.axis_names
    assert flux.shape == tiny_grid.flux_tensor.shape
    assert mask.shape == tiny_grid.shape


def test_get_flux_is_exact_on_nodes(tiny_grid):
    model = SpecModel(tiny_grid)
    flux = model.get_flux(teff=4000.0, logg=4.0, feh=0.0)
    expected = 10.0 ** tiny_grid.flux_tensor[1, 1, 1]
    np.testing.assert_allclose(flux, expected, rtol=1e-6)


def test_atomic_write_leaves_no_tmp(tiny_grid, tmp_path):
    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)
    assert path.exists()
    assert not (tmp_path / 'grid.h5.tmp').exists()


def test_lazy_grid_can_be_rewritten(tiny_grid, tmp_path):
    first = tmp_path / 'first.h5'
    second = tmp_path / 'second.h5'
    tiny_grid.to_hdf5(first)
    lazy = SpecGrid.from_hdf5(first, lazy=True)
    lazy.to_hdf5(second)
    lazy.close()
    reloaded = SpecGrid.from_hdf5(second, lazy=False)
    np.testing.assert_allclose(reloaded.flux_tensor, tiny_grid.flux_tensor)
    assert set(reloaded.grid_parameters) == {'teff', 'filename'}
