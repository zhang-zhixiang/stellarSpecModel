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


def test_lazy_specgrid_gc_finalizer_and_specmodel_context_manager(tiny_grid, tmp_path):
    import gc

    path = tmp_path / 'grid.h5'
    tiny_grid.to_hdf5(path)

    # 1. SpecModel context manager closes handle cleanly and close() is idempotent
    with SpecModel.load(path, lazy=True) as model:
        h5_handle = model.grid._h5_file
        assert h5_handle is not None and h5_handle.id.valid
    assert not h5_handle.id.valid
    assert model.grid._h5_file is None
    model.close()  # idempotent

    # 2. Dropping a lazy SpecGrid without calling close() still closes the HDF5 handle via weakref.finalize
    grid = SpecGrid.from_hdf5(path, lazy=True)
    h5_handle2 = grid._h5_file
    assert h5_handle2 is not None and h5_handle2.id.valid
    del grid
    gc.collect()
    assert not h5_handle2.id.valid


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


def test_get_flux_exact_node_and_edge_not_poisoned_by_neighbor_hole(tiny_grid, tmp_path):
    import pytest

    # Poke holes at neighbors of (teff=4000, logg=4.0, feh=0.0):
    # - (teff=5000, logg=4.0, feh=0.0) -> index (2, 1, 1)
    # - (teff=4000, logg=2.0, feh=0.0) -> index (1, 0, 1)
    # - (teff=4000, logg=4.0, feh=-1.0) -> index (1, 1, 0)
    tiny_grid.flux_tensor[2, 1, 1] = np.nan
    tiny_grid.flux_tensor[1, 0, 1] = np.nan
    tiny_grid.flux_tensor[1, 1, 0] = np.nan
    tiny_grid.valid_mask[2, 1, 1] = False
    tiny_grid.valid_mask[1, 0, 1] = False
    tiny_grid.valid_mask[1, 1, 0] = False

    h5_path = tmp_path / "with_holes.h5"
    tiny_grid.to_hdf5(h5_path)

    for lazy in (False, True):
        model = SpecModel.load(h5_path, lazy=lazy)
        try:
            # 1. Exact valid node (all neighbor corners are NaN) MUST succeed
            flux_node = model.get_flux(teff=4000.0, logg=4.0, feh=0.0)
            np.testing.assert_allclose(flux_node, 10.0 ** tiny_grid.flux_tensor[1, 1, 1], rtol=1e-6)

            # 2. Edge interpolation between two valid nodes (teff=3000 & 4000 at exact logg=4.0, feh=0.0)
            # must NOT be poisoned by holes at logg=2.0 or feh=-1.0
            flux_edge = model.get_flux(teff=3500.0, logg=4.0, feh=0.0)
            expected_edge = 10.0 ** (0.5 * (tiny_grid.flux_tensor[0, 1, 1] + tiny_grid.flux_tensor[1, 1, 1]))
            np.testing.assert_allclose(flux_edge, expected_edge, rtol=1e-6)

            # 3. Querying an actual hole or interpolating into a hole MUST still raise ValueError
            with pytest.raises(ValueError, match="physical hole"):
                model.get_flux(teff=5000.0, logg=4.0, feh=0.0)
            with pytest.raises(ValueError, match="physical hole"):
                model.get_flux(teff=4500.0, logg=4.0, feh=0.0)
        finally:
            model.grid.close()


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
