import sys

import numpy as np
import pytest

from stellarSpecModel.excepts import WavelengthOutOfBoundsError
from stellarSpecModel.grid import SpecGrid
from stellarSpecModel.specmodel import SpecModel


def test_derive_custom_grid_ndarray_and_no_spectool(
    tiny_grid, isolated_registry, isolated_paths, monkeypatch
):
    """Custom ndarray wavelength grid must hash cleanly and resample without spectool."""
    monkeypatch.setitem(sys.modules, "spectool", None)

    model = SpecModel(tiny_grid)
    custom_wave = np.linspace(4000.0, 8000.0, 41)

    d1 = model.derive(wavelength={"grid": custom_wave})
    d2 = model.derive(wavelength={"resample": custom_wave})

    assert d1.metadata["id"] == d2.metadata["id"]
    assert d1.metadata["wave_sampling"] == "linear"
    assert d1.metadata["wave_range"] == pytest.approx([4000.0, 8000.0])
    np.testing.assert_allclose(d1.wave, custom_wave)
    np.testing.assert_allclose(d2.wave, custom_wave)
    assert np.all(np.isfinite(d1.grid.flux_tensor))
    assert d1.grid.flux_tensor.shape == (3, 2, 2, 41)


def test_derive_flat_and_nested_resample_share_cache_and_conserve_flux(
    isolated_registry, isolated_paths, monkeypatch
):
    """Flat and documented nested 'resample' dicts must match and conserve flux."""
    monkeypatch.setitem(sys.modules, "spectool", None)

    wave = np.geomspace(3000.0, 10000.0, 500)
    axes = {
        "teff": np.array([4000.0, 5000.0]),
        "logg": np.array([3.0, 4.0]),
    }
    # Constant flux F_lambda = 100.0 -> flux-conserving rebinning must preserve 100.0 exactly
    flux = np.full((2, 2, wave.size), 2.0, dtype=np.float32)
    grid = SpecGrid(wave, axes, ("teff", "logg"), flux, metadata={"id": "const_grid"})
    model = SpecModel(grid)

    d_nested = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resample": {"method": "log", "step": 1e-2}}
    )
    d_flat = model.derive(
        wavelength={"range": (4000.0, 8000.0), "method": "log", "step": 1e-2}
    )

    assert d_nested.metadata["id"] == d_flat.metadata["id"]
    assert d_nested.metadata["wave_sampling"] == "log"
    np.testing.assert_allclose(d_nested.wave, d_flat.wave)
    np.testing.assert_allclose(
        d_nested.get_flux(teff=4500.0, logg=3.5), 100.0, rtol=1e-5
    )

    # Also verify linear resampling
    d_lin = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resample": {"method": "linear", "step": 50.0}}
    )
    assert d_lin.metadata["wave_sampling"] == "linear"
    np.testing.assert_allclose(d_lin.get_flux(teff=4000.0, logg=3.0), 100.0, rtol=1e-5)


def test_derive_resample_by_resolution_matches_step_and_validates(
    tiny_grid, isolated_registry, isolated_paths
):
    """resolution=R is equivalent to method='log', step=1/R and shares the same cache key."""
    model = SpecModel(tiny_grid)

    d_res = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resample": {"method": "log", "resolution": 200}}
    )
    d_short = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resample": {"resolution": 200}}
    )
    d_flat = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resolution": 200}
    )
    d_step = model.derive(
        wavelength={"range": (4000.0, 8000.0), "resample": {"method": "log", "step": 1.0 / 200}}
    )

    assert d_res.metadata["id"] == d_short.metadata["id"] == d_flat.metadata["id"] == d_step.metadata["id"]
    assert d_res.metadata["wave_sampling"] == "log"
    dln = np.diff(np.log(d_res.wave))
    np.testing.assert_allclose(dln, dln[0], rtol=1e-6)
    assert (1.0 / dln[0]) == pytest.approx(200.0, rel=1e-2)

    # Validation errors: step + resolution together, linear + resolution, non-positive resolution
    with pytest.raises(ValueError, match="Cannot specify both 'step' and 'resolution'"):
        model.derive(
            wavelength={"range": (4000.0, 8000.0), "resample": {"method": "log", "step": 1e-3, "resolution": 1000}}
        )
    with pytest.raises(ValueError, match="only supported with logarithmic"):
        model.derive(
            wavelength={"range": (4000.0, 8000.0), "resample": {"method": "linear", "resolution": 1000}}
        )
    with pytest.raises(ValueError, match="positive finite number"):
        model.derive(
            wavelength={"range": (4000.0, 8000.0), "resample": {"method": "log", "resolution": 0}}
        )


def test_derive_rejects_unknown_and_out_of_bounds_wavelength(
    tiny_grid, isolated_registry, isolated_paths
):
    model = SpecModel(tiny_grid)

    # Unknown top-level key
    with pytest.raises(ValueError, match="Unknown wavelength option"):
        model.derive(wavelength={"resampel": {"method": "log", "step": 1e-3}})

    # Unknown nested key
    with pytest.raises(ValueError, match="Unknown 'resample' option"):
        model.derive(wavelength={"resample": {"method": "log", "steps": 1e-3}})

    # Mixing nested resample with flat keys
    with pytest.raises(ValueError, match="Cannot mix"):
        model.derive(wavelength={"resample": {"method": "log", "step": 1e-3}, "step": 1e-3})

    # Non-overlapping range (crop-only)
    with pytest.raises(WavelengthOutOfBoundsError):
        model.derive(wavelength={"range": (1000.0, 2000.0)})

    # Resample range extending outside parent coverage
    with pytest.raises(WavelengthOutOfBoundsError):
        model.derive(
            wavelength={"range": (2000.0, 8000.0), "resample": {"method": "linear", "step": 10.0}}
        )

    # Custom grid extending outside parent coverage
    with pytest.raises(WavelengthOutOfBoundsError):
        model.derive(wavelength={"grid": np.linspace(3000.0, 12000.0, 20)})


def test_derive_squeezes_single_point_axis_into_fixed_parameters(
    tiny_grid, isolated_registry, isolated_paths
):
    """Option A: singleton selected axis is squeezed and stored in fixed_parameters."""
    model = SpecModel(tiny_grid)
    parent_fixed_before = dict(model.metadata["fixed_parameters"])

    d_tuple = model.derive(select={"feh": (0.0, 0.0)})
    d_list = model.derive(select={"feh": [0.0]})

    assert d_tuple.metadata["id"] == d_list.metadata["id"]
    assert d_tuple.grid.axis_names == ("teff", "logg")
    assert "feh" not in d_tuple.grid.axes
    assert d_tuple.grid.flux_tensor.shape == (3, 2, tiny_grid.n_wave)
    assert d_tuple.grid.valid_mask.shape == (3, 2)
    assert d_tuple.grid.grid_parameters["teff"].shape == (3, 2)
    assert d_tuple.grid.grid_parameters["filename"].shape == (3, 2)

    # Fixed parameters merged without mutating parent metadata
    assert d_tuple.metadata["fixed_parameters"] == {"alpha": 0.0, "feh": 0.0}
    assert model.metadata["fixed_parameters"] == parent_fixed_before

    # Interpolation on reduced grid matches parent slice at feh=0.0
    np.testing.assert_allclose(
        d_tuple.get_flux(teff=3500.0, logg=3.0),
        model.get_flux(teff=3500.0, logg=3.0, feh=0.0),
        rtol=1e-6,
    )

    # Cached HDF5 reload preserves squeezed axes and fixed_parameters
    reloaded = SpecModel.load(
        isolated_paths / "cache" / f"{d_tuple.metadata['id']}.h5", lazy=False
    )
    assert reloaded.grid.axis_names == ("teff", "logg")
    assert reloaded.metadata["fixed_parameters"] == {"alpha": 0.0, "feh": 0.0}
    assert reloaded.metadata["axes_range"] == {"teff": [3000.0, 5000.0], "logg": [2.0, 4.0]}

    # Collapsing ALL axes to single points must fail clearly
    with pytest.raises(ValueError, match="at least one axis with >= 2"):
        model.derive(select={"teff": [4000.0], "logg": [4.0], "feh": [0.0]})


def test_derive_range_vs_explicit_list_do_not_collide_in_cache(
    tiny_grid, isolated_registry, isolated_paths
):
    """select={'teff': (3000, 5000)} (3 pts) must not collide with [3000, 5000] (2 pts)."""
    model = SpecModel(tiny_grid)

    d_range = model.derive(select={"teff": (3000.0, 5000.0)})
    d_list = model.derive(select={"teff": [3000.0, 5000.0]})

    assert d_range.metadata["id"] != d_list.metadata["id"]
    assert len(d_range.grid.axes["teff"]) == 3
    assert len(d_list.grid.axes["teff"]) == 2

    # Second-level derivation from a derived model gets a distinct parent fingerprint
    d_child = d_range.derive(select={"feh": [0.0]})
    assert d_child.metadata["parent"] == d_range.metadata["id"]
    assert d_child.metadata["grid_hash"] != d_range.metadata["grid_hash"]


def test_derive_lazy_parent_with_hole_and_resample(
    tiny_grid, tmp_path, isolated_registry, isolated_paths
):
    """Deriving from a lazy HDF5 grid preserves NaN holes while resampling valid nodes."""
    tiny_grid.flux_tensor[0, 0, 0] = np.nan
    tiny_grid.valid_mask[0, 0, 0] = False
    h5_path = tmp_path / "parent.h5"
    tiny_grid.to_hdf5(h5_path)

    parent = SpecModel.load(h5_path, lazy=True)
    try:
        derived = parent.derive(
            select={"feh": [-1.0]},
            wavelength={"range": (4000.0, 8000.0), "resample": {"method": "linear", "step": 200.0}},
        )
        assert derived.grid.axis_names == ("teff", "logg")
        assert derived.grid.valid_mask[0, 0] == False  # noqa: E712
        assert np.all(np.isnan(derived.grid.flux_tensor[0, 0]))
        assert derived.grid.valid_mask[1, 1] == True  # noqa: E712
        assert np.all(np.isfinite(derived.grid.flux_tensor[1, 1]))
        assert derived.metadata["n_nodes"] == 6
        assert derived.metadata["n_valid"] == 5
    finally:
        parent.grid.close()


def test_derive_cache_hit_defaults_to_in_memory_and_picklable(
    tiny_grid, isolated_registry, isolated_paths
):
    """Both cache miss and cache hit of derive() must default to lazy=False (picklable, no handle)."""
    import pickle

    model = SpecModel(tiny_grid)
    d_miss = model.derive(select={"feh": [0.0]})
    d_hit = model.derive(select={"feh": [0.0]})

    assert not d_miss.is_lazy
    assert not d_hit.is_lazy
    assert d_hit.grid._h5_file is None

    # Cache-hit derived model must pickle cleanly for multiprocessing
    restored = pickle.loads(pickle.dumps(d_hit))
    np.testing.assert_allclose(
        restored.get_flux(teff=3500.0, logg=3.0),
        d_miss.get_flux(teff=3500.0, logg=3.0),
        rtol=1e-6,
    )

    # Explicit lazy=True on cache hit is still honored
    with model.derive(select={"feh": [0.0]}, lazy=True) as d_lazy:
        assert d_lazy.is_lazy
        assert d_lazy.grid._h5_file is not None


def test_load_into_memory_and_fork_safety_guard(tiny_grid, tmp_path, monkeypatch):
    """load_into_memory closes HDF5 & enables pickling; lazy cross-fork reads fail fast."""
    import os
    import pickle

    h5_path = tmp_path / "mcmc_grid.h5"
    tiny_grid.to_hdf5(h5_path)

    lazy_model = SpecModel.load(h5_path, lazy=True)
    try:
        assert lazy_model.is_lazy
        h5_handle = lazy_model.grid._h5_file
        assert h5_handle is not None and h5_handle.id.valid
        expected = lazy_model.get_flux(teff=4000.0, logg=4.0, feh=0.0)

        # Simulate forked child PID: lazy reads & lazy materialization must fail fast
        fake_child_pid = os.getpid() + 99999
        monkeypatch.setattr(os, "getpid", lambda: fake_child_pid)
        with pytest.raises(RuntimeError, match="not fork-safe"):
            lazy_model.get_flux(teff=4000.0, logg=4.0, feh=0.0)
        with pytest.raises(RuntimeError, match="not fork-safe"):
            lazy_model.load_into_memory()
        monkeypatch.undo()

        # In parent PID, load_into_memory() materializes tensor, closes HDF5, and enables pickle & fork
        lazy_model.load_into_memory()
        assert not lazy_model.is_lazy
        assert not h5_handle.id.valid
        assert lazy_model.grid._h5_file is None

        # Even under a simulated forked child PID, in-memory model reads cleanly
        monkeypatch.setattr(os, "getpid", lambda: fake_child_pid)
        np.testing.assert_allclose(
            lazy_model.get_flux(teff=4000.0, logg=4.0, feh=0.0), expected, rtol=1e-6
        )
        restored = pickle.loads(pickle.dumps(lazy_model))
        np.testing.assert_allclose(
            restored.get_flux(teff=4000.0, logg=4.0, feh=0.0), expected, rtol=1e-6
        )
    finally:
        lazy_model.close()

