import json

import h5py
import numpy as np
import pytest

from stellarSpecModel.cli import main
from stellarSpecModel.specmodel import SpecModel


def test_parse_h5_extracts_full_metadata_and_handles_missing_id(tiny_grid, isolated_registry, tmp_path):
    tiny_grid.metadata["wave_air_threshold_aa"] = 2000.0
    tiny_grid.metadata["grid_hash"] = "abc123"
    h5_path = tmp_path / "external_model.h5"
    tiny_grid.to_hdf5(h5_path)

    rec = isolated_registry.parse_h5(h5_path, store_dir=True)
    assert rec["id"] == "tiny"
    assert rec["path"] == str(tmp_path.resolve())
    assert rec["grid_hash"] == "abc123"
    meta = rec["metadata"]
    assert meta["flux_units"] == "erg/s/cm2/AA"
    assert meta["wave_frame"] == "vacuum"
    assert meta["wave_air_threshold_aa"] == 2000.0
    assert meta["shape"] == [3, 2, 2]
    assert meta["n_wave"] == 64
    assert meta["wave_range"][0] == pytest.approx(3000.0)
    assert meta["axes_range"]["teff"] == [3000.0, 5000.0]

    # HDF5 without 'id' attribute falls back cleanly to filename stem
    no_id = tmp_path / "copied_phoenix.h5"
    tiny_grid.to_hdf5(no_id)
    with h5py.File(no_id, "r+") as f:
        del f.attrs["id"]
    rec2 = isolated_registry.parse_h5(no_id, store_dir=True)
    assert rec2["id"] == "copied_phoenix"


def test_register_h5_inplace_and_copy_and_load(tiny_grid, isolated_registry, isolated_paths, tmp_path):
    h5_path = tmp_path / "incoming" / "phoenix_R10000.h5"
    tiny_grid.metadata["id"] = "phoenix_R10000"
    tiny_grid.to_hdf5(h5_path)

    # 1. In-place registration
    rec = isolated_registry.register_h5(h5_path)
    assert rec["id"] == "phoenix_R10000"
    assert rec["path"] == str(h5_path.parent.resolve())

    model = SpecModel.get("phoenix_R10000", lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wave_frame == "vacuum"

    # Duplicate ID rejected unless overwrite=True
    with pytest.raises(ValueError):
        isolated_registry.register_h5(h5_path)

    # 2. Copy into default grid_PATH with custom model_id
    rec2 = isolated_registry.register_h5(
        h5_path, model_id="phx_copy", copy_to_grid_dir=True
    )
    assert rec2["id"] == "phx_copy"
    assert "path" not in rec2  # portable default grid_PATH record
    copied_file = isolated_paths / "grids" / "phx_copy.h5"
    assert copied_file.is_file()

    model2 = SpecModel.get("phx_copy", lazy=False)
    np.testing.assert_allclose(
        model2.get_flux(teff=4000.0, logg=4.0, feh=0.0),
        model.get_flux(teff=4000.0, logg=4.0, feh=0.0),
    )


def test_scan_skips_non_specgrid_h5(tiny_grid, isolated_registry, tmp_path):
    scan_dir = tmp_path / "mixed"
    scan_dir.mkdir()
    tiny_grid.metadata["id"] = "good_grid"
    tiny_grid.to_hdf5(scan_dir / "good.h5")

    # Unrelated HDF5 file should be skipped gracefully
    with h5py.File(scan_dir / "unrelated.h5", "w") as f:
        f.create_dataset("foo", data=np.arange(5))

    ids = isolated_registry.scan(scan_dir, store_dir=True)
    assert ids == ["good_grid"]
    assert isolated_registry.exists("good_grid")


def test_cli_register_file_and_scan(tiny_grid, isolated_registry, isolated_paths, tmp_path, capsys):
    src = tmp_path / "from_server_a.h5"
    tiny_grid.metadata["id"] = "srv_grid"
    tiny_grid.to_hdf5(src)

    assert main(["register", str(src), "--copy", "--model-id", "phx_srv", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "phx_srv"
    assert payload["metadata"]["flux_units"] == "erg/s/cm2/AA"
    assert (isolated_paths / "grids" / "phx_srv.h5").is_file()

    # Now drop another grid directly into default grid_PATH and run `ssm register --scan`
    tiny_grid.metadata["id"] = "dropped_grid"
    tiny_grid.to_hdf5(isolated_paths / "grids" / "dropped_grid.h5")
    assert main(["register", "--scan", "--json"]) == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert "dropped_grid" in scan_out["registered"]
    assert isolated_registry.exists("dropped_grid")


def test_list_models_and_refresh_status_safe_on_readonly_home(
    isolated_registry, monkeypatch
):
    from stellarSpecModel.specmodel import SpecModel

    # Ensure user_registry.json does not exist yet
    reg_file = isolated_registry.user_registry_file
    assert not reg_file.exists()

    # list_models() is strictly read-only and must not create user_registry.json
    models = SpecModel.list_models()
    assert isinstance(models, list)
    assert not reg_file.exists()

    # Add a fake local model whose file doesn't exist, then simulate read-only filesystem on save()
    isolated_registry.add(
        {"id": "ghost_model", "kind": "local", "status": "available", "filename": "missing.h5"},
        autosave=False,
    )

    def _deny_write():
        raise PermissionError("Read-only filesystem")

    monkeypatch.setattr(isolated_registry, "save", _deny_write)

    # list_models() succeeds and updates in-memory status to missing without touching disk
    listed = SpecModel.list_models()
    ghost = next(m for m in listed if m["id"] == "ghost_model")
    assert ghost["status"] == "missing"

    # Explicit refresh_status(save=True) also degrades gracefully on PermissionError
    isolated_registry.data["ghost_model"]["status"] = "available"
    isolated_registry.refresh_status(save=True)
    assert isolated_registry.data["ghost_model"]["status"] == "missing"
