import json

from stellarSpecModel.cli import main


def test_sources_json(capsys):
    assert main(["sources", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    names = [item["name"] for item in payload]
    assert names == ["phoenix", "bosz2024", "bosz2017", "allende2018"]


def test_archives_alias_still_works(capsys):
    assert main(["archives", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 4


def test_describe_json(capsys):
    assert main(["describe", "bosz2024", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "bosz2024"
    assert payload["default_resolution"] == 50000
    assert payload["flux_units"] == "erg/s/cm2/AA"
    assert payload["wave_frame"] == "mixed"


def test_describe_text(capsys):
    assert main(["describe", "phoenix"]) == 0
    out = capsys.readouterr().out
    assert "PHOENIX-ACES" in out
    assert "vacuum" in out


def test_range_parser():
    from stellarSpecModel.cli import _range

    assert _range("3500:8000") == (3500.0, 8000.0)
    assert _range("-1..0.5") == (-1.0, 0.5)
    assert _range("5700") == (5700.0, 5700.0)


def test_normalize_negative_range_argv():
    from stellarSpecModel.cli import _normalize_argv

    assert _normalize_argv(["download", "bosz2024", "./out", "--mh", "-2.0:0.5"]) == [
        "download", "bosz2024", "./out", "--mh=-2.0:0.5",
    ]
    assert _normalize_argv(["download", "phoenix", "./out", "--teff", "5000:7000"]) == [
        "download", "phoenix", "./out", "--teff", "5000:7000",
    ]


def test_download_save_dir_optional_and_source_name_resolution(tmp_path, monkeypatch):
    from stellarSpecModel import config
    from stellarSpecModel.cli import _normalize_argv, _resolve_save_dir, build_parser

    monkeypatch.setattr(config, "download_PATH", str(tmp_path / "dl"))
    parser = build_parser()

    args_no_dir = parser.parse_args(
        _normalize_argv(["download", "bosz2024", "--teff", "5000:7000", "--mh", "-2.0:0.5", "--dry-run"])
    )
    assert args_no_dir.source == "bosz2024"
    assert args_no_dir.save_dir is None
    assert args_no_dir.mh == (-2.0, 0.5)

    args_with_dir = parser.parse_args(["download", "phoenix", "./custom", "--teff", "5000:6000"])
    assert args_with_dir.save_dir == "./custom"

    # build -o/--output is also optional
    args_build = parser.parse_args(["build", "phoenix", "--register"])
    assert args_build.save_dir == "phoenix"
    assert args_build.output is None
    assert args_build.register is True

    # Source name resolves to <config.download_PATH>/<canonical_source>/<default_resolution>
    assert _resolve_save_dir("bosz") == (tmp_path / "dl" / "bosz2024" / "r50000").resolve()
    assert _resolve_save_dir("phoenix") == (tmp_path / "dl" / "phoenix" / "R10000").resolve()
    assert _resolve_save_dir("phoenix", resolution="A1") == (tmp_path / "dl" / "phoenix" / "A1").resolve()

    # Legacy flat <download_PATH>/<source>/download_state.sqlite3 stays backward-compatible
    legacy_dir = tmp_path / "dl" / "phoenix"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / "download_state.sqlite3").write_bytes(b"")
    assert _resolve_save_dir("phoenix") == legacy_dir.resolve()

    # When multiple resolution subdirs exist (and no default/legacy db), ask for --resolution
    import pytest
    from stellarSpecModel.excepts import SelectionError
    for res in ("r500", "r1000"):
        d = tmp_path / "dl" / "bosz2024" / res
        d.mkdir(parents=True, exist_ok=True)
        (d / "download_state.sqlite3").write_bytes(b"")
    with pytest.raises(SelectionError, match="Multiple downloaded resolutions"):
        _resolve_save_dir("bosz2024")
    assert _resolve_save_dir("bosz2024", resolution=500) == (tmp_path / "dl" / "bosz2024" / "r500").resolve()


def test_completion_bash_and_zsh_valid_syntax(capsys):
    import shutil
    import subprocess

    for shell in ("bash", "zsh"):
        assert main(["completion", shell]) == 0
        script = capsys.readouterr().out
        assert "phoenix" in script
        assert "bosz2024" in script
        assert "--resolution" in script
        assert "--grid-family" in script
        exe = shutil.which(shell)
        if exe:
            res = subprocess.run([exe, "-n"], input=script, text=True, capture_output=True)
            assert res.returncode == 0, f"{shell} -n failed: {res.stderr}"


def test_build_dtype_parser():
    import argparse

    from stellarSpecModel.cli import _dtype, build_parser

    assert _dtype("float32") == "float32"
    assert _dtype("float64") == "float64"
    assert _dtype("f4") == "float32"
    for bad in ("int32", "not_a_dtype"):
        try:
            _dtype(bad)
            raise AssertionError(f"expected {bad!r} to be rejected")
        except argparse.ArgumentTypeError:
            pass

    parser = build_parser()
    args = parser.parse_args(["build", "phoenix", "--dtype", "float64"])
    assert args.dtype == "float64"
    assert parser.parse_args(["build", "phoenix"]).dtype == "float32"


def test_cli_remove_keeps_or_deletes_grid_file(
    tiny_grid, isolated_registry, isolated_paths, tmp_path, capsys
):
    grid_a = tmp_path / "grid_a.h5"
    tiny_grid.metadata["id"] = "grid_a"
    tiny_grid.to_hdf5(grid_a)
    isolated_registry.register_h5(grid_a, model_id="grid_a", copy_to_grid_dir=True)

    assert main(["remove", "grid_a", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "grid_a"
    assert payload["delete_file"] is False
    assert payload["file_deleted"] is False
    assert not isolated_registry.exists("grid_a")
    assert (isolated_paths / "grids" / "grid_a.h5").is_file()

    grid_b = tmp_path / "grid_b.h5"
    tiny_grid.metadata["id"] = "grid_b"
    tiny_grid.to_hdf5(grid_b)
    isolated_registry.register_h5(grid_b, model_id="grid_b", copy_to_grid_dir=True)
    copied_b = isolated_paths / "grids" / "grid_b.h5"
    assert copied_b.is_file()

    assert main(["remove", "grid_b", "--delete-file", "--json"]) == 0
    payload_b = json.loads(capsys.readouterr().out)
    assert payload_b["file_deleted"] is True
    assert not isolated_registry.exists("grid_b")
    assert not copied_b.exists()

    assert main(["remove", "missing_model"]) == 1
    assert "not found" in capsys.readouterr().err


def test_info_shows_axis_names_ranges_and_values(
    tiny_grid, isolated_registry, isolated_paths, capsys
):
    h5_path = isolated_paths / "grids" / "tiny.h5"
    tiny_grid.to_hdf5(h5_path)
    isolated_registry.register_h5(h5_path, model_id="tiny_test")

    assert main(["info", "tiny_test"]) == 0
    out = capsys.readouterr().out
    assert "axis_names" in out
    assert "('teff', 'logg', 'feh')" in out
    assert "wave_range" in out
    assert "Axes:" in out
    assert "teff" in out and "[3000, 4000, 5000]" in out
    assert "logg" in out and "[2, 4]" in out
    assert "feh" in out and "[-1, 0]" in out

    assert main(["info", "tiny_test", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["axis_names"] == ["teff", "logg", "feh"]
    assert payload["shape"] == [3, 2, 2]
    assert payload["axes"]["teff"] == [3000.0, 4000.0, 5000.0]
    assert payload["axes_range"]["feh"] == [-1.0, 0.0]
    assert payload["wave_range"] == [3000.0, 10000.0]
