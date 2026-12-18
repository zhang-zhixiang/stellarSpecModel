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

    # Source name resolves to <config.download_PATH>/<canonical_source>
    assert _resolve_save_dir("bosz") == (tmp_path / "dl" / "bosz2024").resolve()
    assert _resolve_save_dir("phoenix") == (tmp_path / "dl" / "phoenix").resolve()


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
