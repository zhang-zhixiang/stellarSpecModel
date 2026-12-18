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
