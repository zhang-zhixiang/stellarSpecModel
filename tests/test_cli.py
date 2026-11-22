import json

from stellarSpecModel.cli import main


def test_archives_json(capsys):
    assert main(['archives', '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    names = {item['name'] for item in payload}
    assert {'bosz2024', 'phoenix', 'btsettl', 'apogee'} <= names


def test_describe_json(capsys):
    assert main(['describe', 'bosz2024', '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['name'] == 'bosz2024'
    assert payload['default_resolution'] == 'R500'
    assert 'alpha' in payload['parameter_space']


def test_describe_text(capsys):
    assert main(['describe', 'bt-settl']) == 0
    out = capsys.readouterr().out
    assert 'BT-Settl' in out
    assert 'Selectable parameter ranges' in out


def test_range_parser():
    from stellarSpecModel.cli import _range
    assert _range('3500:8000') == (3500.0, 8000.0)
    assert _range('-1..0.5') == (-1.0, 0.5)
    assert _range('5700') == (5700.0, 5700.0)


def test_normalize_negative_range_argv():
    from stellarSpecModel.cli import _normalize_argv
    assert _normalize_argv(['build', 'bosz2024', '--feh', '-0.5:0.0']) == [
        'build', 'bosz2024', '--feh=-0.5:0.0']
    assert _normalize_argv(['plan', 'x', '--teff', '3500:8000']) == [
        'plan', 'x', '--teff', '3500:8000']
