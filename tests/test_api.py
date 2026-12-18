import pytest

from stellarSpecModel.download import describe_source, download_grid, list_sources
from stellarSpecModel.excepts import SelectionError, UnknownArchiveError


def test_list_and_describe():
    names = [meta.name for meta in list_sources()]
    assert names == ["phoenix", "bosz2024", "bosz2017", "allende2018"]
    meta = describe_source("bosz2024")
    assert meta.default_resolution == 50000
    assert meta.flux_units == "erg/s/cm2/AA"
    assert meta.wave_frame == "mixed"


def test_unknown_source():
    with pytest.raises(UnknownArchiveError):
        download_grid("not-a-source", "/tmp/x", teff=(5000, 6000))


def test_refuses_full_download_without_filters(tmp_path):
    with pytest.raises(SelectionError):
        download_grid("bosz2024", tmp_path)


def test_rejects_both_mh_and_feh(tmp_path):
    with pytest.raises(SelectionError):
        download_grid("phoenix", tmp_path, teff=(5000, 6000), mh=(-1, 0), feh=(-1, 0))
