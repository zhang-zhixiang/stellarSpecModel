import pytest

from stellarSpecModel.archive.api import describe_archive, from_archive, list_archives
from stellarSpecModel.excepts import SelectionError, UnknownArchiveError


def test_list_and_describe():
    names = [spec.name for spec in list_archives()]
    assert names == ['bosz2024', 'phoenix', 'btsettl', 'apogee']
    info = describe_archive('bosz2024')
    assert info['spec'].default_resolution == 'R500'
    assert info['parameter_space']['vmicro']['values'] == [0.0, 1.0, 2.0, 4.0]


def test_unknown_archive():
    with pytest.raises(UnknownArchiveError):
        from_archive('not-an-archive', teff=(3000, 4000))


def test_refuses_full_archive_without_selection():
    with pytest.raises(SelectionError):
        from_archive('bosz2024')


def test_unknown_keyword_is_rejected():
    with pytest.raises(TypeError):
        from_archive('bosz2024', teff=(3000, 4000), wavelength=(3000, 4000))
