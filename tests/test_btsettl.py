from stellarSpecModel.archive.base import Selection
from stellarSpecModel.archive.btsettl import BTSettlAdapter, _SSAP

from .conftest import DummyCache, DummyFetcher, DummyFetcher as Fetcher

VOTABLE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.1" xmlns="http://www.ivoa.net/xml/VOTable/v1.1">
<RESOURCE type="results"><TABLE>
<FIELD name="teff" datatype="float"/>
<FIELD name="logg" datatype="float"/>
<FIELD name="meta" datatype="float"/>
<FIELD name="alpha" datatype="float"/>
<FIELD name="DataID.Title" datatype="char" arraysize="*"/>
<FIELD name="Access.Reference" datatype="char" arraysize="*"/>
<DATA><TABLEDATA>
<TR><TD>1200</TD><TD>2.5</TD><TD>0.0</TD><TD>0.0</TD><TD>BT-Settl model</TD>
<TD>https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=bt-settl-cifist&amp;fid=1</TD></TR>
<TR><TD>3000</TD><TD>5.0</TD><TD>0.0</TD><TD>0.0</TD><TD>BT-Settl model</TD>
<TD>https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=bt-settl-cifist&amp;fid=2</TD></TR>
<TR><TD>3000</TD><TD>5.0</TD><TD>0.5</TD><TD>0.0</TD><TD>BT-Settl model</TD>
<TD>https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=bt-settl-cifist&amp;fid=3</TD></TR>
</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""

LISTING_URL = f"{_SSAP}?REQUEST=gettables&model=bt-settl-cifist"


def test_discover_parses_votable_and_filters():
    adapter = BTSettlAdapter()
    cache = DummyCache(metas={LISTING_URL: VOTABLE.encode()})
    selection = Selection(ranges={'teff': (2900, 3100), 'logg': (4.5, 5.5), 'feh': (0.0, 0.0)},
                          fixed={'alpha': 0.0}, resolution='bt-settl-cifist')
    manifest = adapter.discover(selection, cache, DummyFetcher())
    assert len(manifest.files) == 1
    assert manifest.files[0].key == 'bt-settl-cifist/2'
    assert manifest.files[0].url.endswith('fid=2&format=ascii')


def test_read_strips_padding(tmp_path):
    adapter = BTSettlAdapter()
    path = tmp_path / 'spectrum.ascii'
    path.write_text(
        "# BT-Settl\n# teff = 3000\n"
        "0.000 3.5e-98\n"
        "0.000 3.5e-98\n"
        "5000.0 1.0e6\n"
        "5001.0 2.0e6\n"
        "5002.0 3.0e6\n"
        "10000000.0 0.0\n"
    )
    from stellarSpecModel.archive.base import RemoteFile
    remote = RemoteFile(key='bt-settl-cifist/2', url='',
                        params={'teff': 3000.0, 'logg': 5.0, 'feh': 0.0, 'alpha': 0.0},
                        resolution='bt-settl-cifist')
    spectra = list(adapter.read(remote, path, cache=DummyCache(), fetcher=Fetcher()))
    assert spectra[0].wave.tolist() == [5000.0, 5001.0, 5002.0]
    assert spectra[0].flux.tolist() == [1.0e6, 2.0e6, 3.0e6]
