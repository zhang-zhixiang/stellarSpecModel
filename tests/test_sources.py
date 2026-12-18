import bz2
import gzip
import io
import zipfile

import numpy as np
import pytest
from astropy.io import fits

from stellarSpecModel.download.sources import (
    TaskItem,
    describe_source,
    get_source,
    list_sources,
    select_resolution_tier,
)
from stellarSpecModel.download.sources.allende2018 import Allende2018Source, parse_ferre_header
from stellarSpecModel.download.sources.bosz2017 import BOSZ2017Source
from stellarSpecModel.download.sources.bosz2024 import BOSZ2024Source
from stellarSpecModel.download.sources.phoenix import PhoenixSource, _BASE as PHX_BASE


class _StubFetcher:
    def __init__(self, texts: dict[str, str]):
        self.texts = texts

    def get_text(self, url: str, *, allow_404: bool = False):
        if url in self.texts:
            return self.texts[url]
        if allow_404:
            return None
        raise RuntimeError(f"Unexpected URL: {url}")


def test_registry_and_resolution_selection():
    names = [m.name for m in list_sources()]
    assert names == ["phoenix", "bosz2024", "bosz2017", "allende2018"]
    for name in names:
        meta = describe_source(name)
        assert meta.flux_units == "erg/s/cm2/AA"
        assert meta.wavelength_units == "Angstrom"
        assert meta.wave_frame in ("vacuum", "air", "mixed")

    assert get_source("phoenix-aces").meta.name == "phoenix"
    assert get_source("bosz").meta.name == "bosz2024"
    assert get_source("bosz-2017").meta.name == "bosz2017"
    assert get_source("asset").meta.name == "allende2018"

    phx = PhoenixSource()
    assert phx.select_resolution(None) == "R10000"
    assert phx.select_resolution(5000) == "A1"
    assert phx.select_resolution("A1") == "A1"
    assert phx.select_resolution(10000) == "R10000"
    assert phx.select_resolution(50000) == "HiRes"
    assert phx.select_resolution("HiRes") == "HiRes"

    bosz24 = BOSZ2024Source()
    assert bosz24.select_resolution(None) == "r50000"
    assert bosz24.select_resolution(15000) == "r20000"
    assert bosz24.select_resolution(50000) == "r50000"
    assert bosz24.select_resolution("R10000") == "r10000"

    bosz17 = BOSZ2017Source()
    assert bosz17.select_resolution(None) == "insbroad_050000"
    assert bosz17.select_resolution("b50000") == "insbroad_050000"
    assert bosz17.select_resolution(30000) == "insbroad_050000"

    allende = Allende2018Source()
    assert allende.grid_family == "ns"
    assert allende.select_resolution(None) == "mns"
    assert allende.select_resolution(10000) == "ns"
    assert allende.select_resolution(50000) == "mns"
    assert allende.meta.wave_frame == "mixed"
    assert allende.meta.wave_air_threshold_aa == 2000.0

    allende_nsc = Allende2018Source(grid_family="nsc")
    assert allende_nsc.select_resolution(None) == "hnsc"
    assert allende_nsc.select_resolution(10000) == "nsc"
    assert allende_nsc.select_resolution(100000) == "hnsc"

    assert BOSZ2024Source.meta.wave_frame == "mixed"
    assert BOSZ2024Source.meta.wave_air_threshold_aa == 2000.0
    assert PhoenixSource.meta.wave_frame == "vacuum"
    assert PhoenixSource.meta.wave_air_threshold_aa is None
    assert BOSZ2017Source.meta.wave_frame == "vacuum"
    assert BOSZ2017Source.meta.wave_air_threshold_aa is None


def test_phoenix_list_and_unit_conversion(tmp_path):
    html = """<html><body>
    <a href="lte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
    <a href="nlte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
    <a href="lte09000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>
    </body></html>"""
    src = PhoenixSource()
    fetcher = _StubFetcher({f"{PHX_BASE}/Z-0.0/": html})
    items = src.list_items(
        {"teff": (5000, 7000), "logg": (4.0, 5.0), "mh": (0.0, 0.0)},
        "HiRes",
        fetcher,
        tmp_path / "meta",
    )
    assert len(items) == 1
    assert items[0].url.startswith("https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/")
    assert items[0].params == {"teff": 5800.0, "logg": 4.5, "mh": 0.0, "alpha": 0.0}
    assert items[0].extra["prefix"] == "lte"

    # Verify BUNIT='erg/s/cm^2/cm' -> * 1e-8 -> erg/s/cm^2/AA
    wave = np.linspace(5000.0, 5100.0, 8)
    raw_flux_per_cm = np.full(8, 1.5e15, dtype=np.float32)
    fpath = tmp_path / "spec.fits"
    hdu = fits.PrimaryHDU(raw_flux_per_cm)
    hdu.header["BUNIT"] = "erg/s/cm^2/cm"
    hdu.writeto(fpath)

    spectra = list(src.iter_spectra(fpath, items[0], wave))
    assert len(spectra) == 1
    params, out_wave, out_flux = spectra[0]
    np.testing.assert_allclose(out_wave, wave)
    np.testing.assert_allclose(out_flux, raw_flux_per_cm * 1e-8, rtol=1e-6)
    assert src.meta.wave_frame == "vacuum"


def test_phoenix_signed_metallicity_and_alpha_parsing(tmp_path):
    """Negative/positive [Fe/H] signs, URL-encoded %2B, and .Alpha= suffixes must parse accurately."""
    from stellarSpecModel.download.sources.phoenix import _BASE

    src = PhoenixSource()

    # 1. All 9 metallicities inside MedRes .zip (including -4.0..-0.0, +0.5, +1.0, and .Alpha=+0.20)
    expected_mhs = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    zip_path = tmp_path / "all_z.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for mh in expected_mhs:
            sign_tok = "-0.0" if mh == 0.0 else f"{mh:+.1f}"
            zf.writestr(
                f"lte05500-4.50{sign_tok}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits",
                b"placeholder",
            )
        zf.writestr(
            "lte05500-4.50-1.0.Alpha=+0.20.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits",
            b"placeholder",
        )

    item = TaskItem(
        task_id="R10000/all_z.zip",
        url="",
        filename="R10000/all_z.zip",
        params={},
        resolution="R10000",
        extra={"alpha": "0.0"},
    )
    params_list, _ = src.inspect_file(
        zip_path,
        item,
        None,
        filters={"mh": (-4.0, 1.0), "alpha": (0.0, 0.0)},
        need_wave=False,
    )
    assert sorted(p["mh"] for p in params_list) == expected_mhs
    assert all(p["alpha"] == 0.0 for p in params_list)

    # Alpha=+0.20 member must also be parsed and selectable
    alpha_params, _ = src.inspect_file(
        zip_path,
        item,
        None,
        filters={"mh": (-1.0, -1.0), "alpha": (0.2, 0.2)},
        need_wave=False,
    )
    assert alpha_params == [{"teff": 5500.0, "logg": 4.5, "mh": -1.0, "alpha": 0.2}]

    # 2. HiRes HTML directory listing with URL-encoded %2B and Alpha=%2B0.20
    fetcher = _StubFetcher(
        {
            f"{_BASE}/Z-1.0/": '<a href="lte05500-4.50-1.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>',
            f"{_BASE}/Z%2B0.5/": '<a href="lte05500-4.50%2B0.5.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>',
            f"{_BASE}/Z-1.0.Alpha%3D%2B0.20/": (
                '<a href="lte05500-4.50-1.0.Alpha%3D%2B0.20.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits">x</a>'
            ),
        }
    )
    hi_items = src.list_items(
        {"teff": (5000, 6000), "logg": (4.0, 5.0), "mh": (-1.0, 0.5), "alpha": (0.0, 0.2)},
        "HiRes",
        fetcher,
        tmp_path / "meta_hi",
    )
    found = {(it.params["mh"], it.params["alpha"]) for it in hi_items}
    assert found == {(-1.0, 0.0), (0.5, 0.0), (-1.0, 0.2)}
    pos_item = next(it for it in hi_items if it.params["mh"] == 0.5)
    assert "%2B0.5" in pos_item.url
    assert "+0.5" in pos_item.filename


def test_phoenix_medres_r10000_and_a1_zip(tmp_path):
    from stellarSpecModel.download.sources.phoenix import _MEDRES_DIRS

    r10k_html = """<html><body><pre>
<a href="PHOENIX-ACES-AGSS-COND-2011_R10000FITS_Z%2B0.5.zip">x</a> 19-Apr-2013 10:49 591037501
<a href="PHOENIX-ACES-AGSS-COND-2011_R10000FITS_Z-0.0.Alpha%3D%2B0.20.zip">x</a> 19-Apr-2013 10:39 347563897
<a href="PHOENIX-ACES-AGSS-COND-2011_R10000FITS_Z-0.0.zip">x</a> 19-Apr-2013 10:37 588544803
</pre></body></html>"""

    src = PhoenixSource()
    fetcher = _StubFetcher({f"{_MEDRES_DIRS['R10000']}/": r10k_html})
    items = src.list_items(
        {"teff": (5000, 6000), "logg": (4.0, 5.0), "mh": (0.0, 0.5)},
        "R10000",
        fetcher,
        tmp_path / "meta",
    )
    assert len(items) == 2
    assert items[0].expected_size == 591037501
    assert items[1].expected_size == 588544803
    assert items[0].extra["file_format"] == "zip"
    assert src.fetch_shared_wave("R10000", fetcher, tmp_path / "shared") is None

    # Create a synthetic R10000 zip (AWAV-LOG) and verify member filtering + WCS + 1e-8 conversion
    zip_path = tmp_path / "r10000.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for teff, val in ((5500, 1.0e15), (9000, 9.0e15)):
            buf = io.BytesIO()
            hdu = fits.PrimaryHDU(np.full(10, val, dtype=np.float32))
            hdu.header["CRVAL1"] = float(np.log(3000.0))
            hdu.header["CDELT1"] = 1e-5
            hdu.header["CTYPE1"] = "AWAV-LOG"
            hdu.header["BUNIT"] = "erg/s/cm^2/cm"
            hdu.writeto(buf)
            zf.writestr(f"lte0{teff}-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits", buf.getvalue())

    spectra = list(src.iter_spectra(zip_path, items[1], None, filters={"teff": (5000, 6000)}))
    assert len(spectra) == 1
    params, wave, flux = spectra[0]
    assert params == {"teff": 5500.0, "logg": 4.5, "mh": 0.0, "alpha": 0.0}
    assert wave[0] == pytest.approx(3000.0, rel=1e-6)

    # inspect_file(need_wave=False) must only read ZIP central directory (zero member decompression)
    insp_params, insp_wave = src.inspect_file(
        zip_path, items[1], None, filters={"teff": (5000, 6000)}, need_wave=False
    )
    assert insp_params == [params]
    assert insp_wave is None
    insp_params2, insp_wave2 = src.inspect_file(
        zip_path, items[1], None, filters={"teff": (5000, 6000)}, need_wave=True
    )
    assert insp_params2 == [params]
    np.testing.assert_allclose(insp_wave2, wave)
    np.testing.assert_allclose(flux, 1.0e7, rtol=1e-5)

    # Also test A1 linear WCS (CRVAL1=3000, CDELT1=0.1, CTYPE1='AWAV')
    a1_zip = tmp_path / "a1.zip"
    with zipfile.ZipFile(a1_zip, "w") as zf:
        buf = io.BytesIO()
        hdu = fits.PrimaryHDU(np.full(5, 2.0e15, dtype=np.float32))
        hdu.header["CRVAL1"] = 3000.0
        hdu.header["CDELT1"] = 0.1
        hdu.header["CTYPE1"] = "AWAV"
        hdu.header["BUNIT"] = "erg/s/cm^2/cm"
        hdu.writeto(buf)
        zf.writestr("lte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits", buf.getvalue())

    a1_item = TaskItem(
        task_id="A1/z.zip", url="", filename="A1/z.zip",
        params={"mh": 0.0, "alpha": 0.0}, resolution="A1", extra={"alpha": "0.0"},
    )
    a1_specs = list(src.iter_spectra(a1_zip, a1_item, None, filters={"teff": (5000, 6000)}))
    assert len(a1_specs) == 1
    np.testing.assert_allclose(a1_specs[0][1], [3000.0, 3000.1, 3000.2, 3000.3, 3000.4])
    np.testing.assert_allclose(a1_specs[0][2], 2.0e7, rtol=1e-5)


def test_bosz2024_list_and_4pi_flux(tmp_path):
    bulk_url = (
        "https://archive.stsci.edu/hlsps/bosz/bosz2024/download_scripts/"
        "hlsp_bosz_bosz2024_sim_r50000_m+0.00_v1_bulkdl.sh"
    )
    script = "\n".join([
        'curl -f --output "r50000/m+0.00/bosz2024_mp_t5750_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz" '
        '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/bosz2024_mp_t5750_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz"',
        'curl -f --output "r50000/m+0.00/bosz2024_ap_t7500_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz" '
        '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/bosz2024_ap_t7500_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz"',
        'curl -f --output "r50000/m+0.00/bosz2024_mp_t7500_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz" '
        '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/bosz2024_mp_t7500_g+4.5_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz"',
        'curl -f --output "r50000/m+0.00/bosz2024_mp_t5750_g+4.5_m+0.00_a+0.25_c+0.00_v2_r50000_resam.txt.gz" '
        '"https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/bosz2024_mp_t5750_g+4.5_m+0.00_a+0.25_c+0.00_v2_r50000_resam.txt.gz"',
    ])
    src = BOSZ2024Source()
    fetcher = _StubFetcher({bulk_url: script})
    items = src.list_items(
        {"teff": (5000, 8000), "logg": (4.0, 5.0), "mh": (0.0, 0.0)},
        "r50000",
        fetcher,
        tmp_path / "meta",
    )
    # Default alpha=0, cm=0, vmicro=2 + MARCS preferred over ATLAS9 at 7500 K
    assert len(items) == 2
    assert {it.extra["atmosphere"] for it in items} == {"mp"}

    wave = np.linspace(5000.0, 5100.0, 6)
    h_vals = np.linspace(100.0, 200.0, 6)
    gz_path = tmp_path / "spec.txt.gz"
    with gzip.open(gz_path, "wt") as fh:
        for h in h_vals:
            fh.write(f"{h:.6e} {h * 1.1:.6e}\n")
    _, out_w, out_f = next(src.iter_spectra(gz_path, items[0], wave))
    np.testing.assert_allclose(out_w, wave)
    np.testing.assert_allclose(out_f, 4.0 * np.pi * h_vals, rtol=1e-6)


def test_bosz2017_list_and_pi_flux(tmp_path):
    url = (
        "https://archive.stsci.edu/hlsps/bosz/bosz2017/ascii/"
        "insbroad_050000/metal_+0.00/carbon_+0.00/alpha_+0.00/"
    )
    html = """<html><body>
    <a href="amp00cp00op00t5750g45v20modrt0b50000rs.asc.bz2">x</a>
    <a href="amp00cp00op00t9000g45v20modrt0b50000rs.asc.bz2">x</a>
    </body></html>"""
    src = BOSZ2017Source()
    fetcher = _StubFetcher({url: html})
    items = src.list_items(
        {"teff": (5000, 7000), "logg": (4.0, 5.0), "mh": (0.0, 0.0)},
        "insbroad_050000",
        fetcher,
        tmp_path / "meta",
    )
    assert len(items) == 1
    assert items[0].params["teff"] == 5750.0
    assert items[0].params["logg"] == 4.5

    wave = np.linspace(5000.0, 5100.0, 5)
    col1 = np.linspace(50.0, 100.0, 5)
    bz_path = tmp_path / "bosz17.asc.bz2"
    with bz2.open(bz_path, "wt") as fh:
        for w, f in zip(wave, col1):
            fh.write(f"{w:.4f} {f:.6e} {f * 1.05:.6e}\n")
    _, out_w, out_f = next(src.iter_spectra(bz_path, items[0], None))
    np.testing.assert_allclose(out_w, wave)
    np.testing.assert_allclose(out_f, np.pi * col1, rtol=1e-6)
    assert src.meta.wave_frame == "vacuum"


def test_allende2018_block_filter_and_ferre_stream(tmp_path):
    # Default family is fine 5D 'ns'
    src_ns = Allende2018Source()
    assert src_ns.grid_family == "ns"
    items_ns = src_ns.list_items({"teff": (5000, 5500)}, "mns", None, tmp_path / "meta")
    assert len(items_ns) == 1
    assert items_ns[0].filename == "ns/mns/f_mns1.dat.bz2"
    assert items_ns[0].url.endswith("/collection/ns/f_mns1.dat.bz2")

    # Test 5D fine grid header ('O Mg Si S Ca Ti' -> alpha, 'LOG10VDOP' -> 10**x km/s)
    header_5d = [
        "&SYNTH",
        "N_OF_DIM = 5",
        "N_P = 2 2 2 1 1",
        "LABEL(1) = 'METALS'",
        "LABEL(2) = 'O Mg Si S Ca Ti'",
        "LABEL(3) = 'LOG10VDOP'",
        "LABEL(4) = 'TEFF'",
        "LABEL(5) = 'LOGG'",
        "LLIMITS = -0.25 0.0 0.0 5500.0 4.5",
        "STEPS = 0.25 0.25 0.301029995663981 250.0 0.5",
        "NPIX = 4",
        "WAVE = 3.7 0.01",
        "LOGW = 1",
        "/",
    ]
    hdr5 = parse_ferre_header(header_5d)
    assert hdr5["axis_names"] == ["mh", "alpha", "vmicro", "teff", "logg"]
    assert hdr5["axis_values"][2] == [1.0, 2.0]  # 10**0.0 and 10**0.30103

    ferre_5d = tmp_path / "f_mns1.dat.bz2"
    with bz2.open(ferre_5d, "wt") as fh:
        fh.write("\n".join(header_5d) + "\n")
        for idx in range(8):
            vals = " ".join(f"{(idx + 1) * 10.0:.3f}" for _ in range(4))
            fh.write(vals + "\n")

    # Default ns/ filter sets alpha=(0,0) and vmicro=(2,2) -> matches mh=-0.25 and mh=0.0
    specs_5d = list(src_ns.iter_spectra(ferre_5d, items_ns[0], None, filters={"teff": (5500, 5500)}))
    assert len(specs_5d) == 2
    assert specs_5d[0][0] == {"mh": -0.25, "alpha": 0.0, "vmicro": 2.0, "teff": 5500.0, "logg": 4.5}
    assert specs_5d[1][0] == {"mh": 0.0, "alpha": 0.0, "vmicro": 2.0, "teff": 5500.0, "logg": 4.5}

    # Coarse 3D 'nsc' grid
    src_nsc = Allende2018Source(grid_family="nsc")
    items = src_nsc.list_items({"teff": (5000, 5500)}, "hnsc", None, tmp_path / "meta")
    assert len(items) == 1
    assert items[0].filename == "nsc/hnsc/f_hnsc1.dat.bz2"

    header = [
        "&SYNTH",
        "N_OF_DIM = 3",
        "N_P = 2 2 2",
        "LABEL(1) = 'METALS'",
        "LABEL(2) = 'TEFF'",
        "LABEL(3) = 'LOGG'",
        "LLIMITS = -1.0 5000.0 4.0",
        "STEPS = 1.0 500.0 1.0",
        "NPIX = 5",
        "WAVE = 3.7 0.01",
        "LOGW = 1",
        "/",
    ]
    ferre_path = tmp_path / "f_hnsc1.dat.bz2"
    with bz2.open(ferre_path, "wt") as fh:
        fh.write("\n".join(header) + "\n")
        for idx in range(8):
            vals = " ".join(f"{(idx + 1) * 10.0:.3f}" for _ in range(5))
            fh.write(vals + "\n")

    spectra = list(
        src_nsc.iter_spectra(
            ferre_path,
            items[0],
            None,
            filters={"mh": (0.0, 0.0), "teff": (5500.0, 5500.0)},
        )
    )
    assert len(spectra) == 2
    assert spectra[0][0] == {"mh": 0.0, "teff": 5500.0, "logg": 4.0}
    assert spectra[1][0] == {"mh": 0.0, "teff": 5500.0, "logg": 5.0}
    np.testing.assert_allclose(spectra[0][2], 4.0 * np.pi * 70.0)
    np.testing.assert_allclose(spectra[1][2], 4.0 * np.pi * 80.0)

    # inspect_file reads only the header (<1 KB) without parsing flux rows
    insp_params, insp_wave = src_nsc.inspect_file(
        ferre_path,
        items[0],
        None,
        filters={"mh": (0.0, 0.0), "teff": (5500.0, 5500.0)},
        need_wave=True,
    )
    assert insp_params == [spectra[0][0], spectra[1][0]]
    np.testing.assert_allclose(insp_wave, spectra[0][1])
