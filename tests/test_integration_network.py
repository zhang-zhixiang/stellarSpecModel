"""Live network integration tests (skipped by default; run with ``pytest -m network``)."""

import numpy as np
import pytest

from stellarSpecModel import SpecModel
from stellarSpecModel.download import download_grid

SIGMA_SB = 5.670374419e-5  # erg cm^-2 s^-1 K^-4


@pytest.mark.network
def test_live_bosz2024_r500_end_to_end(tmp_path):
    """Download 4 tiny R=500 BOSZ 2024 spectra (~176 KB total), crop/resample, build HDF5."""
    summary = download_grid(
        "bosz2024",
        tmp_path / "bosz2024",
        teff=(5750, 6000),
        logg=(4.0, 4.5),
        mh=(0.0, 0.0),
        alpha=(0.0, 0.0),
        cm=(0.0, 0.0),
        vmicro=(2.0, 2.0),
        resolution=500,
        wave_range=(3800, 9000),
        resample={"method": "log", "step": 1e-3},
        keep_raw=False,
        build_hdf5=True,
        workers=4,
        progress=False,
    )
    assert summary.total == 4
    assert summary.done == 4
    assert summary.failed == 0
    assert list((tmp_path / "bosz2024" / "raw").rglob("*.gz")) == []

    model = SpecModel.load(summary.hdf5_path, lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wavelength_units == "Angstrom"
    assert model.wave_frame == "mixed"
    assert model.wave_air_threshold_aa == 2000.0
    flux = model.get_flux(teff=5850.0, logg=4.25)
    assert np.all(np.isfinite(flux)) and np.all(flux > 0)
    # Optical surface flux of a ~5850 K star is ~1e6-1e7 erg/s/cm2/AA
    assert 1e5 < float(np.median(flux)) < 1e8


@pytest.mark.network
def test_live_bosz2017_end_to_end(tmp_path):
    """Download 4 small BOSZ 2017 R=500 .asc.bz2 spectra, build HDF5, verify vacuum & units."""
    summary = download_grid(
        "bosz2017",
        tmp_path / "bosz2017",
        teff=(5750, 6000),
        logg=(4.0, 4.5),
        mh=(0.0, 0.0),
        alpha=(0.0, 0.0),
        cm=(0.0, 0.0),
        resolution=500,
        wave_range=(3800, 9000),
        resample={"method": "log", "step": 1e-3},
        keep_raw=False,
        build_hdf5=True,
        workers=4,
        progress=False,
    )
    assert summary.total == 4
    assert summary.done == 4
    assert summary.failed == 0

    model = SpecModel.load(summary.hdf5_path, lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wave_frame == "vacuum"
    assert model.wave_air_threshold_aa is None
    flux = model.get_flux(teff=5750.0, logg=4.5)
    assert 1e5 < float(np.median(flux)) < 1e8


@pytest.mark.network
def test_live_phoenix_end_to_end(tmp_path):
    """Download 2 PHOENIX-ACES HiRes FITS + shared WAVE, crop/resample, verify 1e-8 unit conversion."""
    summary = download_grid(
        "phoenix",
        tmp_path / "phoenix",
        teff=(5800, 5900),
        logg=(4.5, 4.5),
        mh=(0.0, 0.0),
        alpha=(0.0, 0.0),
        resolution="HiRes",
        wave_range=(4000, 8000),
        resample={"method": "log", "step": 1e-3},
        keep_raw=False,
        build_hdf5=True,
        workers=2,
        progress=False,
    )
    assert summary.total == 2
    assert summary.done == 2
    assert summary.failed == 0
    assert list((tmp_path / "phoenix" / "raw").rglob("*.fits")) == []

    model = SpecModel.load(summary.hdf5_path, lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wave_frame == "vacuum"
    assert model.wave_air_threshold_aa is None
    flux = model.get_flux(teff=5800.0)
    # Verified surface flux of a 5800 K star in erg/s/cm2/AA (NOT 1e15 per cm!)
    assert 1e6 < float(np.median(flux)) < 2e7


@pytest.mark.network
def test_live_phoenix_medres_dry_run(tmp_path):
    """Verify live GWDG discovery for PHOENIX MedResFITS R10000 and A1 zip tiers."""
    s_r10k = download_grid(
        "phoenix",
        tmp_path / "phx_r10k",
        teff=(5000, 7000),
        logg=(2.5, 5.0),
        mh=(-1.0, 0.0),
        alpha=(0.0, 0.0),
        resolution=10000,
        dry_run=True,
        progress=False,
    )
    assert s_r10k.resolution == "R10000"
    assert s_r10k.total == 3  # Z-1.0, Z-0.5, Z-0.0

    s_a1 = download_grid(
        "phoenix",
        tmp_path / "phx_a1",
        teff=(5000, 7000),
        mh=(0.0, 0.0),
        resolution="A1",
        dry_run=True,
        progress=False,
    )
    assert s_a1.resolution == "A1"
    assert s_a1.total == 1


@pytest.mark.network
def test_live_allende2018_nsc5_end_to_end(tmp_path):
    """Download smallest Allende Prieto 2018 block (nsc/f_nsc5.dat.bz2, 26 MB), stream-filter & build HDF5."""
    summary = download_grid(
        "allende2018",
        tmp_path / "allende2018",
        teff=(20000, 25000),
        logg=(4.0, 5.0),
        mh=(0.0, 0.0),
        resolution=10000,
        grid_family="nsc",
        wave_range=(4000, 7000),
        resample={"method": "log", "step": 1e-3},
        keep_raw=False,
        build_hdf5=True,
        workers=1,
        progress=False,
    )
    assert summary.total == 1
    assert summary.done == 1
    assert summary.failed == 0

    model = SpecModel.load(summary.hdf5_path, lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wave_frame == "mixed"
    assert model.wave_air_threshold_aa == 2000.0
    assert model.grid.shape == (2, 2)  # 2 teff x 2 logg
    flux = model.get_flux(teff=20000.0, logg=4.0)
    assert np.all(np.isfinite(flux)) and float(np.median(flux)) > 1e7
