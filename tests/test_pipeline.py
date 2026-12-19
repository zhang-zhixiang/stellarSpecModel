import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Mapping

import h5py
import numpy as np
import pytest
from astropy.io import fits

from stellarSpecModel.grid import SpecGrid
from stellarSpecModel.specmodel import SpecModel
from stellarSpecModel.download import (
    PostProcessConfig,
    SourceMeta,
    TaskItem,
    build_grid,
    download_grid,
    export_aria2,
)
from stellarSpecModel.download.state import TaskQueue


def _make_fits_bytes(arr: np.ndarray, bunit: str = "erg/s/cm^2/cm") -> bytes:
    buf = io.BytesIO()
    hdu = fits.PrimaryHDU(np.asarray(arr, dtype=np.float32))
    hdu.header["BUNIT"] = bunit
    hdu.writeto(buf)
    return buf.getvalue()


class _FakeSource:
    """In-memory local HTTP source mimicking PHOENIX-ACES with shared wavelength FITS."""

    meta = SourceMeta(
        name="phoenix",
        display_name="Mock PHOENIX",
        homepage="https://example.org",
        citations=("Test et al. 2026",),
        wave_frame="vacuum",
        wave_frame_note="Vacuum wavelengths throughout (mock).",
        flux_quantity="surface_flux_flambda",
        raw_flux_units="erg/s/cm^2/cm (x1e-8)",
        flux_units="erg/s/cm2/AA",
        wavelength_units="Angstrom",
        abundance_scale="[Fe/H]",
        coverage=(3500.0, 9500.0),
        resolutions={50000: "r50000"},
        default_resolution=50000,
        file_format="fits",
    )

    def __init__(self, base_url: str):
        self.base_url = base_url

    def select_resolution(self, target):
        return "r50000"

    def list_items(self, filters, resolution, fetcher, meta_dir, *, refresh=False):
        items = []
        for teff in (5000.0, 6000.0):
            for logg in (4.0, 4.5):
                for mh in (-1.0, 0.0):
                    rel = f"Z{mh:+.1f}/t{int(teff)}_g{logg:.1f}.fits"
                    items.append(
                        TaskItem(
                            task_id=rel,
                            url=f"{self.base_url}/files/{rel}",
                            filename=rel,
                            params={"teff": teff, "logg": logg, "mh": mh, "alpha": 0.0},
                            resolution=resolution,
                        )
                    )
        return items

    def fetch_shared_wave(self, resolution, fetcher, shared_dir):
        dest = shared_dir / "WAVE.fits"
        fetcher.download_file(f"{self.base_url}/WAVE.fits", dest, expected_format="fits")
        with fits.open(dest) as hdul:
            return np.asarray(hdul[0].data, dtype=np.float64)

    def iter_spectra(
        self, raw_path: Path, item: TaskItem, shared_wave, filters=None
    ) -> Iterator[tuple[dict[str, float], np.ndarray, np.ndarray]]:
        with fits.open(raw_path) as hdul:
            flux = np.asarray(hdul[0].data, dtype=np.float64) * 1e-8
        yield dict(item.params), shared_wave, flux


@pytest.fixture
def mock_server(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    wave = np.linspace(3500.0, 9500.0, 600)
    files: dict[str, bytes] = {"/WAVE.fits": _make_fits_bytes(wave, bunit="Angstrom")}
    for teff in (5000.0, 6000.0):
        for logg in (4.0, 4.5):
            for mh in (-1.0, 0.0):
                key = f"/files/Z{mh:+.1f}/t{int(teff)}_g{logg:.1f}.fits"
                # Distinct positive flux curve per grid node (in erg/s/cm^2/cm -> x1e8)
                flux_aa = (teff / 1000.0 + logg + (mh + 2.0)) * 1e6 * (1.0 + 0.05 * np.sin(wave / 500.0))
                files[key] = _make_fits_bytes(flux_aa * 1e8, bunit="erg/s/cm^2/cm")

    fail_paths: set[str] = set()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            if self.path in fail_paths:
                self.send_response(500)
                self.end_headers()
                return
            body = files.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", fail_paths
    httpd.shutdown()
    thread.join(timeout=2)


def test_streaming_keep_raw_false_and_hdf5_build(mock_server, tmp_path):
    base_url, _ = mock_server
    save_dir = tmp_path / "phx_run"
    src = _FakeSource(base_url)

    summary = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        wave_range=(4000.0, 8000.0),
        resample={"method": "log", "step": 1e-2},
        keep_raw=False,
        build_hdf5=True,
        workers=4,
        progress=False,
    )

    assert summary.total == 8
    assert summary.done == 8
    assert summary.failed == 0
    assert summary.hdf5_path is not None and summary.hdf5_path.is_file()

    # Raw FITS files must be deleted after streaming processing + SQLite done
    assert list((save_dir / "raw").rglob("*.fits")) == []
    # Processed lightweight .npy files must exist
    assert len(list((save_dir / "processed").glob("*.npy"))) == 9  # 8 spectra + target_wave.npy

    # Load built HDF5 with SpecModel and verify interpolation + defensive metadata
    model = SpecModel.load(summary.hdf5_path, lazy=False)
    assert model.flux_units == "erg/s/cm2/AA"
    assert model.wavelength_units == "Angstrom"
    assert model.wave_frame == "vacuum"
    assert model.grid.shape == (2, 2, 2)
    assert model.grid.axis_names == ("teff", "logg", "feh")
    assert model.grid.metadata["fixed_parameters"] == {"alpha": 0.0}
    assert model.grid.metadata["wave_frame_note"].startswith("Vacuum")
    assert len(model.grid.metadata["grid_hash"]) == 64
    assert model.grid.metadata["wave_range"][0] >= 4000.0
    assert model.grid.metadata["axes_range"]["teff"] == [5000.0, 6000.0]
    assert model.wave[0] >= 4000.0 and model.wave[-1] <= 8000.0

    # Interpolated flux at an exact grid node matches physical scale (~1e7 erg/s/cm2/AA)
    flux = model.get_flux(teff=6000.0, logg=4.5, feh=0.0)
    assert np.all(np.isfinite(flux))
    assert np.median(flux) == pytest.approx((6.0 + 4.5 + 2.0) * 1e6, rel=0.06)


def test_partial_failure_resumes_and_exports_aria2(mock_server, tmp_path):
    base_url, fail_paths = mock_server
    fail_paths.add("/files/Z+0.0/t6000_g4.5.fits")

    save_dir = tmp_path / "resume_run"
    src = _FakeSource(base_url)

    # First run: 7 succeed, 1 fails — batch must NOT abort!
    s1 = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        wave_range=(4000.0, 8000.0),
        keep_raw=False,
        workers=3,
        retries=0,
        progress=False,
    )
    assert s1.done == 7
    assert s1.failed == 1

    # Export aria2c manifest should list only the 1 failed task
    aria2_file = export_aria2(save_dir, proxy="http://127.0.0.1:7890")
    content = aria2_file.read_text(encoding="utf-8")
    assert "Z+0.0/t6000_g4.5.fits" in content
    assert "all-proxy=http://127.0.0.1:7890" in content
    assert "t5000_g4.0.fits" not in content

    # Recover server and re-run same call -> skips 7 done, completes the 1 failed!
    fail_paths.clear()
    s2 = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        wave_range=(4000.0, 8000.0),
        keep_raw=False,
        workers=3,
        retries=0,
        progress=False,
    )
    assert s2.skipped == 7
    assert s2.done == 8
    assert s2.failed == 0

    # Standalone single-threaded build_grid works after resume
    out_h5 = build_grid(save_dir, tmp_path / "merged.h5", progress=False)
    grid = SpecGrid.from_hdf5(out_h5, lazy=False)
    assert int(grid.valid_mask.sum()) == 8

    # Omitting output_h5 defaults to <config.grid_PATH>/<model_id>.h5
    from stellarSpecModel import config
    old_grid_path = config.grid_PATH
    try:
        config.grid_PATH = str(tmp_path / "default_grids")
        default_h5 = build_grid(save_dir, model_id="my_phx", progress=True)
        assert default_h5 == (tmp_path / "default_grids" / "my_phx.h5").resolve()
        assert default_h5.is_file()
    finally:
        config.grid_PATH = old_grid_path


def test_custom_post_process_callable(mock_server, tmp_path):
    base_url, _ = mock_server
    save_dir = tmp_path / "custom_pp"
    src = _FakeSource(base_url)

    def my_pp(wave, flux, params, meta):
        assert meta.flux_units == "erg/s/cm2/AA"
        m = (wave >= 5000.0) & (wave <= 6000.0)
        return wave[m], flux[m] * 2.0

    summary = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        post_process=my_pp,
        keep_raw=False,
        build_hdf5=True,
        workers=2,
        progress=False,
    )
    assert summary.done == 8
    grid = SpecGrid.from_hdf5(summary.hdf5_path, lazy=False)
    assert grid.wave[0] >= 5000.0 and grid.wave[-1] <= 6000.0


def test_default_save_dir_when_omitted(mock_server, tmp_path, monkeypatch):
    from stellarSpecModel import config

    monkeypatch.setattr(config, "download_PATH", str(tmp_path / "default_dl"))
    base_url, _ = mock_server
    src = _FakeSource(base_url)

    summary = download_grid(
        src,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        dry_run=True,
        progress=False,
    )
    assert summary.save_dir == (tmp_path / "default_dl" / "phoenix" / "r50000").resolve()
    assert (summary.save_dir / "download_state.sqlite3").is_file()


def test_prevents_mixing_resolution_or_conflicting_post_process(mock_server, tmp_path):
    from stellarSpecModel.excepts import SelectionError

    base_url, _ = mock_server
    save_dir = tmp_path / "isolated_run"
    src = _FakeSource(base_url)

    s1 = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        wave_range=(4000.0, 8000.0),
        resample={"method": "log", "step": 1e-2},
        keep_raw=False,
        workers=2,
        progress=False,
    )
    assert s1.done == 8

    # Switching resolution inside the same save_dir must raise SelectionError
    class _OtherResSource(_FakeSource):
        def select_resolution(self, target):
            return "r10000"

    with pytest.raises(SelectionError, match="already contains resolution"):
        download_grid(
            _OtherResSource(base_url),
            save_dir,
            teff=(5000, 6000),
            logg=(4.0, 4.5),
            mh=(-1.0, 0.0),
            progress=False,
        )

    # Switching wave_range / resample on existing processed spectra must raise SelectionError
    with pytest.raises(SelectionError, match="conflicts with requested post_process"):
        download_grid(
            src,
            save_dir,
            teff=(5000, 6000),
            logg=(4.0, 4.5),
            mh=(-1.0, 0.0),
            wave_range=(4500.0, 7500.0),
            resample={"method": "log", "step": 2e-2},
            keep_raw=False,
            progress=False,
        )

    # build_grid() explicitly passed wave_range/resample MUST genuinely re-crop & resample processed .npy!
    rebuilt_h5 = build_grid(
        save_dir,
        tmp_path / "recropped.h5",
        wave_range=(4500.0, 6500.0),
        resample={"method": "linear", "step": 50.0},
        progress=False,
    )
    grid = SpecGrid.from_hdf5(rebuilt_h5, lazy=False)
    assert grid.wave[0] == pytest.approx(4500.0)
    assert grid.wave[-1] == pytest.approx(6500.0)
    assert grid.n_wave == 41  # (6500 - 4500) / 50 + 1
    assert np.all(np.isfinite(grid.flux_tensor))


def test_build_grid_from_raw_decompresses_each_file_only_once(tmp_path, monkeypatch):
    """Building from raw PHOENIX MedRes .zip must never call iter_spectra twice per file."""
    import zipfile
    from stellarSpecModel.download.sources.phoenix import PhoenixSource

    save_dir = tmp_path / "phoenix_medres"
    raw_dir = save_dir / "raw" / "R10000"
    raw_dir.mkdir(parents=True)

    zip_path = raw_dir / "PHOENIX-ACES-AGSS-COND-2011_R10000FITS_Z-0.0.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for teff in (5000, 6000):
            for logg in (4.0, 4.5):
                buf = io.BytesIO()
                hdu = fits.PrimaryHDU(np.full(32, float(teff + logg * 100) * 1e8, dtype=np.float32))
                hdu.header["CRVAL1"] = float(np.log(4000.0))
                hdu.header["CDELT1"] = 1e-3
                hdu.header["CTYPE1"] = "AWAV-LOG"
                hdu.header["BUNIT"] = "erg/s/cm^2/cm"
                hdu.writeto(buf)
                zf.writestr(
                    f"lte0{teff}-{logg:.2f}-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits",
                    buf.getvalue(),
                )

    rel = "R10000/PHOENIX-ACES-AGSS-COND-2011_R10000FITS_Z-0.0.zip"
    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        q.set_meta(
            {
                "source": "phoenix",
                "resolution": "R10000",
                "filters": {"teff": [5000.0, 6000.0], "logg": [4.0, 4.5], "mh": [0.0, 0.0]},
            }
        )
        q.upsert_tasks(
            [
                TaskItem(
                    task_id=rel,
                    url="https://example.org/r10k.zip",
                    filename=rel,
                    params={"mh": 0.0, "alpha": 0.0},
                    resolution="R10000",
                    extra={"file_format": "zip", "multi_spectrum": "true", "alpha": "0.0"},
                )
            ],
            source="phoenix",
        )
        q.mark_done(rel, raw_path=f"raw/{rel}")

    iter_calls = 0
    orig_iter = PhoenixSource.iter_spectra

    def _counting_iter(self, *args, **kwargs):
        nonlocal iter_calls
        iter_calls += 1
        yield from orig_iter(self, *args, **kwargs)

    monkeypatch.setattr(PhoenixSource, "iter_spectra", _counting_iter)

    out_h5 = build_grid(save_dir, tmp_path / "medres.h5", progress=False)
    assert iter_calls == 1
    grid = SpecGrid.from_hdf5(out_h5, lazy=False)
    assert grid.shape == (2, 2)
    assert grid.axis_names == ("teff", "logg")
    assert grid.metadata["fixed_parameters"] == {"feh": 0.0, "alpha": 0.0}
    assert np.all(np.isfinite(grid.flux_tensor))


def test_export_aria2_validates_save_dir_and_includes_shared_wave(tmp_path):
    # save_dir=None must raise ValueError cleanly (never NameError)
    with pytest.raises(ValueError, match="save_dir"):
        export_aria2(None)  # type: ignore[arg-type]

    # BOSZ 2024 r50000 needs bosz2024_wave_r50000.txt in shared/
    save_dir = tmp_path / "bosz_r50k"
    save_dir.mkdir()
    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        q.set_meta({"source": "bosz2024", "resolution": "r50000"})
        q.upsert_tasks(
            [
                TaskItem(
                    task_id="r50000/m+0.00/spec.txt.gz",
                    url="https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/spec.txt.gz",
                    filename="r50000/m+0.00/spec.txt.gz",
                    params={"teff": 5750.0, "logg": 4.5, "mh": 0.0},
                    resolution="r50000",
                )
            ],
            source="bosz2024",
        )

    manifest = export_aria2(save_dir)
    text = manifest.read_text(encoding="utf-8")
    assert "bosz2024_wave_r50000.txt" in text
    assert f"dir={(save_dir / 'shared').resolve().as_posix()}" in text
    assert "r50000/m+0.00/spec.txt.gz" in text

    # Once shared wave exists on disk, export_aria2 skips re-downloading it
    shared_file = save_dir / "shared" / "bosz2024_wave_r50000.txt"
    shared_file.parent.mkdir(parents=True, exist_ok=True)
    shared_file.write_text("5000.0\n5001.0\n", encoding="utf-8")
    manifest2 = export_aria2(save_dir)
    text2 = manifest2.read_text(encoding="utf-8")
    assert "bosz2024_wave_r50000.txt" not in text2
    assert "r50000/m+0.00/spec.txt.gz" in text2

    # Unfinished tasks from a different resolution in a legacy flat queue must be excluded
    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        q.upsert_tasks(
            [
                TaskItem(
                    task_id="r10000/m+0.00/other.txt.gz",
                    url="https://archive.stsci.edu/hlsps/bosz/bosz2024/r10000/m+0.00/other.txt.gz",
                    filename="r10000/m+0.00/other.txt.gz",
                    params={"teff": 5750.0, "logg": 4.5, "mh": 0.0},
                    resolution="r10000",
                )
            ],
            source="bosz2024",
        )
    text3 = export_aria2(save_dir).read_text(encoding="utf-8")
    assert "r50000/m+0.00/spec.txt.gz" in text3
    assert "r10000/m+0.00/other.txt.gz" not in text3


def test_cli_build_dtype_option_preserves_float64(mock_server, tmp_path):
    from stellarSpecModel.cli import main

    base_url, _ = mock_server
    save_dir = tmp_path / "dtype_run"
    src = _FakeSource(base_url)

    summary = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, 0.0),
        keep_raw=False,
        workers=2,
        progress=False,
    )
    assert summary.done == 8

    out_h5 = tmp_path / "built_float64.h5"
    assert main([
        "build", str(save_dir), "-o", str(out_h5), "--dtype", "float64", "--json",
    ]) == 0
    grid = SpecGrid.from_hdf5(out_h5, lazy=False)
    assert grid.flux_tensor.dtype == np.float64


def test_incremental_download_merges_filters_forwards_dtype_and_guards_legacy_post_process(
    mock_server, tmp_path
):
    from stellarSpecModel.download.sources import params_match
    from stellarSpecModel.excepts import SelectionError

    base_url, _ = mock_server

    class _FilteringFakeSource(_FakeSource):
        def list_items(self, filters, resolution, fetcher, meta_dir, *, refresh=False):
            return [
                it
                for it in super().list_items(filters, resolution, fetcher, meta_dir, refresh=refresh)
                if params_match(it.params, filters)
            ]

    src = _FilteringFakeSource(base_url)
    save_dir = tmp_path / "inc_run"

    # Run 1: mh=-1.0 with float64 post_process -> build_hdf5 must preserve float64 dtype
    pp = PostProcessConfig(
        wave_range=(4000.0, 8000.0),
        resample={"method": "log", "step": 1e-2},
        dtype="float64",
        zero_policy="nan",
    )
    s1 = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(-1.0, -1.0),
        keep_raw=False,
        post_process=pp,
        build_hdf5=tmp_path / "run1.h5",
        workers=2,
        progress=False,
    )
    assert s1.total == 4 and s1.done == 4
    g1 = SpecGrid.from_hdf5(s1.hdf5_path, lazy=False)
    assert g1.flux_tensor.dtype == np.float64
    assert g1.metadata["fixed_parameters"]["feh"] == -1.0

    # Run 2: incrementally add mh=0.0 into the same save_dir -> filters merge to [-1.0, 0.0]
    s2 = download_grid(
        src,
        save_dir,
        teff=(5000, 6000),
        logg=(4.0, 4.5),
        mh=(0.0, 0.0),
        keep_raw=False,
        post_process=pp,
        build_hdf5=tmp_path / "merged.h5",
        workers=2,
        progress=False,
    )
    assert s2.total == 4 and s2.done == 4
    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        assert q.get_meta()["filters"]["mh"] == [-1.0, 0.0]

    g_merged = SpecGrid.from_hdf5(s2.hdf5_path, lazy=False)
    assert g_merged.shape == (2, 2, 2)
    assert g_merged.flux_tensor.dtype == np.float64
    np.testing.assert_allclose(g_merged.axes["feh"], [-1.0, 0.0])

    # Explicit filters on build_grid() narrows processed entries cleanly
    sub_h5 = build_grid(
        save_dir,
        tmp_path / "sub_only_zero.h5",
        filters={"feh": (0.0, 0.0)},
        progress=False,
    )
    g_sub = SpecGrid.from_hdf5(sub_h5, lazy=False)
    assert g_sub.axis_names == ("teff", "logg")
    assert g_sub.metadata["fixed_parameters"]["feh"] == 0.0

    # Legacy directory with target_wave.npy but missing post_process meta must still be guarded
    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        q.set_meta({"post_process": None})
    with pytest.raises(SelectionError, match="conflicts with requested post_process"):
        download_grid(
            src,
            save_dir,
            teff=(5000, 6000),
            logg=(4.0, 4.5),
            mh=(0.0, 0.0),
            keep_raw=False,
            post_process=pp,
            progress=False,
        )


def test_build_grid_multiprocess_bosz2017_matches_serial_and_compression_options(tmp_path):
    """Multiprocess build_grid(workers=2) must match serial workers=1 bit-for-bit and support lzf/none."""
    import bz2

    save_dir = tmp_path / "bosz17_raw"
    raw_dir = save_dir / "raw" / "insbroad_050000"
    raw_dir.mkdir(parents=True)

    wave = np.linspace(4500.0, 5500.0, 50)
    tasks: list[TaskItem] = []
    for teff in (5000.0, 6000.0):
        for logg in (4.0, 4.5):
            rel = f"insbroad_050000/amp00cp00op00t{int(teff)}g{int(logg*10)}v20modrt0b50000rs.asc.bz2"
            fpath = save_dir / "raw" / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            col1 = (teff + logg * 100.0) * (1.0 + 0.05 * np.sin(wave / 200.0))
            with bz2.open(fpath, "wt", encoding="ascii") as fh:
                for w, f in zip(wave, col1):
                    fh.write(f"{w:.4f} {f:.6e} {f * 1.1:.6e}\n")
            tasks.append(
                TaskItem(
                    task_id=rel,
                    url=f"https://example.org/{rel}",
                    filename=rel,
                    params={"teff": teff, "logg": logg, "mh": 0.0, "cm": 0.0, "alpha": 0.0, "vmicro": 2.0},
                    resolution="insbroad_050000",
                )
            )

    with TaskQueue(save_dir / "download_state.sqlite3") as q:
        q.set_meta({"source": "bosz2017", "resolution": "insbroad_050000"})
        q.upsert_tasks(tasks, source="bosz2017")
        for t in tasks:
            q.mark_done(t.task_id, raw_path=f"raw/{t.filename}")

    h5_serial = build_grid(
        save_dir,
        tmp_path / "serial.h5",
        wave_range=(4600.0, 5400.0),
        resample={"method": "log", "resolution": 100},
        workers=1,
        compression="gzip",
        compression_level=1,
        progress=False,
    )
    h5_parallel = build_grid(
        save_dir,
        tmp_path / "parallel.h5",
        wave_range=(4600.0, 5400.0),
        resample={"method": "log", "resolution": 100},
        workers=2,
        compression="lzf",
        progress=False,
    )
    h5_none = build_grid(
        save_dir,
        tmp_path / "none.h5",
        workers=2,
        compression="none",
        progress=False,
    )

    g1 = SpecGrid.from_hdf5(h5_serial, lazy=False)
    g2 = SpecGrid.from_hdf5(h5_parallel, lazy=False)
    np.testing.assert_array_equal(g1.wave, g2.wave)
    assert np.array_equal(g1.flux_tensor, g2.flux_tensor, equal_nan=True)
    assert np.array_equal(g1.valid_mask, g2.valid_mask)
    assert np.all(g1.valid_mask)

    with h5py.File(h5_serial, "r") as f:
        assert f["flux_tensor"].compression == "gzip"
        assert f["flux_tensor"].compression_opts == 1
    with h5py.File(h5_parallel, "r") as f:
        assert f["flux_tensor"].compression == "lzf"
    with h5py.File(h5_none, "r") as f:
        assert f["flux_tensor"].compression is None
