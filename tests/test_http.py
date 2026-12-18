import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stellarSpecModel.download.fetcher import (
    DownloadInterrupted,
    HttpFetcher,
    TransferTracker,
    _normalize_proxies,
    format_bytes,
    format_rate,
)
from stellarSpecModel.excepts import DownloadError


class _Handler(BaseHTTPRequestHandler):
    payload = gzip.compress(b"1.0 2.0\n3.0 4.0\n")
    support_range = True
    fail_first_n = 0
    _calls = 0

    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        type(self)._calls += 1
        if self.path == "/flaky" and type(self)._calls <= self.fail_first_n:
            self.send_response(503)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        if self.path == "/html_error":
            body = b"<html><body>Service maintenance</body></html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path not in ("/file", "/flaky"):
            self.send_response(404)
            self.end_headers()
            return

        start = 0
        header = self.headers.get("Range")
        if header and self.support_range:
            start = int(header.split("=")[1].split("-")[0])
            if start >= len(self.payload):
                self.send_response(416)
                self.end_headers()
                return
            body = self.payload[start:]
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}"
            )
        else:
            body = self.payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    _Handler.support_range = True
    _Handler.fail_first_n = 0
    _Handler._calls = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    thread.join(timeout=2)


def test_download_full_and_gzip_magic(server, tmp_path):
    with HttpFetcher(retries=0) as fetcher:
        dest = tmp_path / "spec.txt.gz"
        fetcher.download_file(
            server + "/file",
            dest,
            expected_size=len(_Handler.payload),
            expected_format="gzip",
        )
        assert dest.read_bytes() == _Handler.payload


def test_download_resumes_partial(server, tmp_path):
    with HttpFetcher(retries=0) as fetcher:
        dest = tmp_path / "spec.txt.gz"
        part = tmp_path / "spec.txt.gz.part"
        part.write_bytes(_Handler.payload[:8])
        fetcher.download_file(
            server + "/file",
            dest,
            expected_size=len(_Handler.payload),
            expected_format="gzip",
        )
        assert dest.read_bytes() == _Handler.payload
        assert not part.exists()


def test_download_retries_on_503(server, tmp_path):
    _Handler.fail_first_n = 1
    with HttpFetcher(retries=2, backoff_base=0.05, max_backoff=0.1) as fetcher:
        dest = tmp_path / "spec.txt.gz"
        fetcher.download_file(server + "/flaky", dest, expected_format="gzip")
        assert dest.read_bytes() == _Handler.payload


def test_rejects_html_error_page_with_200(server, tmp_path):
    with HttpFetcher(retries=0) as fetcher:
        with pytest.raises(DownloadError):
            fetcher.download_file(server + "/html_error", tmp_path / "x.gz", expected_format="gzip")
        with pytest.raises(DownloadError):
            fetcher.download_file(server + "/html_error", tmp_path / "x.txt", expected_format="text")


def test_download_404_and_get_text_allow_404(server, tmp_path):
    with HttpFetcher(retries=0) as fetcher:
        with pytest.raises(DownloadError):
            fetcher.download_file(server + "/missing", tmp_path / "x.bin")
        assert fetcher.get_text(server + "/missing", allow_404=True) is None


def test_stop_event_interrupts_cleanly(server, tmp_path):
    ev = threading.Event()
    ev.set()
    with HttpFetcher(retries=0, stop_event=ev) as fetcher:
        with pytest.raises(DownloadInterrupted):
            fetcher.download_file(server + "/file", tmp_path / "x.gz")


def test_proxy_normalization():
    assert _normalize_proxies(None) is None
    assert _normalize_proxies("http://127.0.0.1:7890") == {
        "http": "http://127.0.0.1:7890",
        "https": "http://127.0.0.1:7890",
    }
    assert _normalize_proxies({"https": "http://proxy:8080"}) == {"https": "http://proxy:8080"}


def test_fetch_texts_concurrent_and_cached(server, tmp_path):
    p1 = tmp_path / "idx1.txt"
    p2 = tmp_path / "idx_missing.txt"
    with HttpFetcher(retries=0, workers=2, show_progress=True) as fetcher:
        res = fetcher.fetch_texts(
            [
                (server + "/html_error", p1, False),
                (server + "/missing", p2, True),
            ],
            desc="Test index",
        )
        assert "Service maintenance" in (res[p1] or "")
        assert res[p2] is None
        # Second call hits local cache for p1
        res2 = fetcher.fetch_texts([(server + "/html_error", p1, False)], desc="Test index")
        assert res2[p1] == res[p1]


def test_transfer_tracker_and_formatters():
    t = TransferTracker()
    t.add_bytes(1024 * 1024)
    assert t.total_bytes == 1024 * 1024
    assert t.current_rate() > 0
    assert format_bytes(1536) == "1.50 KB"
    assert format_rate(2 * 1024 * 1024) == "2.00 MB/s"
