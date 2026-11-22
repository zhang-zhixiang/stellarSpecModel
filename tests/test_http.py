import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stellarSpecModel.archive.http import HttpFetcher
from stellarSpecModel.excepts import ChecksumMismatchError, DownloadError


class _Handler(BaseHTTPRequestHandler):
    payload = b'0123456789abcdef'
    support_range = True

    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        if self.path != '/file':
            self.send_response(404)
            self.end_headers()
            return
        start = 0
        header = self.headers.get('Range')
        if header and self.support_range:
            start = int(header.split('=')[1].split('-')[0])
            body = self.payload[start:]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{len(self.payload)-1}/{len(self.payload)}')
        else:
            body = self.payload
            self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()
    thread.join(timeout=2)


def test_download_full(server, tmp_path):
    fetcher = HttpFetcher(retries=0)
    dest = tmp_path / 'file.bin'
    fetcher.download(server + '/file', dest, expected_size=16)
    assert dest.read_bytes() == _Handler.payload


def test_download_resumes_partial(server, tmp_path):
    fetcher = HttpFetcher(retries=0)
    dest = tmp_path / 'file.bin'
    part = tmp_path / 'file.bin.part'
    part.write_bytes(_Handler.payload[:6])
    fetcher.download(server + '/file', dest, expected_size=16)
    assert dest.read_bytes() == _Handler.payload
    assert not part.exists()


def test_download_checksum_mismatch(server, tmp_path):
    fetcher = HttpFetcher(retries=0)
    with pytest.raises(ChecksumMismatchError):
        fetcher.download(server + '/file', tmp_path / 'x.bin', checksum='sha256:' + '0' * 64)


def test_download_404(server, tmp_path):
    fetcher = HttpFetcher(retries=0)
    with pytest.raises(DownloadError):
        fetcher.download(server + '/missing', tmp_path / 'x.bin')


def test_get_bytes_404_allow(server):
    fetcher = HttpFetcher(retries=0)
    assert fetcher.get_bytes(server + '/missing', allow_404=True) is None
