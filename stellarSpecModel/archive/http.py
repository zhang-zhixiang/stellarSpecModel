"""HTTP downloading with caching, resume, retries and integrity checks."""

from __future__ import annotations

import hashlib
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .. import config
from ..excepts import (
    ChecksumMismatchError,
    DownloadError,
    IncompleteDownloadError,
    OfflineError,
)

try:  # requests is the only optional dependency of the archive layer
    import requests
except ImportError:  # pragma: no cover - exercised only in minimal installs
    requests = None

_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass
class FileMeta:
    url: str
    status: int
    size: int | None = None
    etag: str | None = None
    last_modified: str | None = None


def checksum_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, checksum: str | None) -> None:
    if not checksum:
        return
    if ":" in checksum:
        algorithm, expected = checksum.split(":", 1)
    else:
        expected = checksum
        algorithm = "sha256" if len(expected) == 64 else "md5"
    actual = checksum_file(path, algorithm)
    if actual.lower() != expected.lower():
        raise ChecksumMismatchError(
            f"Checksum mismatch for {path.name}: expected {algorithm}:{expected}, got {actual}"
        )


class HttpFetcher:
    """A small, testable HTTP client used by all archive adapters."""

    def __init__(
        self,
        *,
        timeout: tuple[float, float] = (10.0, 60.0),
        retries: int = 4,
        backoff: float = 1.5,
        workers: int = 6,
        offline: bool = False,
        user_agent: str | None = None,
        session=None,
    ):
        self.timeout = timeout
        self.retries = int(retries)
        self.backoff = float(backoff)
        self.workers = max(1, int(workers))
        self.offline = bool(offline)
        self.user_agent = user_agent or config.HTTP_USER_AGENT
        self._session = session
        if self._session is None and requests is not None:
            self._session = requests.Session()
            self._session.headers.update({"User-Agent": self.user_agent})

    # ------------------------------------------------------------------
    # low level
    # ------------------------------------------------------------------
    def _ensure_online(self) -> None:
        if self.offline:
            raise OfflineError("Network access is disabled (offline=True)")

    def _require_requests(self):
        if requests is None:
            raise ImportError(
                "The archive downloader requires the 'requests' package. "
                "Install it with: pip install requests"
            )

    def _sleep(self, attempt: int) -> None:
        delay = self.backoff ** attempt + random.uniform(0, 0.25)
        time.sleep(min(delay, 30.0))

    def head(self, url: str) -> FileMeta:
        self._ensure_online()
        self._require_requests()
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                response = self._session.head(url, timeout=self.timeout,
                                              allow_redirects=True)
                if response.status_code in _RETRY_STATUS and attempt < self.retries:
                    last_error = DownloadError(f"HTTP {response.status_code} for {url}")
                    self._sleep(attempt)
                    continue
                size = response.headers.get("Content-Length")
                return FileMeta(
                    url=url,
                    status=response.status_code,
                    size=int(size) if size and size.isdigit() else None,
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                )
            except Exception as exc:  # noqa: BLE001 - requests raises many types
                last_error = exc
                if attempt < self.retries:
                    self._sleep(attempt)
        raise DownloadError(f"HEAD failed for {url}: {last_error}")

    def get_bytes(self, url: str, *, allow_404: bool = False,
                  refresh: bool = False) -> bytes | None:
        self._ensure_online()
        self._require_requests()
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                response = self._session.get(url, timeout=self.timeout)
                if response.status_code == 404 and allow_404:
                    return None
                if response.status_code == 404:
                    raise DownloadError(f"HTTP 404 for {url}")
                if response.status_code in _RETRY_STATUS and attempt < self.retries:
                    last_error = DownloadError(f"HTTP {response.status_code} for {url}")
                    self._sleep(attempt)
                    continue
                response.raise_for_status()
                return response.content
            except DownloadError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.retries:
                    self._sleep(attempt)
        raise DownloadError(f"GET failed for {url}: {last_error}")

    # ------------------------------------------------------------------
    # file download with Range resume
    # ------------------------------------------------------------------
    def download(self, url: str, destination: Path, *,
                 expected_size: int | None = None,
                 checksum: str | None = None,
                 progress=None) -> Path:
        """Download ``url`` to ``destination`` (atomically, resumable)."""
        self._ensure_online()
        self._require_requests()

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists():
            if expected_size is not None and destination.stat().st_size != expected_size:
                pass  # stale/corrupt -> redownload
            else:
                try:
                    verify_checksum(destination, checksum)
                    return destination
                except ChecksumMismatchError:
                    destination.unlink()

        part = destination.with_name(destination.name + ".part")
        start = part.stat().st_size if part.exists() else 0

        last_error = None
        for attempt in range(self.retries + 1):
            try:
                headers = {}
                if start:
                    headers["Range"] = f"bytes={start}-"
                response = self._session.get(url, timeout=self.timeout,
                                             stream=True, headers=headers)
                if response.status_code == 416 and start:
                    # The partial file may already be complete.
                    if expected_size is not None and start == expected_size:
                        os.replace(part, destination)
                        verify_checksum(destination, checksum)
                        return destination
                    part.unlink(missing_ok=True)
                    start = 0
                    continue
                if response.status_code == 404:
                    raise DownloadError(f"HTTP 404 for {url}")
                if response.status_code in _RETRY_STATUS and attempt < self.retries:
                    last_error = DownloadError(f"HTTP {response.status_code} for {url}")
                    self._sleep(attempt)
                    continue
                response.raise_for_status()

                if response.status_code == 200 and start:
                    # Server ignored Range: restart from scratch.
                    start = 0
                    mode = "wb"
                else:
                    mode = "ab" if start else "wb"

                total = None
                content_range = response.headers.get("Content-Range")
                if content_range and "/" in content_range:
                    try:
                        total = int(content_range.rsplit("/", 1)[1])
                    except ValueError:
                        total = None
                elif response.headers.get("Content-Length"):
                    total = start + int(response.headers["Content-Length"])

                with open(part, mode) as handle:
                    written = start
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if progress is not None:
                            progress(written, total)

                if expected_size is not None:
                    actual = part.stat().st_size
                    if actual != expected_size:
                        raise IncompleteDownloadError(
                            f"{url}: expected {expected_size} bytes, got {actual}"
                        )
                verify_checksum(part, checksum)
                os.replace(part, destination)
                return destination

            except (DownloadError, IncompleteDownloadError, ChecksumMismatchError):
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.retries:
                    if part.exists():
                        start = part.stat().st_size
                    self._sleep(attempt)
        raise DownloadError(f"Download failed for {url}: {last_error}")

    def download_many(self, jobs: Sequence[tuple[str, Path]], *,
                      expected_sizes: Sequence[int | None] | None = None,
                      checksums: Sequence[str | None] | None = None,
                      workers: int | None = None,
                      progress=None) -> list[Path]:
        """Download many files concurrently, preserving input order."""
        if not jobs:
            return []
        workers = min(workers or self.workers, len(jobs))
        expected_sizes = expected_sizes or [None] * len(jobs)
        checksums = checksums or [None] * len(jobs)

        results: list[Path | None] = [None] * len(jobs)
        errors = []

        def _run(index: int):
            url, path = jobs[index]
            return index, self.download(
                url, path,
                expected_size=expected_sizes[index],
                checksum=checksums[index],
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run, i): i for i in range(len(jobs))}
            try:
                for future in as_completed(futures):
                    index, path = future.result()
                    results[index] = path
                    if progress is not None:
                        progress(index + 1, len(jobs))
            except Exception as exc:
                for future in futures:
                    future.cancel()
                errors.append(exc)
                raise
        return [p for p in results if p is not None]
