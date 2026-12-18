"""Resilient HTTP/HTTPS (and FTP) downloader with resume, proxy, progress & integrity checks."""

from __future__ import annotations

import collections
import ftplib
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Mapping, Sequence

import requests
from requests.adapters import HTTPAdapter

from .. import config
from ..excepts import DownloadError, IncompleteDownloadError

_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class DownloadInterrupted(DownloadError):
    """Raised when a download is interrupted cleanly via ``stop_event``."""


def format_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{int(n)} B" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def format_rate(bps: float) -> str:
    return f"{format_bytes(max(0.0, bps))}/s"


def _emit_status(msg: str) -> None:
    """Write a status message to stderr without corrupting an active tqdm bar."""
    try:
        from tqdm.auto import tqdm
        tqdm.write(msg, file=sys.stderr)
    except Exception:
        print(msg, file=sys.stderr, flush=True)


class TransferTracker:
    """Thread-safe byte counter and rolling-window transfer rate estimator."""

    def __init__(self, window_seconds: float = 5.0):
        self._lock = threading.Lock()
        self._window = float(window_seconds)
        self._samples: collections.deque[tuple[float, int]] = collections.deque()
        self._start = time.monotonic()
        self.total_bytes = 0

    def add_bytes(self, n: int) -> None:
        if n <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self.total_bytes += n
            self._samples.append((now, n))
            cutoff = now - self._window
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

    @property
    def elapsed(self) -> float:
        return max(1e-6, time.monotonic() - self._start)

    def current_rate(self) -> float:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            if not self._samples:
                return 0.0
            window_bytes = sum(b for _, b in self._samples)
            span = max(0.25, now - self._samples[0][0])
            return window_bytes / span

    def avg_rate(self) -> float:
        with self._lock:
            return self.total_bytes / self.elapsed


def _normalize_proxies(proxy: str | Mapping[str, str] | None) -> dict[str, str] | None:
    if proxy is None:
        return None
    if isinstance(proxy, str):
        p = proxy.strip()
        if not p:
            return None
        return {"http": p, "https": p}
    return {str(k): str(v) for k, v in proxy.items() if v}


def verify_file_integrity(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_format: str = "any",
) -> None:
    """Validate that ``path`` is non-empty, matches expected size and file magic."""
    if not path.is_file():
        raise IncompleteDownloadError(f"missing file: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise IncompleteDownloadError(f"empty file: {path}")
    if expected_size is not None and size != expected_size:
        raise IncompleteDownloadError(
            f"{path.name}: expected {expected_size} bytes, got {size}"
        )

    with open(path, "rb") as fh:
        head = fh.read(512)

    fmt = expected_format.lower()
    if fmt == "fits":
        if not head.startswith(b"SIMPLE  ="):
            raise IncompleteDownloadError(
                f"{path.name}: invalid FITS header (starts with {head[:24]!r})"
            )
    elif fmt == "gzip":
        if not head.startswith(b"\x1f\x8b"):
            raise IncompleteDownloadError(
                f"{path.name}: invalid gzip magic (starts with {head[:24]!r})"
            )
    elif fmt == "bz2":
        if not head.startswith(b"BZh"):
            raise IncompleteDownloadError(
                f"{path.name}: invalid bzip2 magic (starts with {head[:24]!r})"
            )
    elif fmt == "zip":
        if not head.startswith(b"PK\x03\x04"):
            raise IncompleteDownloadError(
                f"{path.name}: invalid zip magic (starts with {head[:24]!r})"
            )
    elif fmt == "text":
        stripped = head.lstrip().lower()
        if stripped.startswith((b"<!doctype html", b"<html")):
            raise IncompleteDownloadError(
                f"{path.name}: received HTML error page instead of text spectrum"
            )


class HttpFetcher:
    """Thread-safe HTTP/HTTPS/FTP downloader with Keep-Alive, proxy, Range resume & progress.

    Each worker thread lazily gets its own ``requests.Session`` via
    ``threading.local()`` so connection pooling and Keep-Alive are safe under
    ``ThreadPoolExecutor`` concurrency.
    """

    def __init__(
        self,
        *,
        proxy: str | Mapping[str, str] | None = None,
        timeout: tuple[float, float] = (15.0, 60.0),
        ftp_timeout: float = 120.0,
        retries: int = 5,
        backoff_base: float = 1.5,
        max_backoff: float = 30.0,
        pool_maxsize: int = 8,
        workers: int = 6,
        chunk_size: int = 256 * 1024,
        user_agent: str | None = None,
        show_progress: bool = False,
        stop_event: threading.Event | None = None,
    ):
        self.proxies = _normalize_proxies(proxy)
        self.timeout = timeout
        self.ftp_timeout = float(ftp_timeout)
        self.retries = max(0, int(retries))
        self.backoff_base = float(backoff_base)
        self.max_backoff = float(max_backoff)
        self.pool_maxsize = max(2, int(pool_maxsize))
        self.workers = max(1, int(workers))
        self.chunk_size = int(chunk_size)
        self.user_agent = user_agent or config.HTTP_USER_AGENT
        self.show_progress = bool(show_progress)
        self.stop_event = stop_event
        self._local = threading.local()
        self._sessions: list[requests.Session] = []
        self._sessions_lock = threading.Lock()

    def _get_session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.trust_env = True  # honors HTTP_PROXY / HTTPS_PROXY automatically
            session.headers.update({
                "User-Agent": self.user_agent,
                "Connection": "keep-alive",
            })
            if self.proxies is not None:
                session.proxies.update(self.proxies)
            adapter = HTTPAdapter(
                pool_connections=self.pool_maxsize,
                pool_maxsize=self.pool_maxsize,
            )
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            self._local.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return session

    def close(self) -> None:
        with self._sessions_lock:
            for session in self._sessions:
                try:
                    session.close()
                except Exception:
                    pass
            self._sessions.clear()

    def __enter__(self) -> "HttpFetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise DownloadInterrupted("download interrupted by user")

    def _sleep_backoff(
        self,
        attempt: int,
        retry_after: str | None = None,
        *,
        label: str | None = None,
        reason: str | None = None,
    ) -> None:
        delay = min(self.max_backoff, (self.backoff_base ** attempt) + random.uniform(0.1, 0.5))
        if retry_after:
            try:
                delay = max(delay, min(self.max_backoff, float(retry_after)))
            except ValueError:
                pass
        if self.show_progress and label:
            _emit_status(
                f"  [retry {attempt + 1}/{self.retries}] {label}: {reason or 'error'}; "
                f"waiting {delay:.1f}s..."
            )
        end = time.monotonic() + delay
        while time.monotonic() < end:
            self._check_stop()
            time.sleep(min(0.25, max(0.0, end - time.monotonic())))

    # ------------------------------------------------------------------
    # streaming text & concurrent cached index fetches
    # ------------------------------------------------------------------
    def get_text(
        self,
        url: str,
        *,
        allow_404: bool = False,
        on_bytes: Callable[[int], None] | None = None,
        on_total: Callable[[int], None] | None = None,
    ) -> str | None:
        """Fetch an index page, README, or bulk script as UTF-8 text (streaming)."""
        self._check_stop()
        session = self._get_session()
        last_error: Exception | None = None
        short_name = url.rstrip("/").rsplit("/", 1)[-1] or url
        for attempt in range(self.retries + 1):
            self._check_stop()
            try:
                with session.get(url, timeout=self.timeout, stream=True) as resp:
                    if resp.status_code == 404:
                        if allow_404:
                            return None
                        raise DownloadError(f"HTTP 404 for {url}")
                    if resp.status_code in _RETRY_STATUS and attempt < self.retries:
                        last_error = DownloadError(f"HTTP {resp.status_code} for {url}")
                        self._sleep_backoff(
                            attempt,
                            resp.headers.get("Retry-After"),
                            label=short_name,
                            reason=f"HTTP {resp.status_code}",
                        )
                        continue
                    resp.raise_for_status()
                    cl = resp.headers.get("Content-Length")
                    if on_total is not None and cl and cl.isdigit():
                        on_total(int(cl))
                    chunks: list[bytes] = []
                    for chunk in resp.iter_content(chunk_size=64 * 1024):
                        self._check_stop()
                        if chunk:
                            chunks.append(chunk)
                            if on_bytes is not None:
                                on_bytes(len(chunk))
                    return b"".join(chunks).decode("utf-8", errors="replace")
            except (DownloadInterrupted, DownloadError):
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.retries:
                    self._sleep_backoff(attempt, label=short_name, reason=type(exc).__name__)
        raise DownloadError(f"GET failed for {url}: {last_error}")

    def fetch_texts(
        self,
        targets: Sequence[tuple[str, Path, bool]],
        *,
        desc: str = "Fetching index",
        refresh: bool = False,
    ) -> dict[Path, str | None]:
        """Concurrently fetch & cache remote index files with live byte/speed progress.

        Each item in ``targets`` is ``(url, cache_path, allow_404)``.
        Cached files are reused immediately unless ``refresh=True``.
        Remote index files use resumable ``.part`` HTTP downloads so large bulk
        scripts (e.g. BOSZ 2024 11 MB ``bulkdl.sh``) resume seamlessly if interrupted.
        """
        results: dict[Path, str | None] = {}
        to_fetch: list[tuple[str, Path, bool]] = []

        for url, cache_path, allow_404 in targets:
            if cache_path.is_file() and not refresh:
                results[cache_path] = cache_path.read_text(encoding="utf-8", errors="replace")
            else:
                to_fetch.append((url, cache_path, allow_404))

        if not to_fetch:
            return results

        n_total = len(to_fetch)
        n_cached = len(targets) - n_total
        n_workers = max(1, min(self.workers, n_total))
        tracker = TransferTracker()

        bar = None
        bar_lock = threading.Lock()
        done_count = 0
        known_total_bytes = 0
        last_fallback_log = time.monotonic()

        if self.show_progress:
            cache_note = f", {n_cached} cached" if n_cached else ""
            _emit_status(
                f"[discover] {desc}: fetching {n_total} remote index file(s)"
                f"{cache_note} (workers={n_workers})..."
            )
            try:
                from tqdm.auto import tqdm
                bar = tqdm(
                    total=0,
                    desc=desc,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    file=sys.stderr,
                    dynamic_ncols=True,
                )
                bar.set_postfix_str(f"idx=0/{n_total}")
            except ImportError:
                bar = None

        def _on_total(size: int) -> None:
            nonlocal known_total_bytes
            with bar_lock:
                known_total_bytes += size
                if bar is not None:
                    bar.total = known_total_bytes
                    bar.refresh()

        def _on_bytes(n: int) -> None:
            nonlocal last_fallback_log
            tracker.add_bytes(n)
            with bar_lock:
                if bar is not None:
                    bar.update(n)
                elif self.show_progress:
                    now = time.monotonic()
                    if now - last_fallback_log >= 2.0:
                        last_fallback_log = now
                        _emit_status(
                            f"  [discover] {desc}: {format_bytes(tracker.total_bytes)} "
                            f"({format_rate(tracker.current_rate())}, "
                            f"idx={done_count}/{n_total}, elapsed={tracker.elapsed:.1f}s)"
                        )

        def _fetch_one(spec: tuple[str, Path, bool]) -> tuple[Path, str | None]:
            url, cache_path, allow_404 = spec
            if refresh:
                cache_path.unlink(missing_ok=True)
            try:
                self.download_file(
                    url,
                    cache_path,
                    expected_format="any",
                    on_bytes=_on_bytes,
                    on_total=_on_total,
                    allow_404=allow_404,
                )
            except DownloadError as exc:
                if allow_404 and "HTTP 404" in str(exc):
                    return cache_path, None
                raise
            if not cache_path.is_file():
                return cache_path, None
            return cache_path, cache_path.read_text(encoding="utf-8", errors="replace")

        try:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_fetch_one, spec) for spec in to_fetch]
                for fut in as_completed(futures):
                    path, text = fut.result()
                    results[path] = text
                    with bar_lock:
                        done_count += 1
                        if bar is not None:
                            bar.set_postfix_str(f"idx={done_count}/{n_total}")
        finally:
            if bar is not None:
                bar.close()

        if self.show_progress:
            _emit_status(
                f"[discover] {desc}: fetched {n_total} index file(s) "
                f"({format_bytes(tracker.total_bytes)} in {tracker.elapsed:.1f}s, "
                f"avg {format_rate(tracker.avg_rate())})"
            )

        return results

    # ------------------------------------------------------------------
    # resumable file download (HTTP/HTTPS + FTP)
    # ------------------------------------------------------------------
    def download_file(
        self,
        url: str,
        dest: str | Path,
        *,
        expected_size: int | None = None,
        expected_format: str = "any",
        on_bytes: Callable[[int], None] | None = None,
        on_total: Callable[[int], None] | None = None,
        progress_desc: str | None = None,
        allow_404: bool = False,
    ) -> Path | None:
        """Download ``url`` to ``dest`` atomically via ``.part`` with resume & verification."""
        self._check_stop()
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Already downloaded and valid?
        if dest.is_file():
            try:
                verify_file_integrity(
                    dest,
                    expected_size=expected_size,
                    expected_format=expected_format,
                )
                return dest
            except IncompleteDownloadError:
                dest.unlink(missing_ok=True)

        # Optional per-file byte progress bar (used for shared wave files / huge single FTP files)
        local_bar = None
        if progress_desc and self.show_progress and on_bytes is None:
            try:
                from tqdm.auto import tqdm
                local_bar = tqdm(
                    total=expected_size or 0,
                    desc=progress_desc,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    file=sys.stderr,
                    dynamic_ncols=True,
                )
                part_existing = dest.with_name(dest.name + ".part")
                if part_existing.is_file():
                    local_bar.update(part_existing.stat().st_size)

                def _bar_bytes(n: int) -> None:
                    local_bar.update(n)

                def _bar_total(total: int) -> None:
                    if total > 0:
                        local_bar.total = total
                        local_bar.refresh()

                on_bytes = _bar_bytes
                on_total = _bar_total
            except ImportError:
                local_bar = None

        scheme = urllib.parse.urlparse(url).scheme.lower()
        try:
            if scheme == "ftp":
                return self._download_ftp(
                    url,
                    dest,
                    expected_size=expected_size,
                    expected_format=expected_format,
                    on_bytes=on_bytes,
                    on_total=on_total,
                )
            return self._download_http(
                url,
                dest,
                expected_size=expected_size,
                expected_format=expected_format,
                on_bytes=on_bytes,
                on_total=on_total,
                allow_404=allow_404,
            )
        finally:
            if local_bar is not None:
                local_bar.close()

    def _download_http(
        self,
        url: str,
        dest: Path,
        *,
        expected_size: int | None,
        expected_format: str,
        on_bytes: Callable[[int], None] | None,
        on_total: Callable[[int], None] | None,
        allow_404: bool = False,
    ) -> Path | None:
        session = self._get_session()
        part = dest.with_name(dest.name + ".part")
        last_error: Exception | None = None
        total_reported = False

        for attempt in range(self.retries + 1):
            self._check_stop()
            start = part.stat().st_size if part.is_file() else 0
            headers = {"Accept-Encoding": "identity"}
            if start > 0:
                headers["Range"] = f"bytes={start}-"

            try:
                with session.get(
                    url,
                    timeout=self.timeout,
                    stream=True,
                    headers=headers,
                ) as resp:
                    if resp.status_code == 404:
                        if allow_404:
                            return None
                        raise DownloadError(f"HTTP 404 for {url}")

                    if resp.status_code == 416 and start > 0:
                        if expected_size is not None and start == expected_size:
                            verify_file_integrity(
                                part,
                                expected_size=expected_size,
                                expected_format=expected_format,
                            )
                            os.replace(part, dest)
                            return dest
                        part.unlink(missing_ok=True)
                        continue

                    if resp.status_code in _RETRY_STATUS and attempt < self.retries:
                        last_error = DownloadError(f"HTTP {resp.status_code} for {url}")
                        self._sleep_backoff(
                            attempt,
                            resp.headers.get("Retry-After"),
                            label=dest.name,
                            reason=f"HTTP {resp.status_code}",
                        )
                        continue

                    resp.raise_for_status()

                    total_size: int | None = expected_size
                    mode = "wb"
                    if resp.status_code == 206 and start > 0:
                        cr = resp.headers.get("Content-Range", "")
                        match = _CONTENT_RANGE_RE.match(cr.strip())
                        if match and int(match.group(1)) == start:
                            mode = "ab"
                            if match.group(3) != "*":
                                total_size = int(match.group(3))
                        else:
                            part.unlink(missing_ok=True)
                            if attempt < self.retries:
                                continue
                            raise IncompleteDownloadError(
                                f"{url}: unexpected Content-Range {cr!r} for start={start}"
                            )
                    else:
                        start = 0
                        mode = "wb"
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            total_size = int(cl)

                    if on_total is not None and not total_reported and total_size:
                        on_total(total_size)
                        total_reported = True

                    with open(part, mode) as fh:
                        for chunk in resp.iter_content(chunk_size=self.chunk_size):
                            self._check_stop()
                            if chunk:
                                fh.write(chunk)
                                if on_bytes is not None:
                                    on_bytes(len(chunk))

                check_size = expected_size if expected_size is not None else total_size
                verify_file_integrity(
                    part,
                    expected_size=check_size,
                    expected_format=expected_format,
                )
                os.replace(part, dest)
                return dest

            except DownloadInterrupted:
                raise
            except IncompleteDownloadError as exc:
                last_error = exc
                if part.is_file() and (
                    (expected_size is not None and part.stat().st_size >= expected_size)
                    or "invalid " in str(exc)
                    or "HTML" in str(exc)
                ):
                    part.unlink(missing_ok=True)
                if attempt < self.retries:
                    self._sleep_backoff(attempt, label=dest.name, reason=str(exc))
            except DownloadError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.retries:
                    self._sleep_backoff(attempt, label=dest.name, reason=type(exc).__name__)

        raise DownloadError(f"Download failed for {url} after {self.retries + 1} attempts: {last_error}")

    def _download_ftp(
        self,
        url: str,
        dest: Path,
        *,
        expected_size: int | None,
        expected_format: str,
        on_bytes: Callable[[int], None] | None,
        on_total: Callable[[int], None] | None,
    ) -> Path:
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or ""
        port = parsed.port or 21
        user = urllib.parse.unquote(parsed.username) if parsed.username else "anonymous"
        passwd = urllib.parse.unquote(parsed.password) if parsed.password else "anonymous@"
        remote_path = urllib.parse.unquote(parsed.path)
        part = dest.with_name(dest.name + ".part")
        last_error: Exception | None = None
        total_reported = False

        for attempt in range(self.retries + 1):
            self._check_stop()
            start = part.stat().st_size if part.is_file() else 0
            ftp = ftplib.FTP()
            try:
                ftp.connect(host, port, timeout=self.ftp_timeout)
                if ftp.sock is not None:
                    try:
                        ftp.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    except OSError:
                        pass
                ftp.login(user, passwd)
                ftp.set_pasv(True)
                ftp.voidcmd("TYPE I")

                remote_size = expected_size
                if remote_size is None:
                    try:
                        remote_size = ftp.size(remote_path)
                    except ftplib.error_perm:
                        remote_size = None

                if on_total is not None and not total_reported and remote_size:
                    on_total(remote_size)
                    total_reported = True

                if remote_size is not None and start == remote_size and start > 0:
                    verify_file_integrity(
                        part,
                        expected_size=remote_size,
                        expected_format=expected_format,
                    )
                    os.replace(part, dest)
                    return dest
                if remote_size is not None and start > remote_size:
                    part.unlink(missing_ok=True)
                    start = 0

                use_rest = start > 0
                mode = "ab" if use_rest else "wb"
                try:
                    with open(part, mode) as fh:
                        written_since_flush = 0

                        def _write(chunk: bytes) -> None:
                            nonlocal written_since_flush
                            self._check_stop()
                            fh.write(chunk)
                            if on_bytes is not None:
                                on_bytes(len(chunk))
                            written_since_flush += len(chunk)
                            if written_since_flush >= 4 * 1024 * 1024:
                                fh.flush()
                                written_since_flush = 0

                        ftp.retrbinary(
                            f"RETR {remote_path}",
                            _write,
                            blocksize=self.chunk_size,
                            rest=start if use_rest else None,
                        )
                        fh.flush()
                except ftplib.error_perm as exc:
                    if use_rest:
                        part.unlink(missing_ok=True)
                        last_error = exc
                        if attempt < self.retries:
                            self._sleep_backoff(attempt, label=dest.name, reason="FTP REST rejected")
                            continue
                    raise

                verify_file_integrity(
                    part,
                    expected_size=remote_size,
                    expected_format=expected_format,
                )
                os.replace(part, dest)
                return dest

            except DownloadInterrupted:
                raise
            except IncompleteDownloadError as exc:
                last_error = exc
                if part.is_file() and (
                    (expected_size is not None and part.stat().st_size >= expected_size)
                    or "invalid " in str(exc)
                ):
                    part.unlink(missing_ok=True)
                if attempt < self.retries:
                    self._sleep_backoff(attempt, label=dest.name, reason=str(exc))
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.retries:
                    self._sleep_backoff(attempt, label=dest.name, reason=type(exc).__name__)
            finally:
                try:
                    ftp.close()
                except Exception:
                    pass

        raise DownloadError(f"FTP download failed for {url} after {self.retries + 1} attempts: {last_error}")
