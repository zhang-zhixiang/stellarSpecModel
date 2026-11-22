"""Local cache for archive manifests, listings and downloaded products."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .. import config
from ..excepts import DiscoveryError


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Windows
            pass
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:  # pragma: no cover - Windows
            pass
        handle.close()


class CacheStore:
    """Filesystem layout::

        <root>/<archive>/<release>/
            meta/<sha1(url)>.bin        # cached listings / bulk scripts
            raw/<remote.key>            # downloaded spectra
            state/files.json            # size/sha256/etag of downloaded files
            manifest/<name>.json        # pinned manifests
    """

    def __init__(self, root: str | Path | None, archive: str, release: str):
        root = Path(root or config.archive_PATH).expanduser()
        self.base = root / archive / release
        self.meta_dir = self.base / "meta"
        self.raw_dir = self.base / "raw"
        self.state_dir = self.base / "state"
        self.manifest_dir = self.base / "manifest"
        for directory in (self.meta_dir, self.raw_dir, self.state_dir, self.manifest_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "files.json"
        self._state = None

    # ------------------------------------------------------------------
    # meta (listings, bulk scripts, wavelength grids)
    # ------------------------------------------------------------------
    def meta_path(self, url: str) -> Path:
        return self.meta_dir / (_sha1(url) + ".bin")

    def get_meta(self, url: str, fetcher, *, allow_404: bool = False,
                 refresh: bool = False) -> bytes | None:
        path = self.meta_path(url)
        if path.exists() and not refresh:
            return path.read_bytes()
        data = fetcher.get_bytes(url, allow_404=allow_404)
        if data is None:
            return None
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return data

    def get_text(self, url: str, fetcher, *, allow_404: bool = False,
                 refresh: bool = False) -> str | None:
        data = self.get_meta(url, fetcher, allow_404=allow_404, refresh=refresh)
        if data is None:
            return None
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # raw files
    # ------------------------------------------------------------------
    def path_for(self, remote) -> Path:
        return self.raw_dir / remote.key

    def is_cached(self, remote) -> bool:
        path = self.path_for(remote)
        if not path.is_file():
            return False
        if remote.size is not None and path.stat().st_size != remote.size:
            return False
        return True

    # ------------------------------------------------------------------
    # per-file state (size / checksum / etag)
    # ------------------------------------------------------------------
    @property
    def state(self) -> dict:
        if self._state is None:
            if self.state_file.exists():
                try:
                    self._state = json.loads(self.state_file.read_text())
                except json.JSONDecodeError:
                    self._state = {}
            else:
                self._state = {}
        return self._state

    def record(self, key: str, **fields) -> None:
        entry = self.state.setdefault(key, {})
        entry.update(fields)

    def save_state(self) -> None:
        tmp = self.state_file.with_name(self.state_file.name + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True))
        os.replace(tmp, self.state_file)

    # ------------------------------------------------------------------
    # pinned manifests
    # ------------------------------------------------------------------
    def manifest_path(self, name: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        return self.manifest_dir / (safe + ".json")

    def load_manifest(self, name: str):
        from .base import Manifest
        path = self.manifest_path(name)
        if not path.exists():
            return None
        try:
            return Manifest.from_dict(json.loads(path.read_text()))
        except (json.JSONDecodeError, KeyError) as exc:
            raise DiscoveryError(f"Corrupted cached manifest {path}: {exc}") from exc

    def save_manifest(self, name: str, manifest) -> None:
        path = self.manifest_path(name)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(manifest.to_dict(), indent=2))
        os.replace(tmp, path)

    # ------------------------------------------------------------------
    def lock(self, name: str):
        return _file_lock(self.state_dir / (name + ".lock"))
