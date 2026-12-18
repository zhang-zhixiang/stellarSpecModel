"""Flat, resilient stellar spectral template download module.

Public API
----------
- :func:`download_grid`: pre-filter, resumable concurrent download, optional
  streaming crop/resample + raw cleanup, and optional safe HDF5 merge.
- :func:`build_grid`: single-threaded safe HDF5 v2 merge from a downloaded folder.
- :func:`export_aria2`: export unfinished tasks to an ``aria2c -i`` manifest.
- :func:`list_sources` / :func:`describe_source` / :func:`get_source`.
"""

from .fetcher import DownloadInterrupted, HttpFetcher
from .pipeline import (
    DownloadSummary,
    PostProcessConfig,
    build_grid,
    default_save_dir,
    download_grid,
    export_aria2,
)
from .sources import (
    GridSource,
    SourceMeta,
    TaskItem,
    describe_source,
    get_source,
    list_sources,
)
from .state import TaskQueue, TaskRecord

__all__ = [
    "download_grid",
    "build_grid",
    "export_aria2",
    "default_save_dir",
    "PostProcessConfig",
    "DownloadSummary",
    "list_sources",
    "describe_source",
    "get_source",
    "GridSource",
    "SourceMeta",
    "TaskItem",
    "TaskQueue",
    "TaskRecord",
    "HttpFetcher",
    "DownloadInterrupted",
]
