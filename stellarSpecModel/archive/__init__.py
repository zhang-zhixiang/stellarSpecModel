"""Archive adapters and download pipeline.

Importing this package is cheap; individual adapters are imported on demand by
``stellarSpecModel.archive.registry``.
"""

from .api import DownloadCancelled, from_archive
from .base import ArchiveSpec, AxisSpec, RawSpectrum, Selection
from .registry import describe_archive, get_adapter, list_archives

__all__ = [
    'from_archive', 'DownloadCancelled', 'list_archives', 'describe_archive',
    'get_adapter', 'ArchiveSpec', 'AxisSpec', 'Selection', 'RawSpectrum',
]
