class SpecModelError(Exception):
    """stellarSpecModel 基础异常类"""
    pass

class GridPointNotFoundError(SpecModelError):
    """恒星参数不在现有网格上时抛出"""
    pass

class ParameterConflictError(SpecModelError):
    """参数设置相互矛盾时抛出"""
    pass

class WavelengthOutOfBoundsError(SpecModelError):
    """重采样波长超出了模板波长物理边界时抛出"""
    pass

class AliasAlreadyExistsError(SpecModelError):
    """别名已经存在且未开启覆写时抛出"""
    pass


# ---------------------------------------------------------------------------
# Archive / download related exceptions
# ---------------------------------------------------------------------------

class ArchiveError(SpecModelError):
    """Base class for all archive access errors."""


class UnknownArchiveError(ArchiveError):
    """Requested archive is not registered."""


class SelectionError(ArchiveError):
    """The requested parameter selection is invalid or not covered."""


class DiscoveryError(ArchiveError):
    """The archive manifest/listing could not be discovered or parsed."""


class DownloadError(ArchiveError):
    """A remote file could not be downloaded."""


class ChecksumMismatchError(DownloadError):
    """Downloaded file does not match its declared checksum."""


class IncompleteDownloadError(DownloadError):
    """Downloaded file is shorter/longer than expected."""


class OfflineError(ArchiveError):
    """A network operation was requested in offline mode."""


class ParseError(ArchiveError):
    """A downloaded file could not be parsed as the expected format."""


class GridBuildError(ArchiveError):
    """The spectra could not be assembled into a valid SpecGrid."""


class ConfirmationRequired(ArchiveError):
    """The planned download is large and needs explicit confirmation."""

    def __init__(self, message, plan=None):
        super().__init__(message)
        self.plan = plan