import datetime
import json
import os
import weakref
from pathlib import Path

import h5py
import numpy as np

_JSON_PREFIX = "json:"
_SUPPORTED_FLUX_SCALES = ("log10",)


def _close_h5_file(h5_file) -> None:
    """Safely close an h5py.File handle (used by ``close()`` and ``weakref.finalize``)."""
    try:
        if h5_file is not None and getattr(h5_file, "id", None) and h5_file.id.valid:
            h5_file.close()
    except Exception:  # noqa: BLE001
        pass


def _encode_attr(value):
    """Encode a metadata value so that it can be stored as an HDF5 attribute."""
    if isinstance(value, (str, bytes, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (dict, list, tuple)):
        return _JSON_PREFIX + json.dumps(
            value, ensure_ascii=False, sort_keys=True, default=str
        )
    return str(value)


def _decode_attr(value):
    """Inverse of :func:`_encode_attr`."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str) and value.startswith(_JSON_PREFIX):
        try:
            return json.loads(value[len(_JSON_PREFIX):])
        except json.JSONDecodeError:
            return value
    return value


def _decode_axis_names(value):
    if isinstance(value, str):
        return tuple(value.split(","))
    result = []
    for item in np.asarray(value).ravel():
        if isinstance(item, bytes):
            item = item.decode("utf-8")
        result.append(str(item))
    return tuple(result)


class SpecGrid:
    def __init__(self, wave, axes, axis_names, flux_tensor, valid_mask=None,
                 grid_parameters=None, metadata=None, h5_file=None):
        """N-dimensional spectral grid.

        Args:
            wave (np.ndarray): 1D wavelength array (Angstrom).
            axes (dict): axis name -> 1D array of (sorted, unique) values.
            axis_names (list): names of each axis, e.g. ``['teff', 'logg', 'feh']``.
            flux_tensor (np.ndarray): (n_0, ..., n_k, n_wave) array of ``log10(flux)``.
            valid_mask (np.ndarray, optional): (n_0, ..., n_k) bool array.
            grid_parameters (dict, optional): per-node auxiliary arrays.
            metadata (dict, optional): grid metadata written as HDF5 attributes.
            h5_file: open h5py file handle for lazy loading.
        """
        self.wave = np.asarray(wave, dtype=np.float64)
        self.axes = axes
        self.axis_names = tuple(axis_names)
        self.flux_tensor = flux_tensor

        self._h5_file = h5_file
        self._h5_pid = os.getpid() if h5_file is not None else None
        self._finalizer = (
            weakref.finalize(self, _close_h5_file, h5_file)
            if h5_file is not None
            else None
        )

        if valid_mask is not None:
            self.valid_mask = np.asarray(valid_mask)
        else:
            self.valid_mask = np.ones(self.flux_tensor.shape[:-1], dtype=bool)

        self.grid_parameters = grid_parameters or {}

        self.metadata = metadata if metadata is not None else {}
        self._init_default_metadata()
        self._validate_dimensions()

    # ------------------------------------------------------------------
    # validation / metadata
    # ------------------------------------------------------------------
    def _init_default_metadata(self):
        """Inject creation time and v1/v2 semantic defaults."""
        if 'creation_date' not in self.metadata:
            self.metadata['creation_date'] = datetime.datetime.now().isoformat()
        if 'is_derived' not in self.metadata:
            self.metadata['is_derived'] = False
        self.metadata.setdefault('flux_scale', 'log10')
        self.metadata.setdefault('flux_units', 'erg/s/cm2/AA')
        self.metadata.setdefault('wavelength_units', 'Angstrom')

    def _validate_dimensions(self):
        expected_grid_shape = tuple(len(self.axes[p]) for p in self.axis_names)
        expected_flux_shape = expected_grid_shape + (len(self.wave),)

        if self.valid_mask.shape != expected_grid_shape:
            raise ValueError(f"Mask shape {self.valid_mask.shape} mismatches axes shape {expected_grid_shape}")

        if tuple(self.flux_tensor.shape) != expected_flux_shape:
            raise ValueError(f"Flux tensor shape {self.flux_tensor.shape} mismatches expected {expected_flux_shape}")

        scale = self.metadata.get('flux_scale', 'log10')
        if scale not in _SUPPORTED_FLUX_SCALES:
            raise ValueError(
                f"Unsupported flux_scale {scale!r}. Supported: {_SUPPORTED_FLUX_SCALES}"
            )

    # ------------------------------------------------------------------
    # HDF5 I/O
    # ------------------------------------------------------------------
    @classmethod
    def from_hdf5(cls, filepath, lazy=True):
        """Load a grid (and its metadata) from an HDF5 file."""
        f = h5py.File(filepath, 'r')
        try:
            wave = np.asarray(f['wave'][:], dtype=np.float64)

            axis_names = _decode_axis_names(f.attrs['axis_names'])

            axes = {}
            for name in axis_names:
                axes[name] = np.asarray(f[f'axes/{name}'][:])

            grid_parameters = {}
            if "grid_parameters" in f:
                group = f["grid_parameters"]
                for key in group.keys():
                    grid_parameters[key] = group[key][:]

            flux_tensor = f['flux_tensor'] if lazy else f['flux_tensor'][:]
            valid_mask = f['valid_mask'][:] if 'valid_mask' in f else None

            metadata = {}
            for key, value in f.attrs.items():
                if key == 'axis_names':
                    continue
                metadata[key] = _decode_attr(value)

            if not lazy:
                f.close()
                file_handle = None
            else:
                file_handle = f

            return cls(wave, axes, axis_names, flux_tensor, valid_mask,
                       grid_parameters, metadata, h5_file=file_handle)

        except Exception as e:
            f.close()
            raise e

    def to_hdf5(self, filepath, *, format_version=2, compression='gzip',
                compression_opts=4, chunks=True, atomic=True):
        """Save the grid and metadata to an HDF5 file.

        ``format_version=2`` adds the semantic attributes required by archive
        ingestion (``flux_scale``, ``flux_units``, ``flux_kind``,
        ``wave_medium``, provenance, ...).  v1 readers can still read v2 files
        because all new information is additive.

        ``grid_parameters`` is always written (the pre-1.1 implementation
        silently dropped it).
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        target = filepath
        if atomic:
            target = filepath.with_name(filepath.name + '.tmp')
            if target.exists():
                target.unlink()

        try:
            with h5py.File(target, 'w') as f:
                f.create_dataset('wave', data=np.asarray(self.wave, dtype=np.float64))
                self._write_flux_tensor(f, compression, compression_opts, chunks)
                f.create_dataset('valid_mask', data=np.asarray(self.valid_mask, dtype=bool))

                for name, array in self.axes.items():
                    f.create_dataset(f'axes/{name}', data=np.asarray(array))

                if self.grid_parameters:
                    group = f.create_group('grid_parameters')
                    for key, value in self.grid_parameters.items():
                        self._write_parameter(group, key, value)

                f.attrs['axis_names'] = [str(n) for n in self.axis_names]
                f.attrs['format_version'] = int(format_version)

                for key, value in self.metadata.items():
                    if key in ('axis_names', 'format_version'):
                        continue
                    f.attrs[key] = _encode_attr(value)

            if atomic:
                os.replace(target, filepath)

        except Exception:
            if atomic and target.exists():
                target.unlink()
            raise

    def _write_flux_tensor(self, handle, compression, compression_opts, chunks):
        kwargs = {}
        if compression:
            kwargs.update(compression=compression,
                          compression_opts=compression_opts,
                          shuffle=True)
        if chunks is not None:
            kwargs['chunks'] = chunks

        tensor = self.flux_tensor
        if isinstance(tensor, h5py.Dataset):
            dset = handle.create_dataset('flux_tensor', shape=tensor.shape,
                                         dtype=tensor.dtype, **kwargs)
            for index in range(tensor.shape[0]):
                dset[index] = tensor[index]
        else:
            handle.create_dataset('flux_tensor', data=np.asarray(tensor), **kwargs)

    @staticmethod
    def _write_parameter(group, key, value):
        array = np.asarray(value)
        if array.dtype.kind in ('U', 'S', 'O'):
            data = np.asarray([str(item) for item in array.ravel()],
                              dtype=h5py.string_dtype())
            data = data.reshape(array.shape)
            group.create_dataset(key, data=data)
        else:
            group.create_dataset(key, data=array)

    @property
    def is_lazy(self) -> bool:
        """True if ``flux_tensor`` is backed by an HDF5 dataset rather than an in-memory array."""
        return self._h5_file is not None or isinstance(self.flux_tensor, h5py.Dataset)

    def load_into_memory(self) -> "SpecGrid":
        """Materialize a lazy HDF5 ``flux_tensor`` into RAM and close the HDF5 handle.

        No-op if the grid is already in memory.  After this call the grid is
        picklable and safe for read-only Copy-on-Write sharing across forked
        worker processes (e.g. ``emcee`` / ``multiprocessing.Pool``).
        """
        if isinstance(self.flux_tensor, h5py.Dataset):
            if self._h5_pid is not None and self._h5_pid != os.getpid():
                raise RuntimeError(
                    "Cannot materialize a lazy-loaded SpecGrid in a forked child process "
                    "(HDF5 handles are not fork-safe). Load with lazy=False or call "
                    "load_into_memory() before creating the multiprocessing Pool."
                )
            self.flux_tensor = self.flux_tensor[:]
        self.close()
        return self

    def close(self):
        finalizer = getattr(self, '_finalizer', None)
        if finalizer is not None:
            finalizer()
            self._finalizer = None
        h5_file = getattr(self, '_h5_file', None)
        if h5_file is not None:
            _close_h5_file(h5_file)
            self._h5_file = None
        self._h5_pid = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------------
    # download integration (network code lives in ``stellarSpecModel.download``)
    # ------------------------------------------------------------------
    @classmethod
    def from_download(cls, source, save_dir=None, **kwargs):
        """Download, build, and load a grid from a supported spectral source.

        Thin convenience wrapper over :func:`stellarSpecModel.download.download_grid`
        that imports network code lazily so core interpolation stays offline.
        """
        from .download import download_grid

        kwargs = dict(kwargs)
        kwargs.setdefault("build_hdf5", True)
        summary = download_grid(source, save_dir, **kwargs)
        if summary.hdf5_path is None:
            raise RuntimeError(
                f"Download for {source!r} did not produce an HDF5 file "
                f"(done={summary.done}, failed={summary.failed}, interrupted={summary.interrupted})"
            )
        return cls.from_hdf5(summary.hdf5_path, lazy=False)

    @classmethod
    def from_archive(cls, archive, save_dir=None, **kwargs):
        """Backward-compatible wrapper forwarding to :meth:`from_download`."""
        return cls.from_download(archive, save_dir=save_dir, **kwargs)

    @classmethod
    def list_sources(cls):
        from .download import list_sources as _list
        return _list()

    @classmethod
    def describe_source(cls, source):
        from .download import describe_source as _describe
        return _describe(source)

    list_archives = list_sources
    describe_archive = describe_source

    # ------------------------------------------------------------------
    # properties (including defensive physical-unit & wave-frame accessors)
    # ------------------------------------------------------------------
    @property
    def shape(self):
        return self.flux_tensor.shape[:-1]

    @property
    def ndim(self):
        return len(self.axis_names)

    @property
    def n_wave(self):
        return len(self.wave)

    @property
    def format_version(self):
        return int(self.metadata.get('format_version', 1))

    @property
    def flux_units(self) -> str:
        return str(self.metadata.get('flux_units', 'erg/s/cm2/AA'))

    @property
    def wavelength_units(self) -> str:
        return str(self.metadata.get('wavelength_units', 'Angstrom'))

    @property
    def wave_frame(self) -> str:
        return str(self.metadata.get('wave_frame', self.metadata.get('wave_medium', 'unknown')))

    @property
    def wave_air_threshold_aa(self) -> float | None:
        val = self.metadata.get('wave_air_threshold_aa')
        if val is None or val == 'None':
            return None
        return float(val)

    @property
    def wave_vacuum(self) -> np.ndarray:
        """Wavelength array unified to vacuum Angstroms per ``wave_frame``."""
        from .preprocess.wave import to_vacuum
        return to_vacuum(
            self.wave,
            self.wave_frame,
            air_threshold_aa=self.wave_air_threshold_aa,
        )

    def __repr__(self):
        return (f"SpecGrid(shape={tuple(self.shape)}, n_wave={self.n_wave}, "
                f"axes={self.axis_names}, id={self.metadata.get('id')!r})")
