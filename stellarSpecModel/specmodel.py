import copy
import os
import json
import hashlib
import numpy as np
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from tqdm.auto import tqdm
from .grid import SpecGrid
from .excepts import AliasAlreadyExistsError, WavelengthOutOfBoundsError
from .preprocess.builder import _detect_sampling
from .preprocess.resample import resample_spectrum
from . import config
from . import registry
import logging
logger = logging.getLogger(__name__)


def _json_safe(obj):
    """Recursively convert numpy arrays/scalars and tuples into JSON-serializable values."""
    if isinstance(obj, np.ndarray):
        arr = (
            np.asarray(obj, dtype=np.float64)
            if np.issubdtype(obj.dtype, np.number)
            else np.asarray(obj)
        )
        return {
            "__ndarray__": True,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {
            str(k): _json_safe(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


modelRegistry = None


def _get_registry():
    global modelRegistry
    if modelRegistry is None:
        modelRegistry = registry.get_registry()
    return modelRegistry


class SpecModel:
    def __init__(self, grid: SpecGrid):
        """
        :param grid: SpecGrid, including data and meta info
        """
        self.grid = grid

    @classmethod
    def list_models(cls, kind: str = None) -> list:
        """
        列出注册表中的模型。
        
        :param kind: 筛选特定类型的模型，支持 'official', 'local', 'derived', 'alias'。
                     如果不传，则列出全部模型。
        :return: 包含模型信息的字典列表。
        """
        # 每次列出前，仅在内存中刷新底层物理文件的真实存在状态（只读，不强制写盘）
        reg = _get_registry()
        reg.refresh_status(save=False)
        
        if kind:
            valid_kinds = ["official", "local", "derived", "alias", "archive"]
            if kind not in valid_kinds:
                raise ValueError(f"Invalid kind '{kind}'. Must be one of {valid_kinds}")
            models = [m for m in reg.list_all_models() if m.get("kind") == kind]
        else:
            models = reg.list_all_models()

        # 为了方便用户在终端/Notebook查看，直接打印一张漂亮的简表
        if not models:
            print(f"No models found in registry for kind: {kind or 'all'}")
            return models

        print(f"{'Model ID':<30} | {'Kind':<10} | {'Status':<10} | {'Target/Parent':<20}")
        print("-" * 78)
        for m in models:
            m_id = m.get("id", "")
            m_kind = m.get("kind", "")
            m_status = m.get("status", "")
            # 对于 alias 展示 target，对于 derived 展示 parent
            m_extra = m.get("target", m.get("parent", "")) 
            print(f"{m_id:<30} | {m_kind:<10} | {m_status:<10} | {m_extra:<20}")
            
        return models

    @classmethod
    def get(cls, model_id: str, lazy: bool = True):
        """
        通过注册表中的 Model ID 加载模型。
        会自动穿透 alias 别名，寻找真实的物理文件。
        """
        # 1. 检查注册表中是否存在该 ID
        reg = _get_registry()
        if not reg.exists(model_id):
            raise KeyError(
                f"Model '{model_id}' not found in registry. "
                "Use SpecModel.list_models() to see available models."
            )
            
        # 2. 检查状态
        record = reg.get(model_id)
        if record.get("status") == "remote":
            raise RuntimeError(
                f"Model '{model_id}' is marked as 'remote'. "
                "You need to download it first before loading."
            )
        elif record.get("status") == "missing":
            raise FileNotFoundError(
                f"The physical file for model '{model_id}' is missing from the disk."
            )
            
        # 3. 通过 Registry 获取绝对物理路径 (底层会自动处理 alias 的递归透传)
        absolute_path = reg.get_absolute_path(model_id)
        
        if absolute_path is None or not absolute_path.exists():
            raise FileNotFoundError(f"Resolved path for model '{model_id}' does not exist: {absolute_path}")
            
        # 4. 调用已有的 load 方法加载物理文件
        logger.info(f"Loading model '{model_id}' from {absolute_path}")
        return cls.load(absolute_path, lazy=lazy)

    @classmethod
    def load(cls, filepath, lazy=True):
        """
        class method: direct loading from HDF5 file
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Derived grid file not found at {filepath}")
        
        # 依赖 SpecGrid 自身的 HDF5 读取能力
        loaded_grid = SpecGrid.from_hdf5(filepath, lazy=lazy)
        return cls(loaded_grid)

    @staticmethod
    def _normalize_wavelength_dict(wavelength: dict | None) -> dict:
        """Normalize both flat and nested ``wavelength`` dicts into a canonical form."""
        if wavelength is None or wavelength == {}:
            return {}
        if not isinstance(wavelength, dict):
            raise ValueError(f"'wavelength' must be a dict, got {type(wavelength).__name__}.")

        allowed_top = {"range", "method", "step", "resolution", "R", "grid", "resample"}
        unknown = set(wavelength.keys()) - allowed_top
        if unknown:
            raise ValueError(
                f"Unknown wavelength option(s): {sorted(unknown)}. "
                f"Allowed keys: {sorted(allowed_top)}."
            )

        out: dict = {}
        if wavelength.get("range") is not None:
            r = wavelength["range"]
            if not isinstance(r, (tuple, list, np.ndarray)) or len(r) != 2:
                raise ValueError("'range' must be a 2-element (min, max) sequence.")
            lo, hi = float(r[0]), float(r[1])
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                raise ValueError(
                    f"'range' must satisfy min < max with finite values, got {(lo, hi)}."
                )
            out["range"] = [lo, hi]

        has_resample = wavelength.get("resample") is not None
        has_flat_resample = any(
            wavelength.get(k) is not None for k in ("method", "step", "resolution", "R", "grid")
        )
        if has_resample and has_flat_resample:
            raise ValueError(
                "Cannot mix 'resample' with top-level 'method', 'step', 'resolution', 'R', or 'grid'."
            )

        def _parse_resample_fields(src: dict) -> None:
            if src.get("grid") is not None:
                if any(src.get(k) is not None for k in ("method", "step", "resolution", "R")):
                    raise ValueError(
                        "'grid' cannot be used together with 'method', 'step', or 'resolution'."
                    )
                out["grid"] = np.asarray(src["grid"], dtype=np.float64)
                return

            method_val = src.get("method")
            step_val = src.get("step")
            res_val = src.get("resolution")
            r_val = src.get("R")

            if res_val is not None and r_val is not None:
                raise ValueError("Cannot specify both 'resolution' and 'R'.")
            if res_val is None:
                res_val = r_val

            if step_val is not None and res_val is not None:
                raise ValueError("Cannot specify both 'step' and 'resolution'.")

            if res_val is not None:
                res_f = float(res_val)
                if not np.isfinite(res_f) or res_f <= 0:
                    raise ValueError(
                        f"'resolution' must be a positive finite number, got {res_val}."
                    )
                if method_val is not None and str(method_val).lower() not in ("log", "dln", "r"):
                    raise ValueError(
                        f"'resolution' is only supported with logarithmic resampling "
                        f"('method': 'log'), got method={method_val!r}."
                    )
                out["method"] = "log"
                out["step"] = 1.0 / res_f
                return

            if method_val is not None:
                out["method"] = str(method_val)
            if step_val is not None:
                out["step"] = float(step_val)

        if has_resample:
            rs = wavelength["resample"]
            if isinstance(rs, dict):
                allowed_rs = {"method", "step", "resolution", "R", "grid"}
                unknown_rs = set(rs.keys()) - allowed_rs
                if unknown_rs:
                    raise ValueError(
                        f"Unknown 'resample' option(s): {sorted(unknown_rs)}. "
                        f"Allowed keys: {sorted(allowed_rs)}."
                    )
                _parse_resample_fields(rs)
            elif isinstance(rs, (np.ndarray, list, tuple)):
                out["grid"] = np.asarray(rs, dtype=np.float64)
            else:
                raise ValueError(
                    "'resample' must be a dict ({'method', 'step'|'resolution'}) "
                    "or a 1D wavelength array."
                )
        else:
            _parse_resample_fields(wavelength)

        return out

    def _generate_cache_key(self, select: dict, wavelength: dict,
                            parent_fingerprint: str | None = None) -> str:
        """
        Generate a unique hash fingerprint based on the normalized select,
        wavelength and (optionally) the parent grid fingerprint.
        """
        norm_select = {}
        for k in sorted(select.keys()):
            val = select[k]
            if isinstance(val, tuple):
                norm_select[k] = {"range": _json_safe(val)}
            elif isinstance(val, (list, np.ndarray)):
                norm_select[k] = _json_safe(np.asarray(val).tolist())
            else:
                norm_select[k] = _json_safe(val)

        canon_wave = self._normalize_wavelength_dict(wavelength) if wavelength else {}
        norm_wave = _json_safe(canon_wave)

        fingerprint = {
            "selection": norm_select,
            "wavelength": norm_wave,
            "parent": parent_fingerprint or "unknown",
        }
        fingerprint_str = json.dumps(fingerprint, sort_keys=True)
        return hashlib.md5(fingerprint_str.encode('utf-8')).hexdigest()

    def _valid_wavelength(self, wavelength: dict | None = None):
        canon = self._normalize_wavelength_dict(wavelength)
        parent_min = float(np.min(self.grid.wave))
        parent_max = float(np.max(self.grid.wave))

        if not canon:
            wave_range = (parent_min, parent_max)
            return wave_range, False, 'custom', None

        wave_range = tuple(canon["range"]) if "range" in canon else None
        method = canon.get("method")
        step = canon.get("step")
        grid = canon.get("grid")

        tol_lo = parent_min - 1e-12 * max(1.0, abs(parent_min))
        tol_hi = parent_max + 1e-12 * max(1.0, abs(parent_max))

        # grid cannot coexist with other wavelength-generation options
        if grid is not None:
            if wave_range is not None:
                raise ValueError("'grid' cannot be used together with 'range'.")
            if method is not None or step is not None:
                raise ValueError("'grid' cannot be used together with 'method' or 'step'.")

            grid = np.asarray(grid, dtype=np.float64)
            if grid.ndim != 1 or grid.size < 2:
                raise ValueError("'grid' must be a 1D array with at least 2 wavelength points.")
            if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
                raise ValueError("'grid' must be finite and strictly increasing.")
            if grid[0] < tol_lo or grid[-1] > tol_hi:
                raise WavelengthOutOfBoundsError(
                    f"Requested wavelength grid [{grid[0]:g}, {grid[-1]:g}] extends outside "
                    f"parent grid coverage [{parent_min:g}, {parent_max:g}]."
                )

            wave_range = (float(grid[0]), float(grid[-1]))
            return wave_range, True, _detect_sampling(grid), grid

        # method and step must appear together
        if (method is None) != (step is None):
            raise ValueError("'method' and 'step' must be specified together.")

        if wave_range is None:
            wave_range = (parent_min, parent_max)

        # validate method
        if method is None:
            if wave_range[1] < parent_min or wave_range[0] > parent_max:
                raise WavelengthOutOfBoundsError(
                    f"Requested wavelength range {wave_range} does not overlap "
                    f"parent grid coverage [{parent_min:g}, {parent_max:g}]."
                )
            return wave_range, False, 'custom', None

        if not np.isfinite(step) or step <= 0:
            raise ValueError(f"'step' must be a positive finite number, got {step}.")

        min_w, max_w = wave_range
        if min_w < tol_lo or max_w > tol_hi:
            raise WavelengthOutOfBoundsError(
                f"Requested resampling range [{min_w:g}, {max_w:g}] extends outside "
                f"parent grid coverage [{parent_min:g}, {parent_max:g}]."
            )

        if method == 'linear':
            n_pts = int((max_w - min_w) / step) + 1
            if n_pts < 2:
                raise ValueError(
                    f"Resampling step {step} is too large for range [{min_w:g}, {max_w:g}]."
                )
            new_wave = np.linspace(min_w, max_w, num=n_pts, endpoint=True)
            return wave_range, True, method, new_wave
        elif method == 'log':
            if min_w <= 0:
                raise ValueError("Logarithmic wavelength resampling requires positive wavelengths.")
            log_min_w, log_max_w = np.log(min_w), np.log(max_w)
            n_pts = int((log_max_w - log_min_w) / step) + 1
            if n_pts < 2:
                raise ValueError(
                    f"Logarithmic resampling step {step} is too large for range [{min_w:g}, {max_w:g}]."
                )
            log_new_wave = np.linspace(log_min_w, log_max_w, num=n_pts, endpoint=True)
            new_wave = np.exp(log_new_wave)
            new_wave[0] = min_w
            new_wave[-1] = max_w
            return wave_range, True, method, new_wave
        else:
            raise ValueError(f"Unsupported resampling method '{method}'.")

    def derive(
        self,
        select: dict | None = None,
        wavelength: dict | None = None,
        *,
        alias: str | None = None,
        cache_dir: str | Path | None = None,
        overwrite: bool = False,
        progress: bool = False,
        lazy: bool = False,
    ) -> "SpecModel":
        """
        Create a derived spectral model from the current model.

        The ``derive`` method creates a new spectral grid by selecting a
        subset of the original parameter grid and/or modifying the wavelength
        sampling. It does not generate new physical models or interpolate
        along model parameter axes.

        Model parameters (e.g. ``teff``, ``logg``, ``feh``) can only be
        selected from existing grid points. The wavelength axis is treated
        differently and supports both wavelength selection and resampling.

        Parameters
        ----------
        select : dict, optional
            Selection rules for model parameters.

            The dictionary keys must correspond to existing parameter axes
            in the current model grid. Each parameter selection can be
            specified either as a range or as an explicit list of grid values.

            Examples
            --------
            Select a parameter range:

            >>> model.derive(
            ...     select={
            ...         "teff": (4500, 7000),
            ...         "logg": (2.0, 5.0)
            ...     }
            ... )

            Select specific existing grid points:

            >>> model.derive(
            ...     select={
            ...         "teff": numpy.ndarray([4500, 5000, 5500]),
            ...         "logg": (3.0, 4.0)
            ...     }
            ... )

            Notes
            -----
            - Parameters not included in ``select`` are preserved.
            - No interpolation is performed on model parameter axes.
            - Different spectral model families may contain different
            parameters. For example, a white dwarf model may only contain
            ``teff`` and ``logg``, while a stellar atmosphere model may
            additionally contain ``feh`` or ``alphaFe``.

        wavelength : dict, optional
            Operations applied to the wavelength axis.

            Supported operations include:

            ``range``
                Select a wavelength interval while preserving the original
                wavelength sampling.

                Example:

                >>> wavelength={
                ...     "range": (4000, 8000)
                ... }

            ``resample``
                Generate a regular wavelength grid using a predefined sampling
                scheme.

                Example (linear sampling):

                >>> wavelength={
                ...     "resample": {
                ...         "method": "linear",
                ...         "step": 1.0
                ...     }
                ... }

                Example (logarithmic sampling by step or resolution R = lambda / dlambda):

                >>> wavelength={
                ...     "resample": {
                ...         "method": "log",
                ...         "step": 1e-4          # or "resolution": 10000
                ...     }
                ... }

                Example (custom sampling):

                >>> wavelength={
                        "resample": numpy.linspace(4000, 8000, 1000)
                    }

            Notes
            -----
            The wavelength operation order is:

            1. Crop the wavelength range (if specified).
            2. Generate the target wavelength grid.
            3. Interpolate spectra onto the new wavelength grid.

            Unlike model parameters, wavelength sampling can be changed.

        alias : str, optional
            User-defined name for the derived model.

            The alias is stored in the model metadata and can be used for
            identification in model registries or cache systems.

        cache_dir : str or pathlib.Path, optional
            Directory used to store the derived model.

            If provided, the derived model will be saved in this directory.
            Existing derived models may be reused if the same derivation
            configuration is found in the cache.

            If ``None``, the default package cache directory is used.

        overwrite : bool, default=False
            Whether to overwrite an existing cached derived model.

            If ``False``, an existing cached model with the same derivation
            hash may be reused.

            If ``True``, the derived model will be regenerated and the
            existing cached file will be replaced.

        lazy : bool, default=False
            Controls whether a cached derived grid is opened lazily on cache
            hit.  Defaults to ``False`` (loaded into RAM with the HDF5 handle
            closed) so cache hits and fresh derivations behave identically and
            are immediately safe for parallel MCMC (``fork`` COW / ``pickle``).

        Returns
        -------
        SpecModel
            A new derived spectral model.

            The returned model contains provenance information describing
            the parent model and all derivation operations.

        Raises
        ------
        ValueError
            If an invalid parameter name, parameter value, or wavelength
            operation is provided.

            Examples
            --------
            >>> model.derive(
            ...     select={"feh": (-1, 0)}
            ... )
            ValueError:
                Parameter 'feh' is not available.
                Available parameters: ['teff', 'logg']

        Notes
        -----
        The derived model keeps a complete record of its origin:

        Examples
        --------
        >>> derived.metadata["derived_from"]
        {
            "parent": "MARCS",
            "selection": {
                "teff": [4500, 7000],
                "logg": [2, 5]
            },
            "wavelength": {
                "range": [4000, 9000],
                "resample": {
                    "method": "log",
                    "step": 1e-4
                }
            }
        }

        This provenance information is used for:

        - reproducibility,
        - cache hashing,
        - model registry management,
        - future plugin extensions.
        """

        select = select or {}
        wavelength = wavelength or {}

        # 1. Validate select & wavelength before touching cache or registry
        select_values = {}
        for param, val in select.items():
            if param not in self.grid.axis_names:
                raise ValueError(
                    f"Parameter '{param}' is not available. "
                    f"Available parameters: {list(self.grid.axis_names)}"
                )
            axis_arr = self.grid.axes[param]
            if isinstance(val, (list, np.ndarray)):
                req_pts = np.asarray(val, dtype=np.float64)
                if req_pts.ndim != 1 or req_pts.size == 0:
                    raise ValueError(
                        f"Selection list for '{param}' must be a non-empty 1D sequence."
                    )
                matched = []
                invalid_pts = []
                for pt in req_pts:
                    hits = axis_arr[np.isclose(axis_arr, pt, rtol=1e-9, atol=1e-9)]
                    if hits.size == 0:
                        invalid_pts.append(float(pt))
                    else:
                        matched.append(float(hits[0]))
                if invalid_pts:
                    raise ValueError(f"Grid points {invalid_pts} for '{param}' do not exist.")
                select_values[param] = np.unique(matched)
            elif isinstance(val, tuple):
                if len(val) != 2:
                    raise ValueError(f"Grid point range for '{param}' must be a tuple of (min, max).")
                min_pt, max_pt = val
                arg = (axis_arr >= min_pt) & (axis_arr <= max_pt)
                select_value = axis_arr[arg]
                if len(select_value) == 0:
                    raise ValueError(
                        f"Grid point range for {param} ({min_pt}, {max_pt}) "
                        "does not match any existing grid points."
                    )
                select_values[param] = select_value
            else:
                raise ValueError(
                    f"Invalid selection value for '{param}': {val}. "
                    "Must be a tuple, list, or ndarray."
                )

        slice_indices = []
        kept_axis_names = []
        new_axes = {}
        singleton_axes = {}
        squeeze_axis_positions = []

        for axis_pos, param in enumerate(self.grid.axis_names):
            axis_vals = self.grid.axes[param]
            if param in select_values:
                val = select_values[param]
                mask = np.any([np.isclose(axis_vals, v, rtol=1e-9, atol=1e-9) for v in val], axis=0)
            else:
                mask = np.ones_like(axis_vals, dtype=bool)
            keep_idx = np.where(mask)[0]
            slice_indices.append(keep_idx)
            selected_vals = axis_vals[keep_idx]
            if len(selected_vals) == 1:
                singleton_axes[param] = float(selected_vals[0])
                squeeze_axis_positions.append(axis_pos)
            else:
                kept_axis_names.append(param)
                new_axes[param] = selected_vals

        if not kept_axis_names:
            raise ValueError(
                "Selection leaves only a single point on every parameter axis; "
                "a derived SpecGrid requires at least one axis with >= 2 grid points."
            )

        canon_wavelength = self._normalize_wavelength_dict(wavelength)
        wave_range, flag_resample, method, new_wave = self._valid_wavelength(canon_wavelength)

        wave_vals = self.grid.wave
        if new_wave is not None:
            # Bracket new_wave with 1 extra source pixel on each side for full bin-edge coverage
            lo_idx = max(0, int(np.searchsorted(wave_vals, new_wave[0], side="right")) - 1)
            hi_idx = min(len(wave_vals) - 1, int(np.searchsorted(wave_vals, new_wave[-1], side="left")))
            lo_idx = max(0, lo_idx - 1)
            hi_idx = min(len(wave_vals) - 1, hi_idx + 1)
            wave_keep_idx = np.arange(lo_idx, hi_idx + 1)
        else:
            wave_mask = (wave_vals >= wave_range[0]) & (wave_vals <= wave_range[1])
            wave_keep_idx = np.where(wave_mask)[0]
            if wave_keep_idx.size == 0:
                raise WavelengthOutOfBoundsError(
                    f"Requested wavelength range {wave_range} does not overlap "
                    f"parent grid coverage [{float(wave_vals[0]):g}, {float(wave_vals[-1]):g}]."
                )

        # 2. Compute deterministic cache key from resolved selection & canonical wavelength
        if cache_dir is None:
            active_cache_dir = Path(config.cache_PATH).expanduser()
        else:
            active_cache_dir = Path(cache_dir).expanduser()

        resolved_select = {
            k: [float(v) for v in sorted(select_values[k])]
            for k in sorted(select_values.keys())
        }
        parent_fingerprint = self._parent_fingerprint()
        cache_hash = self._generate_cache_key(resolved_select, canon_wavelength, parent_fingerprint)
        parent_id = self.grid.metadata.get('id')
        derived_model_id = f"{parent_id}_derived_{cache_hash}"
        cache_filename = f"{derived_model_id}.h5"
        cache_filepath = active_cache_dir / cache_filename

        reg = _get_registry()
        if alias:
            if reg.exists(alias) and not overwrite:
                raise AliasAlreadyExistsError(
                    f"Alias '{alias}' already exists in registry. Pass overwrite=True to overwrite."
                )

        if cache_filepath.exists() and not overwrite:
            logger.info(f"Cache hit! Loading derived grid from {cache_filepath}")
            derived_model = self.__class__.load(cache_filepath, lazy=lazy)
            if not reg.exists(derived_model_id):
                reg.add_derived(
                    model_id=derived_model_id,
                    parent_id=parent_id,
                    filename=cache_filename,
                )
                reg.save()
            if alias:
                if reg.exists(alias):
                    reg.update(alias, {"target": derived_model_id})
                else:
                    reg.add_alias(alias, derived_model_id)
                reg.save()
            return derived_model

        active_cache_dir.mkdir(parents=True, exist_ok=True)

        # 3. Slice flux tensor, valid mask, and grid parameters
        global_indices = slice_indices + [wave_keep_idx]
        mask_slice_tuple = tuple(slice_indices)

        bounding_box_slices = []
        local_indices = []

        for idx_array in global_indices:
            min_idx, max_idx = int(np.min(idx_array)), int(np.max(idx_array))
            bounding_box_slices.append(slice(min_idx, max_idx + 1))
            local_indices.append(idx_array - min_idx)

        bounding_box_slices = tuple(bounding_box_slices)

        sub_flux_tensor = self.grid.flux_tensor[bounding_box_slices]
        cropped_flux = sub_flux_tensor[np.ix_(*local_indices)]

        cropped_mask = self.grid.valid_mask[np.ix_(*mask_slice_tuple)]
        cropped_wave = wave_vals[wave_keep_idx]
        grid_pars = self.grid.grid_parameters
        cropped_grid_pars = {
            param: grid_pars[param][np.ix_(*mask_slice_tuple)]
            for param in grid_pars
            if param not in singleton_axes
        }

        if squeeze_axis_positions:
            sq = tuple(squeeze_axis_positions)
            cropped_flux = np.squeeze(cropped_flux, axis=sq)
            cropped_mask = np.squeeze(cropped_mask, axis=sq)
            cropped_grid_pars = {
                param: np.squeeze(arr, axis=sq)
                for param, arr in cropped_grid_pars.items()
            }

        # 4. Optional flux-conserving resampling (pure NumPy, zero external deps)
        if new_wave is not None:
            nflux_tensor = np.full(cropped_mask.shape + (len(new_wave),), np.nan, dtype=cropped_flux.dtype)
            iterator = np.ndindex(cropped_mask.shape)
            if progress:
                iterator = tqdm(
                    iterator,
                    total=cropped_mask.size,
                    desc="Resampling spectra"
                )
            for idx in iterator:
                if cropped_mask[idx]:
                    flux64 = 10.0 ** cropped_flux[idx].astype(np.float64)
                    nflux64 = resample_spectrum(cropped_wave, flux64, new_wave)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lognflux = np.where(
                            np.isfinite(nflux64) & (nflux64 > 0),
                            np.log10(nflux64),
                            np.nan,
                        )
                    nflux_tensor[idx] = lognflux.astype(cropped_flux.dtype)
            cropped_mask = cropped_mask & np.all(np.isfinite(nflux_tensor), axis=-1)
        else:
            nflux_tensor = cropped_flux

        # 5. Update metadata accurately (deep copy so parent metadata is never mutated)
        final_wave = cropped_wave if new_wave is None else new_wave
        new_metadata = copy.deepcopy(self.grid.metadata)
        new_metadata['id'] = derived_model_id
        new_metadata['is_derived'] = True
        new_metadata['parent'] = parent_id
        new_metadata['grid_hash'] = cache_hash
        if new_wave is not None:
            new_metadata['wave_sampling'] = method
        new_metadata['wave_range'] = [float(final_wave[0]), float(final_wave[-1])]
        new_metadata['axes_range'] = {
            name: [float(new_axes[name][0]), float(new_axes[name][-1])]
            for name in kept_axis_names
        }
        new_metadata['n_nodes'] = int(cropped_mask.size)
        new_metadata['n_valid'] = int(np.count_nonzero(cropped_mask))
        if singleton_axes:
            fixed = dict(new_metadata.get('fixed_parameters') or {})
            fixed.update(singleton_axes)
            new_metadata['fixed_parameters'] = fixed
        new_metadata['derived_from'] = {
            'parent': parent_id,
            'selection': resolved_select,
            'wavelength': _json_safe(canon_wavelength),
        }

        # 实例化新的底层网格
        new_grid = SpecGrid(
            wave=final_wave,
            axes=new_axes,
            axis_names=tuple(kept_axis_names),
            flux_tensor=nflux_tensor,
            valid_mask=cropped_mask,
            grid_parameters=cropped_grid_pars,
            metadata=new_metadata
        )

        new_model = self.__class__(new_grid)

        logger.info(f"Caching derived grid to {cache_filepath}")
        new_model.grid.to_hdf5(cache_filepath)

        if not reg.exists(derived_model_id):
            reg.add_derived(
                model_id=derived_model_id,
                parent_id=parent_id,
                filename=cache_filename,
            )
        else:
            # 应对 overwrite=True 强行覆盖的情况，确保状态为 available
            reg.update(derived_model_id, {"status": "available"})

        if alias:
            if reg.exists(alias):
                reg.update(alias, {"target": derived_model_id})
            else:
                reg.add_alias(alias, derived_model_id)

        reg.save()

        return new_model

    def _parent_fingerprint(self) -> str:
        """A stable fingerprint of the parent grid content.

        ``grid_hash`` is written by grid-building tools.  Older grids do not
        have it, so fall back to a cheap structural fingerprint.  The file
        mtime is included by callers that know the path (see ``load``).
        """
        meta = self.grid.metadata
        if meta.get('grid_hash'):
            return str(meta['grid_hash'])
        parts = [
            str(meta.get('id', '')),
            str(self.grid.shape),
            str(self.grid.n_wave),
            str(meta.get('creation_date', '')),
        ]
        return hashlib.md5('|'.join(parts).encode('utf-8')).hexdigest()

    @classmethod
    def from_download(cls, source, save_dir=None, **kwargs):
        """Download, build, and wrap a spectral grid in a :class:`SpecModel`."""
        return cls(SpecGrid.from_download(source, save_dir=save_dir, **kwargs))

    @classmethod
    def from_archive(cls, archive, save_dir=None, **kwargs):
        """Backward-compatible wrapper forwarding to :meth:`from_download`."""
        return cls(SpecGrid.from_archive(archive, save_dir=save_dir, **kwargs))

    def get_flux(self, **kwargs):
        if self.grid._h5_file is not None and self.grid._h5_pid != os.getpid():
            raise RuntimeError(
                "Cannot read a lazy-loaded SpecModel across forked worker processes "
                "(HDF5 handles are not fork-safe). Load with lazy=False or call "
                "model.load_into_memory() before creating the multiprocessing Pool."
            )

        missing_params = set(self.grid.axis_names) - set(kwargs.keys())
        if missing_params:
            raise ValueError(
                f"Missing required grid parameters: {list(missing_params)}. "
                f"Required parameters for this model are: {list(self.grid.axis_names)}"
            )
            
        interp_point = []
        bounding_slices = []
        interp_axes = []
        
        for param in self.grid.axis_names:
            val = float(kwargs[param])
            axis_arr = self.grid.axes[param]
            min_val, max_val = float(axis_arr[0]), float(axis_arr[-1])
            
            if val < min_val or val > max_val:
                raise ValueError(
                    f"Parameter '{param}'={val} is outside of the grid range [{min_val}, {max_val}]."
                )

            # 定位当前参数所在区间；若精确命中网格节点则降维直取，避免邻近 NaN 洞污染并减少 I/O
            idx = int(np.searchsorted(axis_arr, val, side='left'))
            hit_idx = None
            if idx < len(axis_arr):
                v_hi = float(axis_arr[idx])
                if abs(val - v_hi) <= 1e-9 * max(1.0, abs(v_hi)):
                    hit_idx = idx
            if hit_idx is None and idx > 0:
                v_lo = float(axis_arr[idx - 1])
                if abs(val - v_lo) <= 1e-9 * max(1.0, abs(v_lo)):
                    hit_idx = idx - 1

            if hit_idx is not None:
                bounding_slices.append(hit_idx)
            else:
                idx_left = int(np.clip(idx - 1, 0, len(axis_arr) - 2))
                bounding_slices.append(slice(idx_left, idx_left + 2))
                interp_axes.append(axis_arr[idx_left:idx_left + 2])
                interp_point.append(val)
        
        bounding_slices.append(slice(None))
        
        local_flux_tensor = self.grid.flux_tensor[tuple(bounding_slices)]

        if not interp_axes:
            interpolated_flux = np.asarray(local_flux_tensor)
        else:
            local_interpolator = RegularGridInterpolator(
                tuple(interp_axes), 
                local_flux_tensor, 
                method='linear', 
                bounds_error=True, 
                fill_value=np.nan
            )
            interpolated_flux = local_interpolator([interp_point])[0]

        if np.any(np.isnan(interpolated_flux)):
            raise ValueError(
                f"The requested parameters {kwargs} fall into a physical hole (invalid model region) in the grid."
            )

        return 10**interpolated_flux

    @property
    def is_lazy(self) -> bool:
        """True if the underlying grid is still backed by an open/lazy HDF5 dataset."""
        return self.grid.is_lazy

    def load_into_memory(self) -> "SpecModel":
        """Materialize a lazy-loaded grid into RAM and close its HDF5 handle."""
        self.grid.load_into_memory()
        return self

    def close(self):
        """Close the underlying HDF5 file handle if the grid was lazy-loaded."""
        self.grid.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def metadata(self):
        return self.grid.metadata

    @property
    def wave(self):
        return self.grid.wave

    @property
    def flux_units(self) -> str:
        return self.grid.flux_units

    @property
    def wavelength_units(self) -> str:
        return self.grid.wavelength_units

    @property
    def wave_frame(self) -> str:
        return self.grid.wave_frame

    @property
    def wave_air_threshold_aa(self) -> float | None:
        return self.grid.wave_air_threshold_aa

    @property
    def wave_vacuum(self) -> np.ndarray:
        """Wavelength array unified to vacuum Angstroms per ``wave_frame``."""
        return self.grid.wave_vacuum
