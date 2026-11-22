"""PHOENIX-ACES-AGSS-COND-2011 (Husser et al. 2013), hosted by Göttingen/GWDG.

The data live on a static FTP-over-HTTPS tree.  Every model file contains only
the flux array; the wavelength grid is a single shared FITS file.  The SVO
theoretical-spectra service does *not* host this grid (it hosts the Allard
BT-Settl/BT-NextGen family instead).
"""

from __future__ import annotations

import io
import re
import urllib.parse
from typing import Iterator

import numpy as np

from ..excepts import DiscoveryError, ParseError, SelectionError
from .base import ArchiveAdapter, ArchiveSpec, AxisSpec, Manifest, RawSpectrum, RemoteFile, Selection

_ROOT = 'https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS'
_GRID = 'PHOENIX-ACES-AGSS-COND-2011'
_BASE = f'{_ROOT}/{_GRID}'
_WAVE_URL = f'{_ROOT}/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'
_FILE_SIZE = 6_287_040

_NAME_RE = re.compile(
    r'^(n?lte)(\d{5})-([0-9.]+)-([+-]?[0-9.]+)\.PHOENIX-ACES-AGSS-COND-2011-HiRes\.fits$'
)
_HREF_RE = re.compile(r'href="([^"]+HiRes\.fits)"')

_Z_DIRS = {
    -4.0: 'Z-4.0', -3.0: 'Z-3.0', -2.0: 'Z-2.0', -1.5: 'Z-1.5', -1.0: 'Z-1.0',
    -0.5: 'Z-0.5', 0.0: 'Z-0.0', 0.5: 'Z+0.5', 1.0: 'Z+1.0',
}
_ALPHAS = [round(-0.2 + 0.2 * i, 2) for i in range(8)]  # -0.2 ... +1.2


def _prefer_lte(files: list[RemoteFile]) -> list[RemoteFile]:
    best: dict[tuple, RemoteFile] = {}
    for remote in files:
        key = tuple(round(remote.params[name], 6) for name in ('teff', 'logg', 'feh', 'alpha'))
        prefix = remote.attrs.get('prefix', 'lte')
        if key not in best or (prefix == 'lte' and best[key].attrs.get('prefix') != 'lte'):
            best[key] = remote
    return list(best.values())


def _alpha_dir(alpha: float) -> str:
    return f"Alpha={alpha:+.2f}"


class PhoenixAdapter(ArchiveAdapter):
    spec = ArchiveSpec(
        name='phoenix',
        display_name='PHOENIX-ACES-AGSS-COND-2011 (Göttingen)',
        homepage='https://phoenix.astro.physik.uni-goettingen.de/',
        release='2011',
        doi=None,
        license='No explicit licence; cite Husser et al. 2013',
        citations=('Husser et al. 2013, A&A 553, A6',),
        axes={
            'teff': AxisSpec('teff', 'K', 'Teff'),
            'logg': AxisSpec('logg', 'dex', 'logg'),
            'feh': AxisSpec('feh', 'dex', '[Fe/H]', ('metallicity', 'm_h')),
        },
        fixed_axes={'alpha': 0.0},
        resolutions={'HiRes': 'HiRes'},
        default_resolution='HiRes',
        coverage=(500.0, 55000.0),
        wave_medium='vacuum',
        abundance_scale='[Fe/H]',
        default_resample={'method': 'log', 'step': 1e-4},
        description=(
            'PHOENIX-ACES LTE spectra, 2300-12000 K, log g 0-6, '
            '[Fe/H] -4..+1, with an [alpha/M] sub-grid for -3<=[Fe/H]<=0.'
        ),
        notes='Native sampling is ~1.57M points; default preprocessing rebins to dln=1e-4.',
    )
    help_text = (
        "PHOENIX-ACES (Göttingen/GWDG). Static tree, 6.3 MB per model, "
        "shared wavelength FITS. Native range 500-55000 A."
    )

    def __init__(self):
        self._wave_cache: np.ndarray | None = None

    def parameter_space(self) -> dict:
        return {
            'teff': {'min': 2300, 'max': 12000,
                     'note': '2300-7000 step 100 K; 7200-12000 step 200 K'},
            'logg': {'min': 0.0, 'max': 6.0, 'step': 0.5},
            'feh': {'values': sorted(_Z_DIRS)},
            'alpha': {'values': list(_ALPHAS),
                      'note': 'only for -3 <= [Fe/H] <= 0 and 3500-8000 K'},
            'resolution': {'values': ['HiRes']},
        }

    # ------------------------------------------------------------------
    def normalize_selection(self, ranges, fixed, resolution) -> Selection:
        selection = super().normalize_selection(ranges, fixed, resolution)
        alpha = selection.fixed.get('alpha', 0.0)
        if abs(alpha) > 1e-9 and not any(abs(alpha - a) < 1e-6 for a in _ALPHAS):
            raise SelectionError(
                f"alpha={alpha} is not available for PHOENIX; choose one of {_ALPHAS}"
            )
        return selection

    # ------------------------------------------------------------------
    def discover(self, selection: Selection, cache, fetcher) -> Manifest:
        low, high = selection.ranges.get('feh', (-4.0, 1.0))
        zdirs = [name for value, name in _Z_DIRS.items() if low - 1e-6 <= value <= high + 1e-6]
        if not zdirs:
            raise DiscoveryError(
                f"[Fe/H] range [{low}, {high}] does not overlap PHOENIX "
                f"[{min(_Z_DIRS)}, {max(_Z_DIRS)}]"
            )

        alpha = float(selection.fixed.get('alpha', 0.0))
        files: list[RemoteFile] = []
        sources: list[str] = []

        for zdir in zdirs:
            relative = zdir if abs(alpha) < 1e-9 else f"{zdir}.{_alpha_dir(alpha)}"
            url = f"{_BASE}/{urllib.parse.quote(relative, safe='')}/"
            html = cache.get_text(url, fetcher, allow_404=True)
            if html is None:
                continue  # sub-grid not available for this [Fe/H]/alpha combination
            sources.append(url)
            for name in _HREF_RE.findall(html):
                match = _NAME_RE.match(name)
                if match is None:
                    continue
                prefix, teff, logg, feh = match.groups()
                params = {
                    'teff': float(teff),
                    'logg': float(logg),
                    'feh': float(feh),
                    'alpha': alpha,
                }
                if not selection.matches(params):
                    continue
                files.append(RemoteFile(
                    key=f"{relative}/{name}",
                    url=f"{_BASE}/{urllib.parse.quote(relative, safe='')}/{name}",
                    params=params,
                    resolution='HiRes',
                    size=_FILE_SIZE,
                    attrs={'subgrid': relative, 'prefix': prefix},
                ))

        files = _prefer_lte(files)
        if not files:
            raise DiscoveryError(
                "no PHOENIX spectra match the requested selection; "
                "note that the [alpha/M] sub-grid only covers -3<=[Fe/H]<=0 and 3500-8000 K"
            )
        files.sort(key=lambda f: f.key)
        return Manifest.create(self.spec.name, self.spec.release, files, sources)

    # ------------------------------------------------------------------
    def estimate_file_size(self, remote: RemoteFile) -> int | None:
        return remote.size or _FILE_SIZE

    # ------------------------------------------------------------------
    def _load_wave(self, cache, fetcher) -> np.ndarray:
        if self._wave_cache is not None:
            return self._wave_cache
        if cache is None or fetcher is None:
            raise ParseError("PHOENIX spectra need the shared wavelength grid")
        payload = cache.get_meta(_WAVE_URL, fetcher)
        if payload is None:
            raise DiscoveryError(f"PHOENIX wavelength grid not found: {_WAVE_URL}")
        from astropy.io import fits
        with fits.open(io.BytesIO(payload)) as hdul:
            wave = np.asarray(hdul[0].data, dtype=np.float64)
        if wave.ndim != 1 or wave.size < 2:
            raise ParseError("unexpected PHOENIX wavelength grid shape")
        self._wave_cache = wave
        return wave

    def common_wave(self, selection: Selection, cache, fetcher) -> np.ndarray:
        return self._load_wave(cache, fetcher)

    # ------------------------------------------------------------------
    def read(self, remote: RemoteFile, path, *, cache=None, fetcher=None,
             selection: Selection | None = None) -> Iterator[RawSpectrum]:
        try:
            from astropy.io import fits
            with fits.open(path, memmap=True) as hdul:
                flux = np.asarray(hdul[0].data, dtype=np.float64)
                bunit = str(hdul[0].header.get('BUNIT', '')).strip()
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"failed to read PHOENIX FITS {path}: {exc}") from exc

        wave = self._load_wave(cache, fetcher)
        if flux.size != wave.size:
            raise ParseError(
                f"{path}: flux has {flux.size} samples but wavelength grid has {wave.size}"
            )
        # BUNIT='erg/s/cm^2/cm' == erg/s/cm^2/Angstrom (1 cm == 1e8 A)
        yield RawSpectrum(
            wave=wave,
            flux=flux,
            params=dict(remote.params),
            flux_kind='surface',
            wave_medium='vacuum',
            meta={'archive': self.spec.name, 'bunit': bunit},
        )
