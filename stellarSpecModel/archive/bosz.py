"""BOSZ 2024 synthetic stellar spectra (MAST HLSP).

Data are distributed as a static Apache tree.  Each ``(resolution, [M/H])``
directory has an official ``bulkdl.sh`` script that enumerates every real file
(the grid has ~8.5% holes, and the ``mp``/``ms`` atmosphere prefix depends on
log g, so constructing file names by hand is not reliable).
"""

from __future__ import annotations

import gzip
import re
from typing import Iterator

import numpy as np

from ..excepts import DiscoveryError, ParseError
from .base import ArchiveAdapter, ArchiveSpec, AxisSpec, Manifest, RawSpectrum, RemoteFile, Selection

_NAME_RE = re.compile(
    r'^bosz2024_(mp|ms|ap)_t(\d{4,5})_g([+-]\d\.\d)_m([+-]\d\.\d\d)'
    r'_a([+-]\d\.\d\d)_c([+-]\d\.\d\d)_v(\d)_r(\d+|orig)_(resam|noresam|lineid)\.txt\.gz$'
)
_CURL_RE = re.compile(r'--output "([^"]+)" "([^"]+)"')

_BASE = 'https://archive.stsci.edu/hlsps/bosz/bosz2024'
_METALS = [round(-2.50 + 0.25 * i, 2) for i in range(14)]  # -2.50 ... +0.75

#: approximate gzip size per spectrum, used for the pre-download estimate
_RES_SIZE = {
    'R500': 44_136,
    'R1000': 83_921,
    'R2000': 160_000,
    'R5000': 588_000,
    'R10000': 1_200_000,
    'R20000': 2_300_000,
    'R50000': 2_942_176,
    'rorig': 24_823_981,
}


def _format_metal(value: float) -> str:
    return f"m{value:+.2f}"


def _prefer_marcs(files: list[RemoteFile]) -> list[RemoteFile]:
    """In the 7500-8000 K overlap BOSZ publishes both MARCS and ATLAS9.

    Keep one spectrum per parameter combination, preferring MARCS (which is
    the atmosphere used below 7500 K).  Without this the grid would contain
    duplicate parameter nodes.
    """
    rank = {'mp': 0, 'ms': 0, 'ap': 1}
    best: dict[tuple, RemoteFile] = {}
    for remote in files:
        key = tuple(round(remote.params[name], 6)
                    for name in ('teff', 'logg', 'feh', 'alpha', 'carbon', 'vmicro'))
        atmosphere = remote.attrs.get('atmosphere', 'ap')
        if key not in best or rank.get(atmosphere, 9) < rank.get(best[key].attrs.get('atmosphere', 'ap'), 9):
            best[key] = remote
    return list(best.values())


def _metal_dirs(low: float, high: float) -> list[str]:
    return [_format_metal(v) for v in _METALS if low - 1e-6 <= v <= high + 1e-6]


class BOSZ2024Adapter(ArchiveAdapter):
    spec = ArchiveSpec(
        name='bosz2024',
        display_name='BOSZ 2024 synthetic stellar spectra (MAST HLSP)',
        homepage='https://archive.stsci.edu/hlsp/bosz',
        release='2024',
        doi='10.17909/T95G68',
        license='CC BY 4.0',
        citations=(
            'Mészáros et al. 2024, A&A 688, A197',
            'Bohlin et al. 2017, AJ 153, 234',
        ),
        axes={
            'teff': AxisSpec('teff', 'K', 'TEFF', ('temperature',)),
            'logg': AxisSpec('logg', 'dex', 'LOGG'),
            'feh': AxisSpec('feh', 'dex', 'M_H', ('metallicity', 'm_h')),
        },
        fixed_axes={'alpha': 0.0, 'carbon': 0.0, 'vmicro': 2.0},
        resolutions={
            'R500': 'r500', 'R1000': 'r1000', 'R2000': 'r2000',
            'R5000': 'r5000', 'R10000': 'r10000', 'R20000': 'r20000',
            'R50000': 'r50000', 'rorig': 'rorig',
        },
        default_resolution='R500',
        coverage=(500.0, 320000.0),
        wave_medium='mixed',
        abundance_scale='[M/H] (all metals, solar-scaled)',
        description=(
            'LTE spectra computed with Synspec, 2800-16000 K, log g -0.5..5.5, '
            '[M/H] -2.5..0.75, [alpha/M] and [C/M] on a 0.25 dex grid.'
        ),
        notes='Grid has ~8.5% missing MARCS models; holes are represented as NaN nodes.',
    )
    help_text = (
        "BOSZ 2024 (MAST). Recommended first archive: small files at R500, "
        "official bulk script for discovery, CC BY 4.0."
    )

    def __init__(self):
        self._wave_cache: dict[str, np.ndarray] = {}

    def default_resample(self, selection):
        if selection.resolution == 'rorig':
            # The original-resolution sampling varies from spectrum to spectrum;
            # use a canonical log grid instead of the first file's grid.
            return {'method': 'log', 'step': 1e-4}
        return None

    def parameter_space(self) -> dict:
        return {
            'teff': {'min': 2800, 'max': 16000,
                     'note': '2800-4000 step 100 K; 4250-12000 step 250 K; 12500-16000 step 500 K'},
            'logg': {'min': -0.5, 'max': 5.5, 'step': 0.5,
                     'note': 'Teff-dependent lower limit'},
            'feh': {'values': list(_METALS), 'note': '[M/H], all metals'},
            'alpha': {'values': [-0.25, 0.0, 0.25, 0.5]},
            'carbon': {'values': [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5]},
            'vmicro': {'values': [0.0, 1.0, 2.0, 4.0]},
            'resolution': {'values': list(self.spec.resolutions)},
        }

    # ------------------------------------------------------------------
    def discover(self, selection: Selection, cache, fetcher) -> Manifest:
        res = self.spec.resolutions[selection.resolution]
        low, high = selection.ranges.get('feh', (-2.5, 0.75))
        metals = _metal_dirs(low, high)
        if not metals:
            raise DiscoveryError(
                f"[M/H] range [{low}, {high}] does not overlap the BOSZ grid "
                f"[{min(_METALS)}, {max(_METALS)}]"
            )

        files: list[RemoteFile] = []
        sources: list[str] = []
        for metal in metals:
            url = f"{_BASE}/download_scripts/hlsp_bosz_bosz2024_sim_{res}_{metal}_v1_bulkdl.sh"
            text = cache.get_text(url, fetcher)
            if text is None:
                raise DiscoveryError(f"BOSZ bulk script not found: {url}")
            sources.append(url)
            for relative, file_url in _CURL_RE.findall(text):
                parsed = self._parse_name(relative)
                if parsed is None:
                    continue
                params, attrs = parsed
                if not selection.matches(params):
                    continue
                files.append(RemoteFile(
                    key=relative,
                    url=file_url,
                    params=params,
                    resolution=selection.resolution,
                    attrs=attrs,
                ))

        if not files:
            raise DiscoveryError(
                "no BOSZ spectra match the requested selection; "
                "try widening teff/logg/metallicity or changing alpha/carbon/vmicro"
            )
        files = _prefer_marcs(files)
        files.sort(key=lambda f: f.key)
        return Manifest.create(self.spec.name, self.spec.release, files, sources)

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_name(relative: str):
        name = relative.rsplit('/', 1)[-1]
        match = _NAME_RE.match(name)
        if match is None:
            return None
        atmos, teff, logg, metal, alpha, carbon, vmicro, insbroad, product = match.groups()
        if product == 'lineid':
            return None
        params = {
            'teff': float(teff),
            'logg': float(logg),
            'feh': float(metal),
            'alpha': float(alpha),
            'carbon': float(carbon),
            'vmicro': float(vmicro),
        }
        attrs = {
            'atmosphere': atmos,
            'product': product,
            'insbroad': insbroad,
        }
        return params, attrs

    # ------------------------------------------------------------------
    def estimate_file_size(self, remote: RemoteFile) -> int | None:
        return _RES_SIZE.get(remote.resolution)

    # ------------------------------------------------------------------
    def wave_grid_url(self, resolution: str) -> str:
        return f"{_BASE}/wavelength_grids/bosz2024_wave_{self.spec.resolutions[resolution]}.txt"

    def common_wave(self, selection: Selection, cache, fetcher) -> np.ndarray:
        res = selection.resolution
        if res in ('rorig',):
            return None
        if res not in self._wave_cache:
            url = self.wave_grid_url(res)
            text = cache.get_text(url, fetcher)
            if text is None:
                raise DiscoveryError(f"BOSZ wavelength grid not found: {url}")
            wave = np.loadtxt(text.splitlines())
            self._wave_cache[res] = np.asarray(wave, dtype=np.float64)
        return self._wave_cache[res]

    # ------------------------------------------------------------------
    def read(self, remote: RemoteFile, path, *, cache=None, fetcher=None,
             selection: Selection | None = None) -> Iterator[RawSpectrum]:
        product = remote.attrs.get('product', 'resam')
        try:
            if product == 'resam':
                wave = self.common_wave(
                    Selection(ranges={}, fixed={}, resolution=remote.resolution),
                    cache, fetcher,
                )
                with gzip.open(path, 'rt') as handle:
                    data = np.loadtxt(handle)
                if data.ndim != 2 or data.shape[1] < 2:
                    raise ParseError(f"unexpected BOSZ column count in {path}")
                eddington = data[:, 0]
                flux = 4.0 * np.pi * eddington
                if data.shape[0] != wave.size:
                    raise ParseError(
                        f"{path}: {data.shape[0]} rows but wavelength grid has {wave.size}"
                    )
            else:
                with gzip.open(path, 'rt') as handle:
                    data = np.loadtxt(handle)
                if data.ndim != 2 or data.shape[1] < 3:
                    raise ParseError(f"unexpected BOSZ rorig column count in {path}")
                wave = data[:, 0]
                flux = 4.0 * np.pi * data[:, 1]
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"failed to parse BOSZ spectrum {path}: {exc}") from exc

        yield RawSpectrum(
            wave=np.asarray(wave, dtype=np.float64),
            flux=np.asarray(flux, dtype=np.float64),
            params=dict(remote.params),
            flux_kind='surface',
            wave_medium='mixed',
            meta={'archive': self.spec.name, **dict(remote.attrs)},
        )
