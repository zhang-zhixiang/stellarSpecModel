"""APOGEE MARCS synthetic spectral library (SDSS DR17).

The ASPCAP training grid is published as one 4-D FITS cube per
``([alpha/M], [C/M], [N/M], vmicro)`` composition node::

    NAXIS1 = wavelength (15100 A + i*0.05 A)
    NAXIS2 = Teff
    NAXIS3 = log g
    NAXIS4 = [M/H]

Each file is 0.5-0.8 GB and contains ~1300 spectra, so this adapter always
works on a per-composition subset and never mirrors the 59 TB ``speclib`` tree.
"""

from __future__ import annotations

import re
from typing import Iterator

import numpy as np

from ..excepts import DiscoveryError, ParseError, SelectionError
from .base import ArchiveAdapter, ArchiveSpec, AxisSpec, Manifest, RawSpectrum, RemoteFile, Selection

_BASE = 'https://dr17.sdss.org/sas/dr17/apogee/spectro/speclib/synth/synspec/marcs'
_CLASSES = {
    'sgGK': 'giantisotopes/sgGK_200921nlte',
    'sgM': 'giantisotopes/sgM_200921nlte',
    'sdF': 'solarisotopes/sdF_200921lte',
    'sdGK': 'solarisotopes/sdGK_200921lte',
    'sdM': 'solarisotopes/sdM_200921lte',
}
_NAME_RE = re.compile(r'^a([mp])(\d{2})c([mp])(\d{2})n([mp])(\d{2})v([mp])(\d{2})\.fits$')
_HREF_RE = re.compile(r'href="([^"]+\.fits)"')

_ALPHA_VALUES = (-0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0)
_N_VALUES = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
_VMICRO_VALUES = (0.3, 0.6, 1.2, 2.4, 4.8)
_FILE_SIZE = 650_000_000


def _token(value: float) -> str:
    sign = 'p' if value >= 0 else 'm'
    return f"{sign}{int(round(abs(value) * 10)):02d}"


class ApogeeAdapter(ArchiveAdapter):
    spec = ArchiveSpec(
        name='apogee',
        display_name='APOGEE MARCS synthetic library (SDSS DR17)',
        homepage='https://www.sdss.org/dr17/',
        release='DR17',
        doi='10.3847/1538-4365/ac4414',
        license='SDSS acknowledgement + citation (no explicit licence)',
        citations=(
            "Abdurro'uf et al. 2022, ApJS 259, 35 (SDSS DR17)",
            'Gustafsson et al. 2008, A&A 486, 951 (MARCS)',
            'Mészáros et al. 2012, AJ 144, 120 (APOGEE MARCS)',
        ),
        axes={
            'teff': AxisSpec('teff', 'K', 'TEFF'),
            'logg': AxisSpec('logg', 'dex', 'LOGG'),
            'feh': AxisSpec('feh', 'dex', 'M_H', ('metallicity', 'm_h')),
        },
        fixed_axes={'alpha': 0.0, 'carbon': 0.0, 'nitrogen': 0.0, 'vmicro': 2.4},
        resolutions={'auto': 'auto', **{k: k for k in _CLASSES}},
        default_resolution='auto',
        coverage=(15100.0, 17000.0),
        wave_medium='vacuum',
        abundance_scale='[M/H]',
        description=(
            'APOGEE MARCS/Synspec synthetic spectra in the H band '
            '(15100-17000 A, R~22500), 3000-8000 K, log g -0.5..5.5, '
            '[M/H] -2.5..+1.0.'
        ),
        notes=(
            'One FITS cube per composition node; [M/H] is an axis inside the '
            'file. File names encode alpha/carbon/nitrogen/vmicro as a/c/n/v tokens.'
        ),
    )
    help_text = (
        "APOGEE MARCS (SDSS DR17). H-band cubes of ~0.65 GB; one cube yields "
        "~1300 spectra. Prefer a narrow Teff/logg/[M/H] selection."
    )

    def parameter_space(self) -> dict:
        return {
            'teff': {'min': 3000, 'max': 8000, 'note': 'class-dependent (sdF 5500-8000, sgGK 3500-6000, ...)'},
            'logg': {'min': -0.5, 'max': 5.5, 'step': 0.5},
            'feh': {'min': -2.5, 'max': 1.0, 'step': 0.25},
            'alpha': {'values': list(_ALPHA_VALUES)},
            'carbon': {'values': list(_ALPHA_VALUES)},
            'nitrogen': {'values': list(_N_VALUES)},
            'vmicro': {'values': list(_VMICRO_VALUES)},
            'resolution': {'values': list(self.spec.resolutions)},
        }

    def normalize_selection(self, ranges, fixed, resolution) -> Selection:
        selection = super().normalize_selection(ranges, fixed, resolution)
        checks = {
            'alpha': _ALPHA_VALUES,
            'carbon': _ALPHA_VALUES,
            'nitrogen': _N_VALUES,
            'vmicro': _VMICRO_VALUES,
        }
        for name, allowed in checks.items():
            value = selection.fixed.get(name)
            if value is None:
                continue
            if not any(abs(value - a) < 1e-6 for a in allowed):
                raise SelectionError(
                    f"{name}={value} is not available for APOGEE; choose one of {allowed}"
                )
        return selection

    # ------------------------------------------------------------------
    def _resolve_class(self, selection: Selection) -> str:
        if selection.resolution != 'auto':
            return selection.resolution
        teff = selection.ranges.get('teff', (3000.0, 8000.0))
        logg = selection.ranges.get('logg', (-0.5, 5.5))
        if teff[0] <= 4000 and logg[1] <= 3.5:
            return 'sgM'
        if logg[1] <= 4.0:
            return 'sgGK'
        if teff[0] >= 5500:
            return 'sdF'
        if teff[1] <= 4500:
            return 'sdM'
        return 'sdGK'

    def discover(self, selection: Selection, cache, fetcher) -> Manifest:
        stellar_class = self._resolve_class(selection)
        relative = _CLASSES[stellar_class]
        url = f"{_BASE}/{relative}/"
        html = cache.get_text(url, fetcher)
        if html is None:
            raise DiscoveryError(f"APOGEE listing not found: {url}")

        wanted = {
            'alpha': _token(selection.fixed.get('alpha', 0.0)),
            'carbon': _token(selection.fixed.get('carbon', 0.0)),
            'nitrogen': _token(selection.fixed.get('nitrogen', 0.0)),
            'vmicro': _token(selection.fixed.get('vmicro', 2.4)),
        }

        files: list[RemoteFile] = []
        for name in sorted(set(_HREF_RE.findall(html))):
            match = _NAME_RE.match(name)
            if match is None:
                continue
            tokens = {
                'alpha': match.group(1) + match.group(2),
                'carbon': match.group(3) + match.group(4),
                'nitrogen': match.group(5) + match.group(6),
                'vmicro': match.group(7) + match.group(8),
            }
            if any(tokens[k] != wanted[k] for k in wanted):
                continue
            files.append(RemoteFile(
                key=f"{stellar_class}/{name}",
                url=f"{_BASE}/{relative}/{name}",
                params={
                    'alpha': selection.fixed.get('alpha', 0.0),
                    'carbon': selection.fixed.get('carbon', 0.0),
                    'nitrogen': selection.fixed.get('nitrogen', 0.0),
                    'vmicro': selection.fixed.get('vmicro', 2.4),
                },
                resolution=stellar_class,
                size=None,
                attrs={
                    'stellar_class': stellar_class,
                    'selection_teff': f"{selection.ranges.get('teff', (0, 1e9))[0]},"
                                       f"{selection.ranges.get('teff', (0, 1e9))[1]}",
                    'selection_logg': f"{selection.ranges.get('logg', (-1e9, 1e9))[0]},"
                                       f"{selection.ranges.get('logg', (-1e9, 1e9))[1]}",
                    'selection_feh': f"{selection.ranges.get('feh', (-1e9, 1e9))[0]},"
                                      f"{selection.ranges.get('feh', (-1e9, 1e9))[1]}",
                },
            ))

        if not files:
            raise DiscoveryError(
                f"no APOGEE cube for composition "
                f"alpha={selection.fixed.get('alpha')}, carbon={selection.fixed.get('carbon')}, "
                f"nitrogen={selection.fixed.get('nitrogen')}, vmicro={selection.fixed.get('vmicro')}"
            )
        return Manifest.create(self.spec.name, self.spec.release, files, (url,))

    # ------------------------------------------------------------------
    def estimate_file_size(self, remote: RemoteFile) -> int | None:
        return remote.size or _FILE_SIZE

    # ------------------------------------------------------------------
    def read(self, remote: RemoteFile, path, *, cache=None, fetcher=None,
             selection: Selection | None = None) -> Iterator[RawSpectrum]:
        try:
            from astropy.io import fits
        except ImportError as exc:  # pragma: no cover
            raise ParseError("reading APOGEE FITS cubes requires astropy") from exc

        ranges = selection.ranges if selection is not None else {}

        with fits.open(path, memmap=True) as hdul:
            data = hdul[0].data
            header = hdul[0].header
            wave = header['CRVAL1'] + np.arange(header['NAXIS1']) * header['CDELT1']
            teff = header['CRVAL2'] + np.arange(header['NAXIS2']) * header['CDELT2']
            logg = header['CRVAL3'] + np.arange(header['NAXIS3']) * header['CDELT3']
            feh = header['CRVAL4'] + np.arange(header['NAXIS4']) * header['CDELT4']

            for i_m in range(data.shape[0]):
                for i_g in range(data.shape[1]):
                    for i_t in range(data.shape[2]):
                        params = {
                            'teff': float(teff[i_t]),
                            'logg': float(logg[i_g]),
                            'feh': float(feh[i_m]),
                            'alpha': float(remote.params.get('alpha', 0.0)),
                            'carbon': float(remote.params.get('carbon', 0.0)),
                            'nitrogen': float(remote.params.get('nitrogen', 0.0)),
                            'vmicro': float(remote.params.get('vmicro', 2.4)),
                        }
                        if ranges:
                            keep = True
                            for name, (lo, hi) in ranges.items():
                                value = params.get(name)
                                if value is None or value < lo - 1e-6 or value > hi + 1e-6:
                                    keep = False
                                    break
                            if not keep:
                                continue
                        yield RawSpectrum(
                            wave=np.asarray(wave, dtype=np.float64),
                            flux=np.asarray(data[i_m, i_g, i_t], dtype=np.float64),
                            params=params,
                            flux_kind='surface',
                            wave_medium='vacuum',
                            meta={'archive': self.spec.name, **dict(remote.attrs)},
                        )
