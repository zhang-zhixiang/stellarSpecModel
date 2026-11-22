"""BT-Settl / BT-NextGen family from the SVO theoretical spectra service.

SVO exposes one IVOA SSAP catalogue per model collection (one row per
spectrum).  There is no server-side parameter filtering and no bulk download:
the workflow is ``GET ssap.php?REQUEST=gettables&model=...`` once, filter the
rows locally, then fetch each spectrum by its opaque ``fid``.
"""

from __future__ import annotations

import io
import re
from typing import Iterator

import numpy as np

from ..excepts import DiscoveryError, ParseError, SelectionError
from .base import ArchiveAdapter, ArchiveSpec, AxisSpec, Manifest, RawSpectrum, RemoteFile, Selection

_SSAP = 'https://svo2.cab.inta-csic.es/theory/newov2/ssap.php'
#: ASCII files are ~12.8 MB for bt-settl (387k rows), larger for cifist.
_EST_SIZE = 13_000_000
_CIFIST_SIZE = 43_000_000

_MODELS = {
    'bt-settl-cifist': 'BT-Settl (CIFIST2011-2015, solar abundances)',
    'bt-settl': 'BT-Settl (SVO merged grid; filtered to Teff<=7000 K)',
    'bt-settl-agss': 'BT-Settl (AGSS2009 abundances)',
}
_FID_RE = re.compile(r'[?&]fid=(\d+)')


class BTSettlAdapter(ArchiveAdapter):
    spec = ArchiveSpec(
        name='btsettl',
        display_name='BT-Settl (SVO theoretical spectra)',
        homepage='https://svo2.cab.inta-csic.es/theory/newov2/index.php?models=bt-settl',
        release='SVO-2026-11',
        doi=None,
        license='No explicit licence; cite Allard et al. and acknowledge SVO',
        citations=(
            'Allard et al. 2012, RSPTA 370, 2765',
            'Allard et al. 2013, MSAIS 24, 128',
            'Baraffe et al. 2015, A&A 577, A42',
        ),
        axes={
            'teff': AxisSpec('teff', 'K', 'teff'),
            'logg': AxisSpec('logg', 'dex', 'logg'),
            'feh': AxisSpec('feh', 'dex', 'meta', ('metallicity', 'm_h')),
        },
        fixed_axes={'alpha': 0.0},
        resolutions=_MODELS,
        default_resolution='bt-settl-cifist',
        coverage=(100.0, 300000.0),
        wave_medium='air',
        abundance_scale='[M/H]',
        default_resample={'method': 'log', 'step': 2e-4},
        description=(
            'BT-Settl synthetic spectra (Allard et al.), 1200-7000 K, '
            'log g 2.5-5.5, solar [M/H] for the CIFIST flavour.'
        ),
        notes='SVO offers ASCII/VOTable only; one spectrum is ~13-43 MB.',
    )
    help_text = (
        "BT-Settl (SVO). Two-step SSAP access; large per-spectrum files. "
        "Default flavour bt-settl-cifist (446 spectra, [M/H]=0)."
    )

    def parameter_space(self) -> dict:
        return {
            'teff': {'min': 1200, 'max': 7000,
                     'note': 'cifist: 1200-7000 step 100 K; bt-settl reaches 70,000 K but >7000 K is filtered out'},
            'logg': {'min': 2.5, 'max': 5.5, 'step': 0.5},
            'feh': {'values': [0.0], 'note': 'cifist only; bt-settl has -4.0..+0.5'},
            'alpha': {'values': [0.0]},
            'resolution': {'values': list(_MODELS)},
        }

    def normalize_selection(self, ranges, fixed, resolution) -> Selection:
        selection = super().normalize_selection(ranges, fixed, resolution)
        if selection.resolution == 'bt-settl-cifist':
            low, high = selection.ranges.get('feh', (0.0, 0.0))
            if low > 0 or high < 0:
                raise SelectionError(
                    "bt-settl-cifist only provides [M/H]=0.0; "
                    "use resolution='bt-settl' for a wider metallicity range"
                )
        return selection

    # ------------------------------------------------------------------
    def _listing_url(self, model: str) -> str:
        return f"{_SSAP}?REQUEST=gettables&model={model}"

    def discover(self, selection: Selection, cache, fetcher) -> Manifest:
        model = selection.resolution
        payload = cache.get_meta(self._listing_url(model), fetcher)
        if payload is None:
            raise DiscoveryError(f"SVO SSAP listing not found for model {model!r}")

        try:
            from astropy.io.votable import parse_single_table
            table = parse_single_table(io.BytesIO(payload), verify='ignore')
            rows = table.array
        except Exception as exc:  # noqa: BLE001
            raise DiscoveryError(f"failed to parse SVO VOTable for {model}: {exc}") from exc

        files: list[RemoteFile] = []
        skipped_hot = 0
        for row in rows:
            params = {
                'teff': float(row['teff']),
                'logg': float(row['logg']),
                'feh': float(row['meta']),
                'alpha': float(row['alpha']),
            }
            if model == 'bt-settl' and params['teff'] > 7000.0:
                # The SVO 'bt-settl' collection merges hot SEDs that are not
                # part of the published Allard grid.
                skipped_hot += 1
                continue
            if not selection.matches(params):
                continue
            reference = str(row['Access.Reference'])
            match = _FID_RE.search(reference)
            if match is None:
                continue
            fid = match.group(1)
            url = f"{_SSAP}?model={model}&fid={fid}&format=ascii"
            files.append(RemoteFile(
                key=f"{model}/{fid}",
                url=url,
                params=params,
                resolution=model,
                size=None,
                attrs={'model': model, 'fid': fid,
                       'svo_title': str(row['DataID.Title'])},
            ))

        if skipped_hot:
            import logging
            logging.getLogger(__name__).info(
                "bt-settl: skipped %d spectra with Teff>7000 K (outside the published grid)",
                skipped_hot,
            )

        if not files:
            raise DiscoveryError(
                "no BT-Settl spectra match the requested selection; "
                "check the model flavour and teff/logg/metallicity ranges"
            )
        files.sort(key=lambda f: (f.params['teff'], f.params['logg'], f.params['feh']))
        return Manifest.create(self.spec.name, self.spec.release, files,
                               (self._listing_url(model),))

    # ------------------------------------------------------------------
    def estimate_file_size(self, remote: RemoteFile) -> int | None:
        if remote.size:
            return remote.size
        return _CIFIST_SIZE if remote.resolution == 'bt-settl-cifist' else _EST_SIZE

    # ------------------------------------------------------------------
    def read(self, remote: RemoteFile, path, *, cache=None, fetcher=None,
             selection: Selection | None = None) -> Iterator[RawSpectrum]:
        try:
            with open(path, 'rt', encoding='utf-8', errors='replace') as handle:
                text = handle.read()
        except OSError as exc:
            raise ParseError(f"cannot read SVO spectrum {path}: {exc}") from exc

        try:
            data = np.loadtxt(io.StringIO(text), comments='#')
        except Exception as exc:  # noqa: BLE001
            raise ParseError(f"failed to parse SVO ASCII spectrum {path}: {exc}") from exc
        if data.ndim != 2 or data.shape[1] < 2:
            raise ParseError(f"unexpected SVO column count in {path}")

        wave = np.asarray(data[:, 0], dtype=np.float64)
        flux = np.asarray(data[:, 1], dtype=np.float64)

        # Drop the extreme-blue padding (repeated 0.000 wavelengths / 1e-98 flux).
        good = np.isfinite(wave) & np.isfinite(flux) & (flux > 0) & (wave > 0)
        if good.any():
            first = int(np.argmax(good))
            last = len(good) - int(np.argmax(good[::-1]))
            wave = wave[first:last]
            flux = flux[first:last]

        yield RawSpectrum(
            wave=wave,
            flux=flux,
            params=dict(remote.params),
            flux_kind='surface',
            wave_medium='air',
            meta={'archive': self.spec.name, **dict(remote.attrs)},
        )
