import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stellarSpecModel.SpecGrid import SpecGrid  # noqa: E402
from stellarSpecModel import config, registry  # noqa: E402


@pytest.fixture
def wave():
    return np.geomspace(3000.0, 10000.0, 64)


@pytest.fixture
def tiny_grid(wave):
    axes = {
        'teff': np.array([3000.0, 4000.0, 5000.0]),
        'logg': np.array([2.0, 4.0]),
        'feh': np.array([-1.0, 0.0]),
    }
    rng = np.random.default_rng(42)
    flux = np.log10(rng.uniform(1.0, 10.0, size=(3, 2, 2, wave.size))).astype(np.float32)
    grid_parameters = {
        'teff': np.broadcast_to(axes['teff'][:, None, None], (3, 2, 2)).copy(),
        'filename': np.full((3, 2, 2), 'a.fits'),
    }
    metadata = {
        'id': 'tiny',
        'kind': 'archive',
        'archive': 'test',
        'flux_scale': 'log10',
        'flux_units': 'erg/s/cm2/AA',
        'flux_kind': 'surface',
        'wave_medium': 'vacuum',
        'wave_sampling': 'log',
        'fixed_parameters': {'alpha': 0.0},
    }
    return SpecGrid(wave, axes, ['teff', 'logg', 'feh'], flux,
                    grid_parameters=grid_parameters, metadata=metadata)


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch):
    user_file = tmp_path / 'user_registry.json'
    default_file = Path(config.default_registry_file)
    reg = registry.ModelRegistry(user_file, default_file if default_file.exists() else None)
    monkeypatch.setattr(registry, '_registry', reg)
    from stellarSpecModel import specmodel
    monkeypatch.setattr(specmodel, 'modelRegistry', reg)
    return reg


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'download_PATH', str(tmp_path / 'download'))
    monkeypatch.setattr(config, 'grid_PATH', str(tmp_path / 'grids'))
    monkeypatch.setattr(config, 'grid_data_dir', str(tmp_path / 'grids'))
    monkeypatch.setattr(config, 'cache_PATH', str(tmp_path / 'cache'))
    return tmp_path


class DummyCache:
    """Duck-typed CacheStore for adapter unit tests."""

    def __init__(self, texts=None, metas=None):
        self.texts = dict(texts or {})
        self.metas = dict(metas or {})

    def get_text(self, url, fetcher, *, allow_404=False, refresh=False):
        value = self.texts.get(url)
        if value is None and allow_404:
            return None
        return value

    def get_meta(self, url, fetcher, *, allow_404=False, refresh=False):
        value = self.metas.get(url)
        if value is None and allow_404:
            return None
        return value


class DummyFetcher:
    def get_bytes(self, url, **kwargs):
        return b''
