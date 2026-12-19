import subprocess
import sys
from pathlib import Path

import pytest

from stellarSpecModel.SpecGrid import SpecGrid

ROOT = Path(__file__).resolve().parents[1]


def test_core_import_is_light():
    code = (
        "import sys; import stellarSpecModel;"
        "from stellarSpecModel import SpecGrid, SpecModel;"
        "from stellarSpecModel.SpecGrid import SpecGrid as LegacyGrid;"
        "print('pyphot' in sys.modules, 'tables' in sys.modules, 'spectool' in sys.modules)"
    )
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'False False False'


def test_legacy_names_are_lazy_attributes():
    import stellarSpecModel
    assert stellarSpecModel.__version__
    assert stellarSpecModel.SpecModel.__name__ == 'SpecModel'
    from stellarSpecModel.SpecGrid import SpecGrid as LegacySpecGrid
    from stellarSpecModel import SpecGrid
    assert SpecGrid is LegacySpecGrid
    assert isinstance(SpecGrid, type)
    assert SpecGrid.__name__ == 'SpecGrid'


def test_specgrid_import_order_never_shadows_class():
    """Both import orders must always resolve stellarSpecModel.SpecGrid to the class."""
    code_legacy_first = (
        "import sys; import stellarSpecModel;"
        "assert 'stellarSpecModel.grid' not in sys.modules;"
        "from stellarSpecModel.SpecGrid import SpecGrid as Legacy;"
        "from stellarSpecModel import SpecGrid as Top;"
        "assert isinstance(Top, type) and Top is Legacy and stellarSpecModel.SpecGrid is Top"
    )
    subprocess.run([sys.executable, '-c', code_legacy_first], cwd=ROOT, check=True)

    code_top_first = (
        "from stellarSpecModel import SpecGrid as Top1;"
        "from stellarSpecModel.SpecGrid import SpecGrid as Legacy;"
        "from stellarSpecModel import SpecGrid as Top2;"
        "import stellarSpecModel;"
        "assert isinstance(Top1, type) and Top1 is Legacy is Top2 is stellarSpecModel.SpecGrid"
    )
    subprocess.run([sys.executable, '-c', code_top_first], cwd=ROOT, check=True)


def test_specgrid_shape_and_validation(tiny_grid):
    assert tiny_grid.shape == (3, 2, 2)
    assert tiny_grid.ndim == 3
    with pytest.raises(ValueError):
        SpecGrid(tiny_grid.wave, tiny_grid.axes, tiny_grid.axis_names,
                 tiny_grid.flux_tensor[..., :-1])


def test_legacy_fetch_grid_local_only(isolated_paths):
    from stellarSpecModel import config

    with pytest.raises(FileNotFoundError, match="MARCS_grid.hdf5"):
        config.fetch_grid("MARCS")

    grid_file = isolated_paths / "grids" / "MARCS_grid.hdf5"
    grid_file.parent.mkdir(parents=True, exist_ok=True)
    grid_file.write_bytes(b"placeholder")
    assert config.fetch_grid("MARCS") == str(grid_file)


def test_tlusty_wd_imports_without_spectool(monkeypatch):
    import importlib
    monkeypatch.setitem(sys.modules, "spectool", None)
    monkeypatch.delitem(sys.modules, "stellarSpecModel.tlustyWD", raising=False)
    mod = importlib.import_module("stellarSpecModel.tlustyWD")
    assert hasattr(mod, "TlustyWDModel")
