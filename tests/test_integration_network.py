import pytest

from stellarSpecModel.archive.api import from_archive

pytestmark = pytest.mark.network


def test_bosz_plan_only(tmp_path):
    plan = from_archive(
        'bosz2024', teff=(3900, 4000), logg=(4.0, 4.5), metallicity=(0.0, 0.0),
        resolution='R500', alpha=0.0, carbon=0.0, microturbulence=2.0,
        download=False, plan_only=True, cache_dir=tmp_path,
    )
    assert plan.n_files >= 2
    assert plan.estimated_bytes > 0
