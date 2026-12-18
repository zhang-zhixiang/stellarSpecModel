"""stellarSpecModel — stellar spectral grids and interpolation.

The public objects are imported lazily.  This keeps ``import stellarSpecModel``
cheap and, more importantly, makes the core grid/interpolation modules usable
without optional dependencies (``pyphot``, ``tables``, ``extinction``, ...) or
network access.
"""

from . import config  # noqa: F401  (light-weight, always available)

__version__ = '1.1.0'

_LAZY_CLASSES = {
    'StellarSpecModel': ('.stellarSpecModel', 'StellarSpecModel'),
    'MARCS_Model': ('.stellarSpecModel', 'MARCS_Model'),
    'MARCS_Model_hiRes': ('.stellarSpecModel', 'MARCS_Model_hiRes'),
    'BTCond_Model': ('.stellarSpecModel', 'BTCond_Model'),
    'BTCond_Model_hiRes': ('.stellarSpecModel', 'BTCond_Model_hiRes'),
    'BTCond_Model_R7500': ('.stellarSpecModel', 'BTCond_Model_R7500'),
    'BTCond_Model_R1800': ('.stellarSpecModel', 'BTCond_Model_R1800'),
    'BTCond_Model_R500': ('.stellarSpecModel', 'BTCond_Model_R500'),
    'BTCond_Model_R100': ('.stellarSpecModel', 'BTCond_Model_R100'),
    'TlustyModel': ('.tlusty', 'TlustyModel'),
    'TlustyWDModel': ('.tlustyWD', 'TlustyWDModel'),
    'SEDModel': ('.SED_model', 'SEDModel'),
    'BinarySEDModel': ('.binary_SED_model', 'BinarySEDModel'),
    'SpecGrid': ('.grid', 'SpecGrid'),
    'SpecModel': ('.specmodel', 'SpecModel'),
}

_LAZY_MODULES = {
    'stellarSpecModel': '.stellarSpecModel',
    'SED_model': '.SED_model',
    'binary_SED_model': '.binary_SED_model',
    'tlusty': '.tlusty',
    'tlustyWD': '.tlustyWD',
    'specmodel': '.specmodel',
    'registry': '.registry',
    'phot_util': '.phot_util',
    'excepts': '.excepts',
    'download': '.download',
    'preprocess': '.preprocess',
}

__all__ = sorted(list(_LAZY_CLASSES) + ['config', '__version__'])


def __getattr__(name):
    if name in _LAZY_CLASSES:
        import importlib
        module_name, attribute = _LAZY_CLASSES[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attribute)
        globals()[name] = value
        return value
    if name in _LAZY_MODULES:
        import importlib
        module = importlib.import_module(_LAZY_MODULES[name], __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_CLASSES) | set(_LAZY_MODULES))
