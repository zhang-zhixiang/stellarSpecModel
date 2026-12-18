import os
from pathlib import Path


home_dir = os.path.expanduser('~')
PACKAGE_DIR = Path(__file__).resolve().parent

cache_PATH = os.getenv('stellarSpecModel_cache_PATH', f'{home_dir}/.stellarSpecModel/cache/')
grid_PATH = os.getenv('stellarSpecModel_grid_PATH', f'{home_dir}/.stellarSpecModel/grid_data/')
download_PATH = os.getenv('stellarSpecModel_download_PATH', f'{home_dir}/.stellarSpecModel/download/')

default_registry_file = PACKAGE_DIR / "default_registry.json"
user_registry_file = os.getenv('stellarSpecModel_user_registry', f'{home_dir}/.stellarSpecModel/user_registry.json')

grid_data_dir = os.getenv('stellarSpecModel_grid_PATH', f'{home_dir}/.stellarSpecModel/grid_data/')

#: Soft cap on the size of the in-memory grid built by GridBuilder.
GRID_BUILD_MAX_BYTES = int(os.getenv('stellarSpecModel_grid_build_max_bytes', 2 * 1024 ** 3))

#: HTTP user agent used by ``stellarSpecModel.download``.
HTTP_USER_AGENT = os.getenv(
    'stellarSpecModel_http_user_agent',
    'stellarSpecModel/1.1 (https://github.com/zzxihep/stellarSpecModel)',
)

# Legacy grid filename table kept for backward compatibility with
# StellarSpecModel / TlustyModel / TlustyWDModel subclasses.
# Automatic Selenium/cloud-drive downloading has been removed; place legacy
# .hdf5 files manually in ``grid_data_dir`` if needed.
grid_names = {
    # grid_name: (file_name, deprecated_url, md5)
    'MARCS': ('MARCS_grid.hdf5', None, 'e94e1f52807aa647bb4e9a9bce37e352'),
    'BTCond': ('BTCond_grid.hdf5', None, '6f8d2c136f9aa1188b4649c6a4f1d2e1'),
    'MARCS_hiRes': ('MARCS_grid_hiRes.hdf5', None, '230a463e501f72c0d306432e3963f46e'),
    'BTCond_hiRes': ('BTCond_grid_hiRes.hdf5', None, 'b1105811bf7175df0bebb60785050850'),
    'BTCond_R7500': ('BTCond_grid_R7500.hdf5', None, '78be920a2d7fde90edf3032412852388'),
    'BTCond_R1800': ('BTCond_grid_R1800.hdf5', None, '13949b96cd54c0e28c7feac0656de095'),
    'BTCond_R500': ('BTCond_grid_R500.hdf5', None, '78760504b53f79f1db4f7ebf268b9792'),
    'BTCond_R100': ('BTCond_grid_R100.hdf5', None, '00a4a89098814cb64c37a7d7fd5fe6cc'),
    'TLUSTY': ('tlusty_grid.hdf5', None, 'e217eca14a511acc02a0e4cf2ec00d75'),
    'TLUSTYWD': ('TlustyGrids.hdf5', None, '63e818f785d87fe84bd5b0095ca0fd81'),
}


def fetch_grid(grid_name: str) -> str:
    """Resolve the local path for a legacy grid file.

    Legacy cloud-drive (Selenium) downloading has been removed. Copy the
    required ``.hdf5`` file manually into ``grid_data_dir`` (default:
    ``~/.stellarSpecModel/grid_data/``), or use ``ssm download`` /
    ``stellarSpecModel.download`` for public spectral archives.
    """
    if grid_name not in grid_names:
        raise ValueError(f'grid_name should be one of {list(grid_names.keys())}')
    file_name, _url, _md5 = grid_names[grid_name]
    target = os.path.join(grid_data_dir, file_name)
    if not os.path.exists(target):
        raise FileNotFoundError(
            f"Legacy grid file '{file_name}' not found at '{target}'. "
            f"Automatic legacy cloud download has been removed; please copy "
            f"'{file_name}' manually into '{grid_data_dir}' (or set "
            f"stellarSpecModel_grid_PATH), or use 'ssm download' for supported archives."
        )
    return target
