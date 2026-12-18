# StellarSpecModel Documentation

> **完整中文文档 / Wiki**：参见 [docs/wiki/Home.md](docs/wiki/Home.md)
> - [安装、配置与命令补全](docs/wiki/Installation-and-Configuration.md)
> - [模板下载与网格构建](docs/wiki/Downloading-and-Building-Grids.md)
> - [跨机迁移与网格注册](docs/wiki/Grid-Management-and-Migration.md)
> - [SpecModel 插值、派生与波长转换](docs/wiki/SpecModel-and-Derivation.md)
> - [并行 MCMC 拟合最佳实践](docs/wiki/Parallel-MCMC-Best-Practices.md)
> - [单星 / 双星 SED 与测光模块](docs/wiki/SED-and-Photometry.md)
> - [命令行工具 `ssm` 完整参考](docs/wiki/CLI-Reference.md)

## Overview

`StellarSpecModel` is a Python package to interpolate the stellar spectral grid. Users provide stellar parameters (Teff, FeH, logg), the package will return the corresponding stellar spectrum.

This packagge also designed for generating and analyzing theoretical stellar spectral energy distributions (SEDs). The package includes functionality for both single and binary star systems, incorporating extinction models and the ability to handle photometric data in various filter bands.

### Key Modules:

1. **SED_model**: This module is responsible for generating theoretical SEDs for a single star, given its parameters like effective temperature (`Teff`), metallicity (`FeH`), surface gravity (`logg`), radius of the star, distance of the star to observer, and extinction parameter. The model generates the flux across a range of wavelengths.

2. **binary_SED_model**: This module extends the capabilities of the `SED_model` to handle binary star systems. It allows for the creation of composite SEDs from two stars, each with its own set of parameters. The model also includes the ability to apply extinction and calculate the resulting observed fluxes for each component of the binary system.

## Usage

The package currently provides two classes: `MARCS_Model` and `BTCond_Model` for the MARCS and BT-Cond grid respectively. The usage of the two classes are the same. MARCS grid has a wavelength coverage of 3800-9700 Angstrom with high sampling, while BT-Cond grid has a wavelength coverage of 300-3E5 Angstrom with low sampling. You can also use your own grid by inheriting the `StellarSpecModel` class.

Here we show an example of using the package:
```python
from stellarSpecModel import MARCS_Model, BTCond_Model
import matplotlib.pyplot as plt

btcond_model = BTCond_Model()
marcs_model = MARCS_Model()
print('MARCS wavelength unit =', marcs_model.wavelength_units)
print('MARCS flux units =', marcs_model.flux_units)
print('min and max Teff of MARCS grid =', marcs_model.min_teff, marcs_model.max_teff)
print('min and max FeH of MARCS grid =', marcs_model.min_feh, marcs_model.max_feh)
print('min and max logg of MARCS grid =', marcs_model.min_logg, marcs_model.max_logg)
print('Teff grid of MARCS =', marcs_model.teff_grid)
print('FeH grid of MARCS =', marcs_model.feh_grid)
print('logg grid of MARCS =', marcs_model.logg_grid)
print('\n')

print('BTCond wavelength unit =', btcond_model.wavelength_units)
print('BTCond flux units =', btcond_model.flux_units)
print('min and max Teff of BTCond grid =', btcond_model.min_teff, btcond_model.max_teff)
print('min and max FeH of BTCond grid =', btcond_model.min_feh, btcond_model.max_feh)
print('min and max logg of BTCond grid =', btcond_model.min_logg, btcond_model.max_logg)
print('Teff grid of BTCond =', btcond_model.teff_grid)
print('FeH grid of BTCond =', btcond_model.feh_grid)
print('logg grid of BTCond =', btcond_model.logg_grid)

teff = 5700
feh = 0
logg = 4.5
marcs_flux = marcs_model.get_flux(teff, feh, logg)
btcond_flux = btcond_model.get_flux(teff, feh, logg)
plt.plot(marcs_model.wavelength, marcs_flux, label='MARCS')
plt.plot(btcond_model.wavelength, btcond_flux, label='BTCond')
plt.legend()
plt.xlabel('Wavelength ({})'.format(marcs_model.wavelength_units))
plt.ylabel('Flux ({})'.format(marcs_model.flux_units))
plt.xlim(2750, 10000)
plt.ylim(0, 1.1 * max(marcs_flux))
plt.show()
```
The output of the above code is:
```bash
MARCS wavelength unit = Angstrom
MARCS flux units = erg / (Angstrom cm2 s)
min and max Teff of MARCS grid = 2700.0 8000.0
min and max FeH of MARCS grid = -4.0 1.0
min and max logg of MARCS grid = 2.0 5.0
Teff grid of MARCS = [2700. 2800. 2900. 3000. 3100. 3200. 3300. 3400. 3500. 3600. 3700. 3800.
 3900. 4000. 4250. 4500. 4750. 5000. 5250. 5500. 5750. 6000. 6250. 6500.
 6750. 7000. 7250. 7500. 7750. 8000.]
FeH grid of MARCS = [-4.   -3.   -2.5  -2.   -1.5  -1.   -0.75 -0.5  -0.25  0.    0.25  0.5
  0.75  1.  ]
logg grid of MARCS = [2.  2.5 3.  3.5 4.  4.5 5. ]


BTCond wavelength unit = Angstrom
BTCond flux units = erg / (Angstrom cm2 s)
min and max Teff of BTCond grid = 3500.0 8000.0
min and max FeH of BTCond grid = -4.0 0.5
min and max logg of BTCond grid = 1.0 5.0
Teff grid of BTCond = [3500. 3600. 3700. 3800. 3900. 4000. 4100. 4200. 4300. 4400. 4500. 4600.
 4700. 4800. 4900. 5000. 5100. 5200. 5300. 5400. 5500. 5600. 5700. 5800.
 5900. 6000. 6100. 6200. 6300. 6400. 6500. 6600. 6700. 6800. 6900. 7000.
 7200. 7400. 7600. 7800. 8000.]
FeH grid of BTCond = [-4.  -3.5 -3.  -2.5 -2.  -1.5 -1.  -0.5  0.   0.3  0.5]
logg grid of BTCond = [1.  1.5 2.  2.5 3.  3.5 4.  4.5 5. ]
```
![example](https://github.com/zzxihep/stellarSpecModel/blob/main/example.png)

## Detailed Descriptions of New Modules

### 1. `SED_model`

This module allows you to compute the SED for a single star based on its fundamental properties. The input parameters include the star's effective temperature (`Teff`), metallicity (`FeH`), surface gravity (`logg`), radius, and distance from the observer. The output is a wavelength-flux relationship that can be adjusted for extinction using the Fitzpatrick extinction law.

#### Key Methods:
- **get_SED_spec**: Generates the flux of a star as a function of wavelength.
- **get_SED1 / get_SED2**: Get the SED for the first or second star (in the case of binary systems).
- **get_SED**: Returns the combined SED of two stars (binary system).
- **plot**: Plots the modelled SED against the observed data, if available, in both linear and logarithmic scales.

#### Example Usage:

```python
from stellarSpecModel import SED_model

# Initialize the model with parameters
sed_model = SED_model(teff1=6000, feh1=-0.5, logg1=4.0, R1=1.0, D=100)

# Get the SED for the first star
wave_SED1, SED1 = sed_model.get_SED1()

# Plot the SED
sed_model.plot(show=True)
```

### 2. `binary_SED_model`

This module handles the modeling of binary star systems by combining the individual SEDs of two stars. It computes the combined SED from both stars, considering parameters like their effective temperatures, metallicities, gravities, radii, and distances. Additionally, it can compute the chi-squared value and likelihood of the model given observed photometric data.

#### Key Methods:
- **get_SED_spec1 / get_SED_spec2**: Return the SED for each individual star in the binary system.
- **get_SED**: Computes the combined SED for both stars in the system.
- **add_data**: Allows the addition of photometric data (in magnitudes or fluxes) for comparing the model to observed data.
- **get_chisq**: Calculates the chi-squared statistic for the model fit to observed data.
- **get_lnlike**: Computes the log-likelihood for the observed data given the model.
- **plot**: Plots the combined SED model with any available observed data.

#### Example Usage:

```python
from stellarSpecModel import binary_SED_model

# Initialize the binary model with two stars
binary_model = binary_SED_model.BinarySEDModel(teff1=6000, feh1=-0.5, logg1=4.0, R1=1.0, 
                                               teff2=5000, feh2=-1.0, logg2=4.5, R2=1.0, D=100)

# Add photometric data (optional)
binary_model.add_data(bands=["V", "J"], obs_mags=[12.3, 13.1], obs_magerrs=[0.02, 0.02])

# Get the combined SED for the binary system
wave_SED, combined_SED = binary_model.get_SED()

# Plot the binary model SED
binary_model.plot(show=True)
```

## Spectral Template Downloader (`stellarSpecModel.download`)

`stellarSpecModel` includes a flat, resumable, SQLite-backed download module
that pre-filters remote spectral grids by physical parameters, streams
wavelength cropping & flux-conserving resampling, optionally cleans raw files
(`keep_raw=False`), and safely merges completed spectra into `SpecGrid` HDF5 v2
files for `SpecModel.get_flux()`.

All downloaded spectra are normalized to **linear surface flux in `erg/s/cm2/AA`**
and **Angstrom** wavelengths, and every built HDF5 grid explicitly stores
`flux_units`, `wavelength_units`, `wave_frame`, `wave_air_threshold_aa`, and
`wave_frame_note` for inspection and defensive validation.

Supported sources:

| source | endpoint | default resolution | wave frame | notes |
|---|---|---|---|---|
| `phoenix` | Göttingen / GWDG HTTPS | `R10000` (also `A1`, `HiRes`) | `vacuum` | `R10000`/`A1` MedResFITS zips (3000-25000/10000 Å) & `HiRes` + shared `WAVE_*.fits`; converts `erg/s/cm^2/cm` ($\times 10^{-8}$) |
| `bosz2024` | MAST HLSP HTTPS | `r50000` ($R=50,000$) | `mixed` ($\lambda<2000\,\text{\AA}$ vac, $\ge 2000\,\text{\AA}$ air) | Official `bulkdl.sh`; supports `[alpha/M]`, `[C/M]`, `vmicro` filtering; $F=4\pi H$ |
| `bosz2017` | MAST HLSP HTTPS | `insbroad_050000` ($R=50,000$) | `vacuum` | Kurucz ATLAS9 `.asc.bz2`; $F=\pi \cdot \mathrm{col}_1$ |
| `allende2018` | IAC FTP (`ns/` default, or `nsc/`) | `mns` ($R=50,000$) / `hnsc` ($R=100,000$) | `mixed` ($\lambda<2000\,\text{\AA}$ vac, $\ge 2000\,\text{\AA}$ air) | ATLAS9 + ASSET FERRE `.dat.bz2` streamed line-by-line; $F=4\pi H$ |

### Python

```python
from stellarSpecModel.download import download_grid, export_aria2, build_grid
from stellarSpecModel import SpecModel

summary = download_grid(
    source="phoenix",                 # or "bosz2024", "bosz2017", "allende2018"
    save_dir="./grids/phoenix",
    teff=(5000, 7000),
    logg=(2.5, 5.0),
    mh=(-2.0, 0.5),
    alpha=(0.0, 0.0),
    resolution=50000,                 # auto-selects closest tier >= target R
    wave_range=(3800, 9000),
    resample={"method": "log", "step": 1e-4},
    workers=6,
    keep_raw=False,                   # delete raw FITS after processed .npy is saved & committed
    build_hdf5=True,                  # single-threaded safe HDF5 v2 merge
)

# Weak-network fallback: export unfinished tasks for aria2c -i
export_aria2("./grids/phoenix", "./grids/phoenix/todo.aria2")

# Load directly into SpecModel
model = SpecModel.load(summary.hdf5_path)
print(model.flux_units, model.wavelength_units, model.wave_frame, model.wave_air_threshold_aa)
flux = model.get_flux(teff=5777, logg=4.44, feh=0.0)
```

### Command line (`ssm`)

```bash
# Inspect available sources, resolutions, units and wavelength frames
ssm sources
ssm describe bosz2024

# Dry-run pre-filtering without downloading (save_dir is optional; defaults to ~/.stellarSpecModel/download/<source>/<resolution>)
ssm download bosz2024 --teff 5000:7000 --logg 2.5:5.0 \
    --mh -2.0:0.5 --alpha 0:0 --cm 0:0 --vmicro 2:2 --resolution 50000 --dry-run

# Resumable download + streaming crop/resample + raw cleanup + HDF5 build
ssm download phoenix ./grids/phoenix --teff 5000:7000 --logg 2.5:5.0 \
    --mh -2.0:0.5 --alpha 0:0 --wave-range 3800:9000 --resample log:1e-4 \
    --workers 6 --no-keep-raw --build-h5 ./grids/phoenix.h5

# Inspect SQLite queue status, export aria2c manifest, or merge HDF5 separately (accepts save_dir or source name)
ssm status bosz2024
ssm export-aria2 phoenix -o todo.aria2
ssm build phoenix --register   # defaults output to ~/.stellarSpecModel/grid_data/<model_id>.h5

# Model registry commands (including cross-machine registration of copied .h5 grids)
ssm register ./phoenix_R10000.h5 --copy --model-id phoenix_R10000
ssm register --scan
ssm list
ssm info <model_id>

# Enable shell Tab completion (add to ~/.bashrc or ~/.zshrc)
eval "$(ssm completion bash)"   # for bash
eval "$(ssm completion zsh)"    # for zsh
```

## Requirements

To run `StellarSpecModel`, the following packages are required:

- `numpy`, `scipy`, `astropy`, `h5py`, `tqdm`, `requests`
- `pyphot`, `matplotlib`, `extinction` (only for the optional SED/photometry modules)

## Installation

You can install `StellarSpecModel` directly from the GitHub repository:

```bash
pip install git+https://github.com/zhang-zhixiang/stellarSpecModel.git
```