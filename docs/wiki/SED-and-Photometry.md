# 单星 / 双星 SED 与测光模块

`stellarSpecModel` 内置测光转换（`phot_util`）、单星理论/观测 SED 拟合（`SED_model`）与双星复合 SED 拟合（`binary_SED_model`）模块。使用本模块需安装可选依赖：

```bash
pip install -e ".[sed]"   # matplotlib, pyphot, extinction
```

> 这些模块均已**完全兼容新版 `SpecModel`**（例如自行下载构建的 `phoenix_R10000` / `bosz2024`），且已移除对 `spectool` 的外部依赖，同时保持对历史网格类（`MARCS_Model`、`BTCond_Model`、`TlustyModel`、`TlustyWDModel`）的向后兼容。

---

## 1. 测光工具函数（`stellarSpecModel.phot_util`）

支持常见滤光片简写别名（如 `'SDSSu'`、`'SDSSg'`、`'SDSSr'`、`'JV'`、`'2MASSJ'`、`'2MASSH'`、`'2MASSKs'`、`'W1'`、`'W2'`、`'W3'` 等，映射表见 `filter_name_table.txt`）：

```python
from stellarSpecModel import phot_util

# 星等 <-> 通量 (erg/s/cm^2/AA)
flux, flux_err = phot_util.mag_to_flux(15.2, 0.02, "SDSSr")
mag, mag_err = phot_util.flux_to_mag(flux, flux_err, "SDSSr")

# 批量转换
fluxes, flux_errs = phot_util.mags_to_fluxes(
    [15.8, 15.2, 13.9],
    [0.03, 0.02, 0.02],
    ["SDSSg", "SDSSr", "2MASSJ"],
)
```

- `PS1_*`、`SDSS_*`、`GALEX_*` 自动按 AB 星等系统换算；其余波段（Johnson、2MASS、WISE 等）自动按 Vega 零点通量换算。

---

## 2. 单星 SED 模型（`SEDModel` & `ObservedSEDModel`）

### 2.1 生成理论 SED 并绘图（支持新版 `SpecModel`）

```python
import matplotlib.pyplot as plt
from stellarSpecModel import SpecModel
from stellarSpecModel.SED_model import SEDModel

# 使用新版 SpecModel（如 PHOENIX R10000，覆盖 3000–25000 A）
spec_model = SpecModel.get("phoenix_R10000", lazy=False)

sed = SEDModel(
    bands=["SDSSg", "SDSSr", "SDSSi", "2MASSJ", "2MASSH", "2MASSKs"],
    teff=5777,
    logg=4.44,
    feh=0.0,
    R=1.0,            # 恒星半径 (R_sun)
    distance=100.0,   # 距离 (pc)
    Av=0.1,           # 消光 (Fitzpatrick 1999, Rv=3.1)
    specmodel=spec_model,
)

# 获取消光并缩放到观测距离后的完整光谱与各波段合成通量/星等
wave_spec, flux_spec = sed.get_SED_spec()
wave_bands, flux_bands = sed.get_SED()
mags_bands = sed.get_SED_mags()

# 打印参数和各波段汇总表
print(sed)

# 支持传入已有 Axes 绘图
fig, ax = plt.subplots(figsize=(8, 5))
sed.plot(ax=ax, show=False)
plt.savefig("sed_single.png", dpi=150)
```

### 2.2 结合观测测光计算 $\chi^2$ 与对数似然（`ObservedSEDModel`）

```python
from stellarSpecModel.SED_model import ObservedSEDModel

obs_sed = ObservedSEDModel(
    bands=["SDSSg", "SDSSr", "2MASSJ"],
    teff=5777, logg=4.44, feh=0.0, R=1.0, distance=100.0, Av=0.1,
    specmodel=spec_model,
    observed_mags=[10.1, 9.7, 8.6],
    observed_mag_errors=[0.02, 0.02, 0.03],
)

# 追加波段与设置系统误差
obs_sed.add_data("2MASSH", obs_mags=8.3, obs_mag_errs=0.03)
obs_sed.set_syserr_all(1e-15)

print("chi2 =", obs_sed.get_chisq())
print("lnL  =", obs_sed.get_log_likelihood())
ax = obs_sed.plot(show=False)
```

---

## 3. 双星复合 SED 模型（`BinarySEDModel`）

```python
from stellarSpecModel import SpecModel
from stellarSpecModel.binary_SED_model import BinarySEDModel

spec_model = SpecModel.get("phoenix_R10000", lazy=False)

binary = BinarySEDModel(
    teff1=6200, feh1=-0.2, logg1=4.2, R1=1.3,
    teff2=4600, feh2=-0.2, logg2=4.6, R2=0.75,
    D=150.0, Av=0.15, syserr=0.02,   # syserr 为相对通量系统误差比例
    specmodel=spec_model,
)

# 支持传入星等 (obs_mags)、通量 (obs_fluxes) 或 lambda*F_lambda (obs_nufnus)
binary.add_data(
    bands=["SDSSg", "SDSSr", "2MASSJ", "2MASSH"],
    obs_mags=[10.5, 10.0, 8.8, 8.4],
    obs_magerrs=[0.02, 0.02, 0.03, 0.03],
)

wave, flux_combined = binary.get_SED()
print("chi2 (with syserr) =", binary.get_chisq_syserr())
print("lnL =", binary.get_lnlike())

# 绘制 lambda * F_lambda 对比图（含主星、伴星、复合光谱及观测误差棒）
ax = binary.plot(show=False)
```

---

## 4. 历史老网格类的兼容说明

以下老接口全部保留，既有旧脚本无需修改即可继续运行：
- `MARCS_Model` / `MARCS_Model_hiRes`
- `BTCond_Model` / `BTCond_Model_hiRes` / `BTCond_Model_R7500` / `BTCond_Model_R1800` / `BTCond_Model_R500` / `BTCond_Model_R100`
- `TlustyModel` / `TlustyWDModel`

> 历史自动网盘/Selenium 下载代码已移除。如老脚本需要这些遗留 `.hdf5` 文件（如 `MARCS_grid.hdf5`、`BTCond_grid.hdf5`），只需将其手动复制到 `~/.stellarSpecModel/grid_data/`（或 `stellarSpecModel_grid_PATH` 指定的目录）即可自动识别。
