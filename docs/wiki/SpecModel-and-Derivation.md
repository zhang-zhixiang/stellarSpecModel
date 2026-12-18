# `SpecModel` 插值、派生与波长转换

`SpecModel` 是面向用户的核心光谱模型类，底层封装了 `SpecGrid`。它同时支持任意维度的规则参数网格（如 2D `(teff, logg)`、3D `(teff, logg, feh)` 或 4D `(teff, logg, feh, alpha)`）。

---

## 1. 加载网格与资源管理

### 通过注册表 ID 加载或直接按路径加载

```python
from stellarSpecModel import SpecModel

# 方式 1：按注册表 ID 加载（支持别名穿透）
model = SpecModel.get("phoenix_R10000", lazy=True)

# 方式 2：直接按 HDF5 文件路径加载
model = SpecModel.load("/path/to/phoenix_R10000.h5", lazy=False)
```

### `lazy=True` vs `lazy=False` 与上下文管理

- **`lazy=True`**（`get`/`load` 默认值）：仅把 `wave`、`axes`、`valid_mask` 读进内存，`flux_tensor` 保持 HDF5 按需读取，打开几 GB 的大网格几乎零内存占用；
- **`lazy=False`**：一次性把整个 `flux_tensor` 读进 RAM 并立即关闭 HDF5 句柄，适合需要高频插值的 MCMC 拟合；
- 支持 **`with` 上下文管理器**和 `load_into_memory()` 原地物化，且 `SpecGrid` 注册了 `weakref.finalize` 兜底，对象被 GC 回收时自动关闭句柄：

```python
# 推荐：读取大网格用于 derive 时使用 with 自动释放句柄
with SpecModel.get("phoenix_R10000", lazy=True) as base:
    print(base.grid.axis_names, base.grid.shape)
    print(base.flux_units, base.wavelength_units, base.wave_frame)

# 若已有 lazy=True 模型，想直接转入内存跑高频拟合：
model = SpecModel.load("subgrid.h5", lazy=True)
model.load_into_memory()   # 读入 RAM 并关闭 HDF5 句柄
assert not model.is_lazy
```

---

## 2. 光谱插值（`get_flux`）

```python
# 传入所有必需轴参数（见 model.grid.axis_names）
flux = model.get_flux(teff=5777.0, logg=4.44, feh=0.0)
wave = model.wave          # 原生波长数组 (Angstrom)
wave_vac = model.wave_vacuum  # 统一真空波长数组 (Angstrom)
```

### 核心特性
1. **在 $\log_{10} F_\lambda$ 空间做局部 $N$ 维线性插值**，只读取目标点周围的局部超立方体切片（不构建全网格插值器），然后返回线性表面通量 $F_\lambda$（单位 `erg/s/cm2/AA`）。
2. **精确命中降维切片（防空洞污染）**：
   - 当某个参数恰好落在网格节点上（相对/绝对容差 `1e-9`），`get_flux()` 会直接用整数下标切片降维，不再拉取相邻的另一侧节点；
   - 因此即使有效网格点紧邻物理空洞（`NaN`），查询该有效点或在其有效边/面上插值都**不会被邻近空洞污染**；只有真正落入空洞区域时才会抛出 `ValueError("... fall into a physical hole ...")`。
3. **严格边界校验**：缺少参数或参数超出 `[axis[0], axis[-1]]` 会立即抛出清晰的 `ValueError`。

---

## 3. 真空 / 空气波长转换

不同模板库的波长基准不同（PHOENIX / BOSZ 2017 为 `vacuum`，BOSZ 2024 / Allende 2018 为 `mixed`，即 $\lambda < 2000\,\text{\AA}$ 为真空、$\lambda \ge 2000\,\text{\AA}$ 为空气）。

### 3.1 直接通过模型属性获取统一真空波长

```python
# 根据 model.wave_frame 和 model.wave_air_threshold_aa 自动转换：
# - PHOENIX / BOSZ 2017 ('vacuum'): 原样返回
# - BOSZ 2024 / Allende 2018 ('mixed', 2000 A): 仅转换 >= 2000 A 的部分
wave_vac = model.wave_vacuum
```

### 3.2 独立调用 Ciddor (1996) / IAU 转换函数

```python
from stellarSpecModel.preprocess import air_to_vacuum, vacuum_to_air, to_vacuum

w_vac = air_to_vacuum(w_air, threshold_aa=2000.0)     # 可逆精度 < 1e-10 A
w_air = vacuum_to_air(w_vac, threshold_aa=2000.0)
w_unified = to_vacuum(w, wave_frame="mixed", air_threshold_aa=2000.0)
```

---

## 4. 子网格派生与磁盘缓存（`derive`）

`model.derive()` 用于从大网格中按**现有参数节点**裁剪子集，并可选对波长轴做**裁剪和通量守恒重采样**。结果会自动按配置指纹缓存为 HDF5 文件，再次调用相同配置直接命中缓存。

### 4.1 参数筛选（`select`）

- 范围元组 `(min, max)`：选取落在该闭区间内的所有现有网格节点；
- 显式列表 / 数组 `[v1, v2, ...]`：精确选取指定的现有网格节点；
- 未出现在 `select` 中的轴会完整保留；
- **单点轴自动降维**：当某个轴筛选后只剩 **1 个节点**（如 `select={"feh": (0.0, 0.0)}` 或 `select={"feh": [0.0]}`），会自动将该轴从 `axis_names` / `flux_tensor` 中 squeeze 掉，并将固定值合并记录到 `derived.metadata["fixed_parameters"]` 中（之后调用 `derived.get_flux(...)` 无需再传该固定参数）。

### 4.2 波长裁剪与重采样（`wavelength`）

支持以下 4 种常见写法，且**文档嵌套写法与扁平写法共享同一个缓存 key**：

```python
# 1. 仅裁剪波段（保留原始波长采样）
sub = model.derive(wavelength={"range": (4800, 6800)})

# 2. 按对数分辨率 R = lambda / dlambda 重采样（最直观，推荐）
sub = model.derive(
    select={"teff": (4000, 8000), "logg": (2.0, 4.5), "feh": (-2.0, 0.75)},
    wavelength={
        "range": (4000, 8000),
        "resample": {"method": "log", "resolution": 15000},
    },
)
# 等价简写：
# wavelength={"range": (4000, 8000), "resample": {"resolution": 15000}}
# wavelength={"range": (4000, 8000), "resolution": 15000}

# 3. 按对数步长 (delta ln lambda) 或线性步长 (Angstrom) 重采样
sub_log = model.derive(
    wavelength={"range": (4000, 8000), "resample": {"method": "log", "step": 1e-4}}
)
sub_lin = model.derive(
    wavelength={"range": (4000, 8000), "resample": {"method": "linear", "step": 0.5}}
)

# 4. 重采样到任意自定义 1D 波长数组（例如直接对齐观测光谱的波长网格）
import numpy as np
obs_wave = np.linspace(4900, 5350, 4501)
sub_custom = model.derive(wavelength={"resample": obs_wave})  # 或 {"grid": obs_wave}
```

### 4.3 `derive()` 完整签名与常用选项

```python
derived = model.derive(
    select=None,           # dict: 参数轴筛选规则
    wavelength=None,       # dict: 波长裁剪/重采样规则
    alias=None,            # str: 给派生网格注册一个易记的别名（如 "lamost_mrs_opt"）
    cache_dir=None,        # str | Path: 自定义缓存目录（默认 ~/.stellarSpecModel/cache/）
    overwrite=False,       # bool: True 强制重新计算并覆盖缓存/别名
    progress=False,        # bool: True 显示重采样 tqdm 进度条
    lazy=False,            # bool: 默认 False，缓存命中与首次计算均返回全内存模型
)
```

> **提示**：给常用的派生网格加上 `alias="lamost_mrs_b"` 后，以后在任意脚本中直接 `SpecModel.get("lamost_mrs_b", lazy=False)` 就能加载，无需再重复打开父网格。

---

## 5. 内置精确像素重叠重采样（`rebin_conserving` / `resample_spectrum`）

`derive()`、`build_grid()` 和 SED 模块底层均调用包内纯 NumPy 实现的精确像素重叠重采样（[resample.py](../../stellarSpecModel/preprocess/resample.py)）：

```python
from stellarSpecModel.preprocess import rebin_conserving, resample_spectrum

new_flux = resample_spectrum(old_wave, old_flux, new_wave)
```

算法特性：
- 与 `spectool.pyrebin.rebin(..., interp_kind="linear")` 采用相同的**像素边界累积积分（CDF）精确重叠面积加权模型**，通量严格守恒；
- 对相同网格保持机器精度恒等（无隐式平滑畸变）；
- 对数网格首尾像素采用几何半宽 `wave[0] / sqrt(ratio)` 与 `wave[-1] * sqrt(ratio)`；
- 零外部依赖，自动处理未排序输入与 `NaN` 像素，越界目标像素返回 `NaN`（不做虚假补零或边界常值填充）。
