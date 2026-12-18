# 并行 MCMC 拟合最佳实践

在使用 `emcee`、`dynesty`、`ultranest` 等工具结合 `multiprocessing.Pool` 对恒星光谱做大样本或多参数 MCMC 拟合时，正确的网格加载与进程共享方式能同时带来 **10–100 倍的速度提升**和 **数倍的内存节省**。

---

## 1. 核心原则

1. **先 `derive()`，再拟合**：不要把几 GB 的全波段高分网格直接拿进 MCMC 循环。先用 `derive()` 裁出目标恒星参数范围与观测波段的轻量化子网格（通常只有几 MB 到几十 MB），并且 `derive()` 默认 `lazy=False`（缓存命中与首次计算均返回全内存 NumPy 网格，无打开的 HDF5 句柄）。
2. **MCMC 内核必须用内存模式（`lazy=False`）**：
   - `lazy=False`：全在连续 NumPy 内存中，单次 `get_flux()` 仅需 **~30–80 µs**；
   - `lazy=True`：每次插值都要从 gzip 压缩的 HDF5 chunk 解压读取（单次 **~0.5–5 ms**，慢 10–100 倍），且 HDF5 底层 C 句柄既**不可 pickle** 也**不是 fork-safe**。
   - 因此本包刻意设计为 **fail-fast**：`lazy=True` 不可 pickle，且在 Linux `fork` 子进程中若误调 `get_flux()`，PID 检查会立刻抛出 `RuntimeError` 阻止静默数据错乱或段错误。
3. **关于 `resolution` 过采样**：
   - `derive()` 的 `resolution=R` 设置的是**像素采样率** $\lambda / \Delta\lambda = R$，不包含仪器 LSF 卷积；
   - 如果拟合中要将模板光谱与仪器高斯 LSF（如 LAMOST-MRS $R_{\rm LSF}\approx 7500$）卷积，派生网格时建议取 **2–3 倍过采样**（例如 `resolution=15000` 或 `20000`），避免卷积前欠采样导致吸收线型失真。

---

## 2. Linux `fork` 物理内存共享（Copy-on-Write）正确姿势

在 Linux 服务器上，`multiprocessing.Pool` 默认使用 `fork`。`SpecModel.get_flux()` 对 `flux_tensor`、`axes`、`wave` **全程严格只读**，因此：

- **正确做法（共享物理内存）**：在创建 `Pool()` **之前**，在主进程用 `with` 关闭父网格、把内存中的 `derived` 赋给**模块级全局变量**，`log_prob(theta)` 直接读取该全局变量。所有 16 / 32 / 64 个子进程通过 Linux Copy-on-Write **共享同一份 `flux_tensor` 物理内存**，几乎零额外内存占用！
- **反面教材（避免！）**：把 `model` 塞进 `emcee.EnsembleSampler(..., args=(model,))` 或 `pool.map` 的参数里。即使在 Linux `fork` 下，通过 `args` 传递也会触发 `pickle` 序列化并通过管道发给每个子进程，导致每个子进程各持一份内存拷贝。

---

## 3. 完整 `emcee` 并行拟合模板（Linux 推荐写法）

```python
import multiprocessing as mp
import numpy as np
import emcee
from stellarSpecModel import SpecModel

# 模块级全局变量：fork 前在主进程初始化，fork 后所有 worker 共享同一份只读物理内存
MODEL = None
WAVE_OBS = None
FLUX_OBS = None
IVAR_OBS = None


def log_prob(theta):
    teff, logg, feh = theta
    # 1. 先验范围检查（与派生网格边界一致）
    if not (4500.0 <= teff <= 7000.0 and 2.5 <= logg <= 5.0 and -2.0 <= feh <= 0.5):
        return -np.inf

    # 2. 从共享内存网格插值光谱（~50 us/次）
    try:
        flux_mod = MODEL.get_flux(teff=teff, logg=logg, feh=feh)
    except ValueError:
        # 命中网格物理空洞（NaN）
        return -np.inf

    # 3. 此处可加入径向速度平移、LSF 卷积、连续谱归一化等前向模型
    # ...
    scale = np.dot(FLUX_OBS, flux_mod * IVAR_OBS) / np.dot(flux_mod, flux_mod * IVAR_OBS)
    chi2 = np.sum((FLUX_OBS - scale * flux_mod) ** 2 * IVAR_OBS)
    return -0.5 * chi2


def main():
    global MODEL, WAVE_OBS, FLUX_OBS, IVAR_OBS

    # 步骤 1：在 fork 之前派生子网格（默认 lazy=False），并立即关闭原始大网格句柄
    with SpecModel.get("phoenix_R10000", lazy=True) as base:
        MODEL = base.derive(
            select={"teff": (4500, 7000), "logg": (2.5, 5.0), "feh": (-2.0, 0.5)},
            wavelength={
                "range": (4900, 5350),
                "resample": {"method": "log", "resolution": 15000},
            },
        )
    assert not MODEL.is_lazy  # 确认已完全在内存中，无打开 HDF5 句柄

    # 示例观测数据（实际替换为真实观测光谱）
    WAVE_OBS = MODEL.wave_vacuum
    FLUX_OBS = MODEL.get_flux(teff=5777, logg=4.44, feh=0.0)
    IVAR_OBS = 1.0 / (0.01 * FLUX_OBS) ** 2

    # 步骤 2：启动多进程 Pool（Linux 默认 fork 自动享受 COW 共享内存）
    ndim, nwalkers = 3, 32
    p0 = np.array([5800.0, 4.4, 0.0]) + np.random.normal(0, [50.0, 0.1, 0.05], size=(nwalkers, ndim))

    with mp.Pool(processes=16) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool)
        sampler.run_mcmc(p0, 2000, progress=True)

    chain = sampler.get_chain(discard=500, flat=True)
    print("Median [Teff, logg, Fe/H]:", np.median(chain, axis=0))


if __name__ == "__main__":
    main()
```

---

## 4. macOS / Windows（`spawn` 模式）说明

macOS 与 Windows 的 `multiprocessing` 默认使用 `spawn`（子进程不会继承主进程全局变量，而是重新导入脚本并依赖 `initializer` 或 `pickle`）：

- 可以把子网格路径传给 `Pool(initializer=_init_worker, initargs=(cache_h5_path,))`，在每个子进程内用 `SpecModel.load(cache_h5_path, lazy=False)` 一次性加载；
- 或者因为 `derive()` 默认返回可 pickle 的内存模型，直接通过 `args=(MODEL,)` 传给 `EnsembleSampler` 也能正常工作（仅当子网格较小、各进程持一份内存无压力时推荐）。
