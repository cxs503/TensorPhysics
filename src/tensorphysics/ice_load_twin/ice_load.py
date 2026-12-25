"""
冰载荷参数化 + 合成监测数据 (先验分布 / 冰载荷时历 / 逐窗特征提取)
=====================================================================

冰载荷参数 (待校准量 θ)
-----------------------
    F     冰挤压合力峰值中位数 [N]      先验: 对数正态, 中位数 8 MN, CoV 0.45
    f     冰挤压破碎频率 [Hz]           先验: 对数正态, 中位数 0.25 Hz, CoV 0.35
    x     载荷作用位置 x_ice / L        先验: 均匀 U[0.55, 0.99] (艏部/艏肩)

物理背景: 当年冰(first-year ice)在艏部挤压破碎, 出现"载荷-位移"锯齿形周期
(破碎-卸载-再加载), 频率 0.1~0.5 Hz; 中尺度(rubble)冰况下可与船体梁垂向
弯曲固有频率锁频。合力峰值量级: 10^4 dwt 级油船在中等当年冰中 5~20 MN。

观测模型 (在线滤波用的量)
-------------------------
每个时间窗 Δt_win (默认 8 s) 内对每个测点计算半极差
    a_k = √3·sqrt(E[ε_k²] - σ_noise²)                   [µε]  (等效峰值应变)
以及由主测点估计的挤压频率 f_obs [Hz]。前向模型:

    a_k(θ) = DAF(f) · T_k(x) · F[MN]  · exp(e_k)
    e_k ~ N(0, σ_obs^2),  σ_obs 覆盖: 周期间峰值随机性 + 传递函数模型误差
    + 传感器噪声。窗间模型误差按 τ 步相关 (AR(1)), 因此似然按 1/τ 温度化。

所有这些常数与相关性都在 `DigitalTwinConfig` 里显式给出, 不隐藏调参。
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .structure import HullGirder, StrainTransferTable, dynamic_amplification

# 归一化冰挤压脉冲: 上升段占 75%, 卸载段占 25% (锯齿), 峰值按周期对数正态随机
_RISE_FRAC = 0.75
# 归一化冰挤压脉冲的峰值系数: 生成器周期峰值中位数 = 1, 故模型峰值为 F 本身
PEAK_FACTOR = 1.0
# 兼容别名 (等效半极差 = 峰值/2)
HALF_RANGE = 0.5 * PEAK_FACTOR
# 锯齿脉冲形状因子: 峰值 / 均方根 = sqrt(3) (上升段 75% + 卸载段 25%,
# E[shape²] = 1/3 —— 与均值无关的二阶矩, 不是方差!)
FORM_FACTOR = float(np.sqrt(3.0))
SENSOR_NOISE_UE = 1.5      # 应变计白噪声 σ [µε] (仪器指标, 观测时已知)
FREQ_BUFFER_WINDOWS = 5    # 频率估计用的拖尾窗数 (在线因果)


# ----------------------------------------------------------------------------
# 先验
# ----------------------------------------------------------------------------
@dataclass
class IceLoadPrior:
    """冰载荷参数的先验分布 (θ = [log F, log f, x_frac])。"""

    F_median: float = 8.0e6      # N
    F_cov: float = 0.45
    f_median: float = 0.25       # Hz
    f_cov: float = 0.35
    x_frac_min: float = 0.55
    x_frac_max: float = 0.99

    @property
    def sig_logF(self) -> float:
        return float(np.sqrt(np.log(1.0 + self.F_cov ** 2)))

    @property
    def sig_logf(self) -> float:
        return float(np.sqrt(np.log(1.0 + self.f_cov ** 2)))

    # -- 采样 / 密度 -------------------------------------------------------
    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        logF = rng.normal(np.log(self.F_median), self.sig_logF, n)
        logf = rng.normal(np.log(self.f_median), self.sig_logf, n)
        x = rng.uniform(self.x_frac_min, self.x_frac_max, n)
        return np.column_stack([logF, logf, x])

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        logF, logf, x = th[:, 0], th[:, 1], th[:, 2]
        lp = (-0.5 * ((logF - np.log(self.F_median)) / self.sig_logF) ** 2
              - np.log(self.sig_logF))
        lp += (-0.5 * ((logf - np.log(self.f_median)) / self.sig_logf) ** 2
               - np.log(self.sig_logf))
        inb = (x >= self.x_frac_min) & (x <= self.x_frac_max)
        lp = np.where(inb, lp - np.log(self.x_frac_max - self.x_frac_min), -np.inf)
        return lp

    def theta_from_physical(self, F: float, f: float, x_frac: float) -> np.ndarray:
        return np.array([np.log(F), np.log(f), float(x_frac)])

    def physical(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        th = np.atleast_2d(theta)
        return {"F": np.exp(th[:, 0]), "f": np.exp(th[:, 1]), "x_frac": th[:, 2]}

    def describe(self) -> Dict[str, float]:
        return {
            "F_median_MN": self.F_median / 1e6, "F_cov": self.F_cov,
            "f_median_Hz": self.f_median, "f_cov": self.f_cov,
            "x_frac_range": [self.x_frac_min, self.x_frac_max],
        }


# ----------------------------------------------------------------------------
# 冰载荷时历 (合成 "真实" 数据)
# ----------------------------------------------------------------------------
def ice_load_history(F: float, f: float, n_samples: int, dt: float,
                     rng: np.random.Generator, peak_cov: float = 0.15) -> np.ndarray:
    """归一化锯齿冰挤压载荷时历 P(t) [N], 周期峰值对数正态 (CoV=peak_cov)。"""
    t = np.arange(n_samples) * dt
    phase = (t * f) % 1.0
    cycle_idx = np.floor(t * f).astype(int)
    peaks = rng.lognormal(mean=0.0, sigma=peak_cov, size=cycle_idx.max() + 2)
    shape = np.where(phase < _RISE_FRAC, phase / _RISE_FRAC,
                     (1.0 - phase) / (1.0 - _RISE_FRAC))
    return F * peaks[cycle_idx] * shape


def strain_histories(theta_true: np.ndarray, prior: IceLoadPrior, girder: HullGirder,
                     table: StrainTransferTable, n_steps: int = 100,
                     win_seconds: float = 8.0, dt: float = 0.05,
                     sensor_noise_uE: float = 1.5,
                     model_err_sigma: float = 0.18, model_err_rho: float = 0.8,
                     seed: int = 7) -> Dict[str, np.ndarray]:
    """由真实参数生成各测点应变时序, 返回原始时序 + 逐窗特征。

    传感器噪声为白噪声 (σ = 1.5 µε, 应变计/光纤光栅量级);
    传递函数模型误差为 AR(1) 乘性项 (相关长度 1/(1-ρ) = 5 窗), 反映应变-载荷
    传递关系(局部板架、测点标定、结构温度效应)的缓变误差——这也是在线似然
    需要温度化(1/τ)的原因。
    """
    rng = np.random.default_rng(seed)
    phys = prior.physical(theta_true)
    F = float(phys["F"][0]); f = float(phys["f"][0]); x_frac = float(phys["x_frac"][0])
    x_ice = x_frac * girder.L
    daf = float(dynamic_amplification(f, girder.f_n, girder.zeta))
    t_k = np.asarray(table(np.array([x_ice]))[0], dtype=float)   # µε/MN

    n_per_win = int(round(win_seconds / dt))
    n_samples = n_steps * n_per_win
    P = ice_load_history(F, f, n_samples, dt, rng)                # N

    # 窗级 AR(1) 模型误差
    m_err = np.empty(n_steps)
    e = 0.0
    for i in range(n_steps):
        e = model_err_rho * e + np.sqrt(1.0 - model_err_rho ** 2) * rng.normal(0.0, model_err_sigma)
        m_err[i] = e
    win_idx = np.arange(n_samples) // n_per_win

    eps_raw = np.empty((n_samples, t_k.size))
    for k in range(t_k.size):
        base = daf * t_k[k] * (P / 1e6) * np.exp(m_err[win_idx])  # µε
        eps_raw[:, k] = base + rng.normal(0.0, sensor_noise_uE, n_samples)

    main_sensor = int(np.argmax(t_k))
    amp = np.empty((n_steps, t_k.size))
    f_obs = np.empty(n_steps)
    buf = np.zeros(0)
    for w in range(n_steps):
        seg = eps_raw[w * n_per_win:(w + 1) * n_per_win, :]
        feat = window_features(seg, dt, main_sensor, freq_buffer=buf,
                               sensor_noise_uE=sensor_noise_uE)
        amp[w, :] = feat["amp"]
        f_obs[w] = feat["f_obs"]
        buf = feat["buffer"]

    return {
        "raw": eps_raw, "dt": dt, "win_seconds": win_seconds,
        "amp": amp, "f_obs": f_obs, "main_sensor": main_sensor,
        "truth": {"F": F, "f": f, "x_frac": x_frac, "x_ice": x_ice, "daf": daf,
                  "transfer_uE_per_MN": t_k, "f_n": girder.f_n,
                  "model_error_ar1": m_err, "sensor_noise_uE": sensor_noise_uE,
                  "obs_sigma_logamp": float(np.std(np.log(
                      amp / (HALF_RANGE * daf * (F / 1e6) * t_k[None, :] * np.exp(m_err[:, None])))))},
    }


def estimate_frequency(seg: np.ndarray, dt: float, level_frac: float = 0.5,
                       low_frac: float = 0.30, smooth: int = 3) -> float:
    """由上升沿 (Schmitt 滞回触发) 间隔中位数估计冰挤压频率 [Hz]。

    冰挤压是"加载-破碎-卸载"锯齿, 每周期只有一次上升沿; 峰顶导数趋零会被噪声
    切出大量伪局部极大 (实测伪峰使频率高估 30 倍), 缓慢加载段的白噪声也会让
    单阈值上穿多次触发。故用滞回比较: 高于 level_frac×95 分位 → 上升沿, 只有
    回落到 low_frac×该阈值以下才重新武装。峰数不足 2 时退化为均值上穿计数。
    """
    seg = np.asarray(seg, dtype=float)
    if seg.size < 8:
        return float("nan")
    if smooth and smooth > 1:
        seg = np.convolve(seg, np.ones(int(smooth)) / float(smooth), mode="same")
    hi = float(level_frac * np.quantile(seg, 0.95))
    lo = float(low_frac * hi)
    armed = True
    edges = []
    for i in range(1, seg.size):
        if armed and seg[i] > hi:
            edges.append(i)
            armed = False
        elif not armed and seg[i] < lo:
            armed = True
    if len(edges) >= 2:
        return float(1.0 / np.median(np.diff(edges) * dt))
    s = seg - seg.mean()
    up = int(np.sum((s[:-1] <= 0) & (s[1:] > 0)))
    return float(max(up, 1) / (seg.size * dt))


def window_amplitude(raw: np.ndarray, sensor_noise_uE: float = SENSOR_NOISE_UE,
                     form_factor: float = FORM_FACTOR) -> np.ndarray:
    """窗内各测点的等效峰值应变 [µε]。

    用二阶原点矩 E[ε²] 而非 max-min 或方差:
      * max-min 在噪声与信号同量级时严重上偏 (实测 +20%), 且无法修正;
      * 方差会去掉脉冲的直流分量 (锯齿 mean = peak/2), 使峰值被低估 2 倍。
    E[ε²] 可精确扣除已知仪器噪声方差:

        a = FORMFACTOR · sqrt( E[ε²] - σ_noise² ),   FORMFACTOR = sqrt(3)

    锯齿脉冲 E[shape²] = 1/3 与 FORMFACTOR 一一对应, 故 E[a] ≈ 周期峰值
    (即 1.011·F, 1% 的周期峰值随机性偏差, 远小于观测噪声)。见 tests。
    """
    raw = np.asarray(raw, dtype=float)
    ms = np.mean(raw ** 2, axis=0)
    return float(form_factor) * np.sqrt(np.maximum(ms - sensor_noise_uE ** 2, 1e-12))


def window_features(raw: np.ndarray, dt: float, main_sensor: int,
                    freq_buffer: Optional[np.ndarray] = None,
                    n_buf: int = FREQ_BUFFER_WINDOWS,
                    sensor_noise_uE: float = SENSOR_NOISE_UE) -> Dict[str, object]:
    """把一个时间窗的原始应变时序压成观测 (幅值向量 + 挤压频率)。"""
    raw = np.asarray(raw, dtype=float)
    amp = window_amplitude(raw, sensor_noise_uE)
    buf = raw[:, main_sensor] if freq_buffer is None else \
        np.concatenate([freq_buffer, raw[:, main_sensor]])
    buf = buf[-n_buf * raw.shape[0]:]
    return {"amp": amp, "f_obs": estimate_frequency(buf, dt), "buffer": buf}


# 兼容旧名
def window_observation(raw, dt, main_sensor=2, sensor_noise_uE=SENSOR_NOISE_UE):
    feat = window_features(raw, dt, main_sensor, sensor_noise_uE=sensor_noise_uE)
    return {"amp": feat["amp"], "f_obs": feat["f_obs"]}


# ----------------------------------------------------------------------------
# 前向模型 (粒子滤波 / 批处理共用)
# ----------------------------------------------------------------------------
class ForwardModel:
    """θ -> (各测点半极差 [µε], 挤压频率 [Hz])。"""

    def __init__(self, girder: HullGirder, table: StrainTransferTable,
                 obs_sigma: float = 0.20, freq_sigma_rel: float = 0.06):
        self.girder = girder
        self.table = table
        self.obs_sigma = obs_sigma
        self.freq_sigma_rel = freq_sigma_rel

    def predict(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        th = np.atleast_2d(theta)
        F = np.exp(th[:, 0])
        f = np.exp(th[:, 1])
        x = th[:, 2] * self.girder.L
        t_k = self.table(x)                                        # (n, ns)
        daf = dynamic_amplification(f, self.girder.f_n, self.girder.zeta)
        amp = PEAK_FACTOR * daf[:, None] * t_k * (F / 1e6)[:, None]  # µε
        return {"amp": amp, "f": f}

    def log_likelihood(self, theta: np.ndarray, obs_amp: np.ndarray,
                       obs_f: np.ndarray, temper: float = 1.0) -> np.ndarray:
        """log p(y_1..T | θ) · temper。obs_amp (T, ns), obs_f (T,)。"""
        pred = self.predict(theta)
        la = np.log(np.maximum(pred["amp"], 1e-9))
        lf = np.log(np.maximum(pred["f"], 1e-9))
        y_a = np.log(np.maximum(obs_amp, 1e-9))                    # (T, ns)
        y_f = np.log(np.maximum(obs_f, 1e-9))                      # (T,)
        # 传播律: loga_k = log a_k(θ) + e
        ra = (y_a[None, :, :] - la[:, None, :]) / self.obs_sigma   # (n, T, ns)
        rf = np.log(y_f / lf[:, None]) / self.freq_sigma_rel       # (n, T)
        ll = -0.5 * (ra ** 2).sum(axis=(1, 2)) - 0.5 * (rf ** 2).sum(axis=1)
        return temper * ll

    def loglik_from_means(self, theta: np.ndarray, mean_log_amp: np.ndarray,
                          mean_log_f: float, n_steps: int,
                          temper: float = 1.0) -> np.ndarray:
        """由观测的"时间均值统计量"精确计算 T 步总对数似然 (O(N))。

        前向模型与时间无关, 故
            Σ_t (log y_tk - log h_k)² = T·(mean_t log y_tk - log h_k)² + const
        常数项(观测自身的时序方差)与 θ 无关, 可略去。这是粒子滤波 MCMC 复
        兴 (resample-move) 的热路径: 每步 O(N) 而非 O(N·T)。
        """
        pred = self.predict(theta)
        la = np.log(np.maximum(pred["amp"], 1e-12))            # (N, ns)
        lf = np.log(np.maximum(pred["f"], 1e-12))              # (N,)
        ra = (np.asarray(mean_log_amp)[None, :] - la) / self.obs_sigma
        rf = (np.asarray(mean_log_f) - lf) / self.freq_sigma_rel
        return temper * (-0.5 * n_steps * (ra ** 2).sum(axis=1) - 0.5 * n_steps * rf ** 2)
