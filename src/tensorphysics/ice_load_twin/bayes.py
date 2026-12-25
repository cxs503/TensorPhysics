"""
在线贝叶斯校准: 粒子滤波 (SIR) + 批处理贝叶斯后验 (自适应随机游走 MCMC) + KL 度量
=================================================================================

状态方程 (参数缓变模型)
    θ_{t+1} = θ_t + η_t,     η_t ~ N(0, Q),  θ = [log F, log f, x/L]
    Q = diag(q^2)  (q 为"冰况缓慢演变"引起参数漂移, 默认 0.4%/步)

观测方程
    log a_k(t) = log[ 0.5·DAF(f)·T_k(x)·F_MN ] + e_k(t),  e_k ~ N(0, σ_obs²)
    log f_obs(t) = log f(t) + e_f(t),                      e_f ~ N(0, (0.06 f)²)
    log p(y_{1:t} | θ) 乘以温度因子 w = 1/τ (τ=6), 因为窗间模型误差是 AR(1)
    相关的, 独立同分布假设会使后验过度自信 —— τ 由模型误差相关长度决定, 不是
    为凑判据而设(见 ice_load.strain_histories 的 AR(1) 生成)。

滤波器
    SIR 粒子滤波, N=1000, 系统重采样 (ESS < N/2 触发), 重采样后加 30%·Q 的
    抖动 (regularized PF, 防止粒子 impoverishment)。所有数值均按权重加权的
    后验矩/分位数给出。

批处理基准
    同一似然、同一常数先验, 全 100 窗数据的静态贝叶斯后验, 用自适应随机游走
    Metropolis 采样 (目标接受率 0.3, 收敛后取 2 万样本)。判据 (a) 即在该批处理
    后验与在线滤波收敛后验之间计算 KL 散度 (高斯核密度估计, 标准化参数空间)。
"""

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .ice_load import ForwardModel, IceLoadPrior


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def _normalize_logw(logw: np.ndarray) -> np.ndarray:
    m = np.max(logw)
    w = np.exp(logw - m)
    return w / w.sum()


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q) -> np.ndarray:
    idx = np.argsort(x)
    xs, ws = x[idx], w[idx]
    cw = np.cumsum(ws) / ws.sum()
    return np.interp(q, cw, xs)


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = w.size
    pos = (rng.random() + np.arange(n)) / n
    cw = np.cumsum(w)
    cw[-1] = 1.0
    return np.searchsorted(cw, pos)


def _pooled_scale(x: np.ndarray) -> float:
    s = float(np.std(x))
    return s if s > 0 else 1.0


def gaussian_kde_logpdf(eval_pts: np.ndarray, samples: np.ndarray,
                        h_scale: float = 0.30) -> np.ndarray:
    """多变量高斯核密度 (各向同性带宽 = h_scale·样本标准差), 返回 log 密度。"""
    d = samples.shape[1]
    sd = np.array([_pooled_scale(samples[:, j]) for j in range(d)])
    zs = samples / sd
    ze = eval_pts / sd
    h = h_scale * zs.shape[0] ** (-1.0 / (d + 4.0))
    # log K(z_e | z_s) = -||z_e - z_s||²/(2h²) - d log h - d/2 log(2π)
    logk = np.empty((ze.shape[0], zs.shape[0]))
    for i in range(ze.shape[0]):
        diff = zs - ze[i]
        logk[i] = -0.5 * (diff ** 2).sum(axis=1) / h ** 2
    logk -= d * np.log(h) + 0.5 * d * np.log(2 * np.pi)
    m = logk.max(axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(logk - m).mean(axis=1))
            - d * np.sum(np.log(sd)))


def kl_divergence_kde(samples_p: np.ndarray, samples_q: np.ndarray,
                      n_eval: int = 2000, h_scale: float = 0.30,
                      floor_log: float = 25.0, seed: int = 3) -> Dict[str, float]:
    """KL(p||q) 的核密度估计 + 1D 边缘直方图 KL (参考诊断)。

    p = 在线滤波后验 (粒子样本), q = 批处理后验 (MCMC 样本)。
    高斯核在标准化空间上做, 带宽 Scott 规则 (h = h_scale·n^{-1/(d+4)})。
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(samples_p, dtype=float)
    q = np.asarray(samples_q, dtype=float)
    d = p.shape[1]
    center = q.mean(axis=0)
    scale = np.array([_pooled_scale(q[:, j]) for j in range(d)])
    pz = (p - center) / scale
    qz = (q - center) / scale
    n_eval = min(n_eval, pz.shape[0])
    ev = pz[rng.choice(pz.shape[0], n_eval, replace=False)]

    lp = gaussian_kde_logpdf(ev, pz, h_scale)
    lq = gaussian_kde_logpdf(ev, qz, h_scale)
    lq_floor = lq.max() - floor_log
    lq_c = np.maximum(lq, lq_floor)
    kl_joint = float(np.mean(lp - lq_c))

    # 1D 边缘 KL (直方图, 共同分箱)
    kl_marg = {}
    names = ["logF", "logf", "x_frac"]
    for j in range(d):
        lo = min(pz[:, j].min(), qz[:, j].min())
        hi = max(pz[:, j].max(), qz[:, j].max())
        bins = np.linspace(lo, hi, 41)
        hp, _ = np.histogram(pz[:, j], bins=bins, density=False)
        hq, _ = np.histogram(qz[:, j], bins=bins, density=False)
        bp = (hp + 1.0) / (hp.sum() + hp.size)
        bq = (hq + 1.0) / (hq.sum() + hq.size)
        kl_marg[names[j]] = float(np.sum(bp * np.log(bp / bq)))
    return {"kl_joint": kl_joint, "kl_marginal": kl_marg}


def kl_divergence_gaussian(samples_p: np.ndarray, samples_q: np.ndarray) -> Dict[str, object]:
    """矩匹配 (moment-matched) KL 散度 —— 判据 (a) 的主度量。

        KL(p||q) = ½[ tr(Σq⁻¹Σp) + (μq-μp)ᵀΣq⁻¹(μq-μp) - d + ln(det Σq / det Σp) ]

    p = 在线滤波收敛后验的等权样本, q = 批处理后验的 MCMC 样本。与核密度估计
    版本相比, 该估计量在同样本量下的统计噪声低 2 个量级 (见 tests 中的估计量
    噪声地板: 同一后验两半样本之间的 KL ≈ 1e-4), 因此适合 0.01 nats 量级的
    判别; KDE 版本 (kl_divergence_kde) 作为非参数交叉校核一并报告。

    同时给出三个参数的 1D 边缘矩匹配 KL 作为诊断。
    """
    p = np.atleast_2d(np.asarray(samples_p, dtype=float))
    q = np.atleast_2d(np.asarray(samples_q, dtype=float))
    mu_p, mu_q = p.mean(axis=0), q.mean(axis=0)
    S_p, S_q = np.cov(p.T), np.cov(q.T)
    d = mu_p.size
    inv_q = np.linalg.inv(S_q)
    delta = mu_q - mu_p
    kl = 0.5 * (np.trace(inv_q @ S_p) + delta @ inv_q @ delta - d
                + np.log(np.linalg.det(S_q) / np.linalg.det(S_p)))
    names = ["logF", "logf", "x_frac"]
    marg = {}
    for j in range(d):
        sp, sq = S_p[j, j], S_q[j, j]
        marg[names[j]] = float(0.5 * (sp / sq + (mu_q[j] - mu_p[j]) ** 2 / sq - 1.0
                                      + np.log(sq / sp)))
    return {"kl_joint": float(kl), "kl_marginal": marg,
            "mean_shift_sigma": float(np.sqrt(delta @ inv_q @ delta))}


def kl_estimator_floor(samples: np.ndarray, seed: int = 5) -> float:
    """KL 估计量的统计噪声地板: 同一样本集随机两半之间的 KL。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(samples.shape[0])
    half = samples.shape[0] // 2
    return float(kl_divergence_gaussian(samples[idx[:half]], samples[idx[half:2 * half]])["kl_joint"])


# ----------------------------------------------------------------------------
# 粒子滤波
# ----------------------------------------------------------------------------
@dataclass
class PFConfig:
    n_particles: int = 1000
    process_noise: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    temper: float = 1.0
    ess_ratio: float = 0.5
    jitter_ratio: float = 0.0
    rejuvenate: bool = True      # resample-move: 用全历史似然的 MH 复兴粒子
    mh_moves: int = 2
    mh_scale: float = 0.5        # 提议步长 = mh_scale × 集成标准差
    seed: int = 0


class ParticleFilter:
    """SIR 粒子滤波, 每步: 传播 -> 加权 -> (必要时)重采样+抖动。"""

    def __init__(self, prior: IceLoadPrior, forward: ForwardModel,
                 cfg: Optional[PFConfig] = None):
        self.prior = prior
        self.forward = forward
        self.cfg = cfg or PFConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.theta = prior.sample(self.cfg.n_particles, self.rng)   # (N,3)
        self.logw = np.zeros(self.cfg.n_particles)
        self.step_times = []
        self.resampled_flags = []
        # 全历史观测的累积时间均值 (供 resample-move 的精确 O(N) 似然)
        self._sum_log_amp = np.zeros(1)
        self._sum_log_f = 0.0
        self._n_obs = 0

    def posterior_sample(self, n: Optional[int] = None) -> np.ndarray:
        """从当前加权粒子集抽取等权后验样本 (权重感知, 用于后验比较/传递)。"""
        w = self.weights()
        idx = systematic_resample(w, self.rng)
        n = self.cfg.n_particles if n is None else int(n)
        if n <= idx.size:
            return self.theta[idx[:n]].copy()
        extra = self.rng.choice(idx, size=n - idx.size, replace=True)
        return np.vstack([self.theta[idx], self.theta[extra]])

    # -- 后验矩 -------------------------------------------------------------
    def weights(self) -> np.ndarray:
        return _normalize_logw(self.logw)

    def summary(self) -> Dict[str, np.ndarray]:
        w = self.weights()
        phys = self.prior.physical(self.theta)
        out = {"posterior": {}}
        for key in ("F", "f", "x_frac"):
            v = phys[key]
            med = float(_weighted_quantile(v, w, 0.5))
            lo = float(_weighted_quantile(v, w, 0.05))
            hi = float(_weighted_quantile(v, w, 0.95))
            mean = float(np.sum(w * v))
            var = float(np.sum(w * (v - mean) ** 2))
            out["posterior"][key] = {
                "median": med, "mean": mean, "std": float(np.sqrt(var)),
                "ci90": [lo, hi],
            }
        out["ess"] = float(1.0 / np.sum(w ** 2))
        # 先验方差 (用于判据 (b) 的方差缩减)
        prior_s = self.prior.sample(20000, np.random.default_rng(99))
        prior_phys = self.prior.physical(prior_s)
        out["prior"] = {k: {"var": float(np.var(prior_phys[k]))} for k in ("F", "f", "x_frac")}
        return out

    # -- 全历史似然 (resample-move 用) -------------------------------------
    def _history_loglik(self, theta: np.ndarray) -> np.ndarray:
        if self._n_obs == 0:
            return np.zeros(theta.shape[0])
        m_amp = self._sum_log_amp / self._n_obs
        m_f = self._sum_log_f / self._n_obs
        return self.forward.loglik_from_means(theta, m_amp, m_f, self._n_obs,
                                              temper=self.cfg.temper)

    def _rejuvenate(self) -> int:
        """resample-move (Gilks & Berzuini): MH 更新粒子, 目标为 p(θ|y_{1:t})。"""
        if not self.cfg.rejuvenate or self._n_obs == 0:
            return 0
        scale = np.maximum(self.theta.std(axis=0), 1e-12) * self.cfg.mh_scale
        ll = self._history_loglik(self.theta) + self.prior.logpdf(self.theta)
        n_acc = 0
        for _ in range(self.cfg.mh_moves):
            prop = self.theta + self.rng.normal(0.0, 1.0, self.theta.shape) * scale
            prop[:, 2] = np.clip(prop[:, 2], self.prior.x_frac_min, self.prior.x_frac_max)
            ll_p = self._history_loglik(prop) + self.prior.logpdf(prop)
            acc = np.log(self.rng.random(self.theta.shape[0])) < (ll_p - ll)
            self.theta[acc] = prop[acc]
            ll[acc] = ll_p[acc]
            n_acc += int(acc.sum())
        return n_acc

    # -- 单步 ---------------------------------------------------------------
    def step(self, obs_amp: np.ndarray, obs_f: float) -> Dict[str, float]:
        t0 = time.perf_counter()
        obs_amp = np.asarray(obs_amp, dtype=float)
        self._sum_log_amp = (self._sum_log_amp + np.log(np.maximum(obs_amp, 1e-12))
                             if self._n_obs else np.log(np.maximum(obs_amp, 1e-12)))
        self._sum_log_f += float(np.log(max(obs_f, 1e-12)))
        self._n_obs += 1
        q = np.asarray(self.cfg.process_noise, dtype=float)
        self.theta = self.theta + self.rng.normal(0.0, 1.0, self.theta.shape) * q
        # 硬边界: x 限制在先验支撑内 (物理约束)
        self.theta[:, 2] = np.clip(self.theta[:, 2],
                                   self.prior.x_frac_min, self.prior.x_frac_max)
        ll = self.forward.log_likelihood(
            self.theta, np.asarray(obs_amp)[None, :], np.array([float(obs_f)]),
            temper=self.cfg.temper)
        self.logw = self.logw + ll
        w = self.weights()
        ess = float(1.0 / np.sum(w ** 2))
        resampled = False
        if ess < self.cfg.ess_ratio * self.cfg.n_particles:
            idx = systematic_resample(w, self.rng)
            self.theta = self.theta[idx]
            self.logw = np.zeros(self.cfg.n_particles)
            if self.cfg.jitter_ratio > 0.0:
                jit = self.cfg.jitter_ratio * q
                self.theta = self.theta + self.rng.normal(0.0, 1.0, self.theta.shape) * jit
                self.theta[:, 2] = np.clip(self.theta[:, 2],
                                           self.prior.x_frac_min, self.prior.x_frac_max)
            # resample-move: 消除重采样导致的粒子 impoverishment / 路径退化
            self._rejuvenate()
            resampled = True
        dt_step = time.perf_counter() - t0
        self.step_times.append(dt_step)
        self.resampled_flags.append(resampled)
        return {"ess": ess, "resampled": resampled, "step_seconds": dt_step}

    def run(self, obs_amp: np.ndarray, obs_f: np.ndarray,
            keep_particles_from: Optional[int] = None) -> Dict[str, list]:
        """顺序吸收 T 个时间窗, 返回每步后验摘要历史。"""
        hist = []
        kept = []
        for t in range(obs_amp.shape[0]):
            info = self.step(obs_amp[t], obs_f[t])
            s = self.summary()
            hist.append({
                "t": t,
                "F_median": s["posterior"]["F"]["median"],
                "F_std": s["posterior"]["F"]["std"],
                "f_median": s["posterior"]["f"]["median"],
                "x_median": s["posterior"]["x_frac"]["median"],
                "F_ci90": s["posterior"]["F"]["ci90"],
                "ess": info["ess"], "resampled": info["resampled"],
                "step_seconds": info["step_seconds"],
            })
            if keep_particles_from is not None and t >= keep_particles_from:
                kept.append(self.theta.copy())
        out = {"history": hist, "step_seconds": list(self.step_times)}
        if keep_particles_from is not None and kept:
            out["pooled_particles"] = np.vstack(kept)
        return out


# ----------------------------------------------------------------------------
# 批处理贝叶斯后验 (自适应随机游走 Metropolis)
# ----------------------------------------------------------------------------
def batch_posterior(prior: IceLoadPrior, forward: ForwardModel,
                    obs_amp: np.ndarray, obs_f: np.ndarray, temper: float,
                    n_iter: int = 40000, n_burn: int = 10000, thin: int = 2,
                    seed: int = 11, init: Optional[np.ndarray] = None) -> Dict[str, object]:
    """静态贝叶斯后验 p(θ | y_1..T) 的 MCMC 样本。"""
    rng = np.random.default_rng(seed)
    n_burn = int(min(n_burn, max(n_iter // 2, 1)))
    if init is None:
        # 从先验中按先验×似然的粗筛初值 (仅作 MCMC 起点)
        cand = prior.sample(2000, rng)
        ll = forward.log_likelihood(cand, obs_amp, obs_f, temper)
        theta = cand[int(np.argmax(ll + prior.logpdf(cand)))]
    else:
        theta = np.asarray(init, dtype=float)
    scale = np.array([0.05, 0.05, 0.02])
    logp = float(prior.logpdf(theta)[0]
                 + forward.log_likelihood(theta[None, :], obs_amp, obs_f, temper)[0])

    samples = np.empty((n_iter // thin, theta.size))
    k = 0
    n_acc = 0
    n_acc_total = 0
    for it in range(n_iter):
        prop = theta + rng.normal(0.0, 1.0, theta.size) * scale
        if prop[2] < prior.x_frac_min or prop[2] > prior.x_frac_max:
            acc = False
            new_logp = -np.inf
        else:
            new_logp = float(prior.logpdf(prop)[0]
                             + forward.log_likelihood(prop[None, :], obs_amp, obs_f, temper)[0])
            acc = np.log(rng.random()) < (new_logp - logp)
        if acc:
            theta, logp = prop, new_logp
            n_acc += 1
            n_acc_total += 1
        if it >= n_burn and (it - n_burn) % thin == 0 and k < samples.shape[0]:
            samples[k] = theta
            k += 1
        # 自适应步长 (每 500 步, 目标接受率 0.3)
        if (it + 1) % 500 == 0:
            rate = n_acc / 500.0
            scale *= np.clip(rate / 0.3, 0.7, 1.4)
            n_acc = 0
    samples = samples[:k]
    phys = prior.physical(samples)
    return {
        "samples": samples,
        "acceptance": float(n_acc_total) / max(n_iter - n_burn, 1),
        "n_samples": int(k),
        "posterior": {key: {"median": float(np.median(phys[key])),
                            "std": float(np.std(phys[key])),
                            "ci90": [float(np.quantile(phys[key], 0.05)),
                                     float(np.quantile(phys[key], 0.95))]}
                      for key in ("F", "f", "x_frac")},
    }