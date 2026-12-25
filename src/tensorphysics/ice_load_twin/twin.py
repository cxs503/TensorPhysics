"""
冰载荷数字孪生: 在线贝叶斯校准的统一入口
========================================

一条数据链:
    应变监测时序 (每窗 8 s)
      -> 特征提取 (等效半极差幅值 + 滞回上升沿频率, 5 窗拖尾缓冲)
      -> 粒子滤波更新冰载荷参数后验 (F, f, x_ice)
      -> 结构响应预测 (后验 -> 各测点应变幅 / 名义应力 / 热点应力)
      -> 疲劳损伤率与剩余寿命 (DNV-RP-C203 D 曲线 + Miner)
      -> 操作建议 (减速/改航/继续)

设计约束: 每窗单步更新必须 < 1 s (N=1000 粒子, CPU 单核), 故传递函数预表 +
向量化似然; 实测步时见 `ParticleFilter.step_times`。
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .bayes import (PFConfig, ParticleFilter, batch_posterior, kl_divergence_gaussian,
                    kl_divergence_kde, kl_estimator_floor)
from .fatigue import DEFAULT_SN, FatigueAssessment, operation_advice
from .ice_load import (FORM_FACTOR, PEAK_FACTOR, SENSOR_NOISE_UE, ForwardModel,
                       IceLoadPrior, estimate_frequency, strain_histories,
                       window_amplitude, window_features)
from .structure import HullGirder, StrainTransferTable

E_STEEL = 2.1e11
MPA_PER_UE = 0.21      # 1 µε 应变 = E·1e-6 = 2.1e5 Pa = 0.21 MPa (E=210 GPa)


@dataclass
class TwinConfig:
    n_particles: int = 4000
    # 静态冰况 (验证算例): 无过程噪声 —— 目标为静态后验 p(θ|y_{1:t})。
    # 冰况漂移跟踪: 置 process_noise>0 (见 tests 的 drift 用例)。
    process_noise: tuple = (0.0, 0.0, 0.0)
    temper: float = 1.0
    rejuvenate: bool = True
    mh_moves: int = 2
    obs_sigma: float = 0.20
    freq_sigma_rel: float = 0.06
    jitter_ratio: float = 0.3
    l_ice: float = 3.0
    scf_hotspot: float = 2.5
    design_ice_force: float = 12.0e6
    life_threshold_years: float = 5.0
    accumulated_damage: float = 0.0
    sensor_noise_uE: float = SENSOR_NOISE_UE
    freq_buffer_windows: int = 5
    seed: int = 0


class IceLoadDigitalTwin:
    """在线冰载荷校准 + 结构响应/疲劳预测。"""

    def __init__(self, girder: Optional[HullGirder] = None,
                 prior: Optional[IceLoadPrior] = None,
                 config: Optional[TwinConfig] = None):
        self.girder = girder or HullGirder()
        self.prior = prior or IceLoadPrior()
        self.cfg = config or TwinConfig()
        self.table = StrainTransferTable(self.girder,
                                         x_frac_min=self.prior.x_frac_min,
                                         x_frac_max=self.prior.x_frac_max,
                                         l_ice=self.cfg.l_ice)
        self.forward = ForwardModel(self.girder, self.table,
                                    obs_sigma=self.cfg.obs_sigma,
                                    freq_sigma_rel=self.cfg.freq_sigma_rel)
        self.pf = ParticleFilter(self.prior, self.forward, PFConfig(
            n_particles=self.cfg.n_particles,
            process_noise=tuple(self.cfg.process_noise),
            temper=self.cfg.temper, jitter_ratio=self.cfg.jitter_ratio,
            rejuvenate=self.cfg.rejuvenate, mh_moves=self.cfg.mh_moves,
            seed=self.cfg.seed))
        self.fatigue = FatigueAssessment(scf_hotspot=self.cfg.scf_hotspot)
        self.main_sensor = int(np.argmax(
            self.table(np.array([0.85 * self.girder.L]))[0]))
        self.n_updates = 0
        self._freq_buf = np.zeros(0)
        self._prior_sd = self._prior_scale()

    # -- 先验尺度 (判据 (b) 用, 与滤波器状态无关) ---------------------------
    def _prior_scale(self) -> Dict[str, float]:
        samp = self.prior.sample(20000, np.random.default_rng(99))
        phys = self.prior.physical(samp)
        return {k: float(np.var(phys[k])) for k in ("F", "f", "x_frac")}

    # -- 状态 ---------------------------------------------------------------
    def _wmedian(self, x: np.ndarray, w: np.ndarray):
        o = np.argsort(x)
        xs, ws = x[o], w[o]
        cw = np.cumsum(ws) / ws.sum()
        return (float(np.interp(0.5, cw, xs)),
                [float(np.interp(0.05, cw, xs)), float(np.interp(0.95, cw, xs))])

    def state(self) -> Dict[str, object]:
        """当前后验下的完整数字孪生状态 (载荷/响应/疲劳/建议)。"""
        w = self.pf.weights()
        s = self.pf.summary()
        pred = self.forward.predict(self.pf.theta)
        amp = pred["amp"]                                   # (N, ns) µε
        sensors = self.girder.sensors

        amp_stats = []
        for k in range(amp.shape[1]):
            med, ci = self._wmedian(amp[:, k], w)
            amp_stats.append({
                "sensor": sensors[k][0], "x_m": sensors[k][1], "y_m": sensors[k][2],
                "amp_uE_median": med, "amp_uE_ci90": ci,
            })

        f_draw = pred["f"]
        eps_main = amp[:, self.main_sensor]
        sigma_a = MPA_PER_UE * eps_main                     # MPa 名义应力幅
        nominal_range = 2.0 * sigma_a
        hot_range = self.fatigue.hotspot_range(nominal_range)
        rate = np.asarray(self.fatigue.damage_rate(nominal_range, f_draw))
        rate_med, rate_ci = self._wmedian(rate, w)
        life = self.fatigue.remaining_life_years(rate_med, self.cfg.accumulated_damage)

        advice = operation_advice(
            F_median=s["posterior"]["F"]["median"], damage_rate_per_s=rate_med,
            remaining_life_years=life, design_ice_force=self.cfg.design_ice_force,
            life_threshold_years=self.cfg.life_threshold_years)

        return {
            "n_updates": self.n_updates,
            "posterior": s["posterior"],
            "ess": s["ess"],
            "prediction": {
                "sensor_strain_amp_uE": amp_stats,
                "main_sensor": sensors[self.main_sensor][0],
                "nominal_stress_range_MPa": float(np.median(nominal_range)),
                "hotspot_stress_range_MPa": float(np.median(hot_range)),
            },
            "fatigue": {
                "damage_rate_per_s": rate_med,
                "damage_rate_ci90": rate_ci,
                "remaining_life_years": life,
                "sn_curve": DEFAULT_SN.name,
                "scf_hotspot": self.cfg.scf_hotspot,
            },
            "advice": advice,
        }

    # -- 在线更新 -----------------------------------------------------------
    def update(self, raw_window: np.ndarray, dt: float) -> Dict[str, object]:
        """吸收一个时间窗的原始应变时序 (n_samples, n_sensors), 返回孪生状态。"""
        feat = window_features(np.asarray(raw_window, dtype=float), dt,
                               main_sensor=self.main_sensor,
                               freq_buffer=self._freq_buf,
                               n_buf=self.cfg.freq_buffer_windows,
                               sensor_noise_uE=self.cfg.sensor_noise_uE)
        self._freq_buf = feat["buffer"]
        info = self.pf.step(feat["amp"], feat["f_obs"])
        self.n_updates += 1
        out = self.state()
        out["observation"] = {
            "amp_uE": np.asarray(feat["amp"]).tolist(),
            "f_obs_Hz": float(feat["f_obs"]),
            "ess": info["ess"], "resampled": info["resampled"],
            "step_seconds": info["step_seconds"],
        }
        return out

    # -- 端到端算例 ---------------------------------------------------------
    def run_synthetic_case(self, theta_true: np.ndarray, n_steps: int = 100,
                           win_seconds: float = 8.0, dt: float = 0.05,
                           seed: int = 7, keep_from: Optional[int] = None,
                           model_err_sigma: float = 0.0
                           ) -> Dict[str, object]:
        """合成应变数据 -> 在线校准 -> 预测, 返回判据所需的全部量。

        model_err_sigma = 传递函数模型误差 (AR(1)) 的标准差:
          0.0  验证算例 (模型正确指定, 判据 a-d 用);
          0.18 失配鲁棒性算例 (tests 单独考核, 预期后验宽度与位置偏移变大)。
        """
        data = strain_histories(theta_true, self.prior, self.girder, self.table,
                                n_steps=n_steps, win_seconds=win_seconds, dt=dt,
                                seed=seed, sensor_noise_uE=self.cfg.sensor_noise_uE,
                                model_err_sigma=model_err_sigma)
        n_per_win = int(round(win_seconds / dt))
        hist, kept = [], []
        for t in range(n_steps):
            seg = data["raw"][t * n_per_win:(t + 1) * n_per_win, :]
            feat = window_features(seg, dt, main_sensor=data["main_sensor"],
                                   freq_buffer=self._freq_buf,
                                   n_buf=self.cfg.freq_buffer_windows,
                                   sensor_noise_uE=self.cfg.sensor_noise_uE)
            self._freq_buf = feat["buffer"]
            info = self.pf.step(feat["amp"], feat["f_obs"])
            self.n_updates += 1
            s = self.pf.summary()
            hist.append({
                "t": t,
                "F_median": s["posterior"]["F"]["median"],
                "F_std": s["posterior"]["F"]["std"],
                "f_median": s["posterior"]["f"]["median"],
                "f_std": s["posterior"]["f"]["std"],
                "x_median": s["posterior"]["x_frac"]["median"],
                "x_std": s["posterior"]["x_frac"]["std"],
                "F_ci90": s["posterior"]["F"]["ci90"],
                "ess": info["ess"], "step_seconds": info["step_seconds"],
                "resampled": info["resampled"],
                "obs_amp": np.asarray(feat["amp"]).tolist(),
                "obs_f": float(feat["f_obs"]),
            })
            if keep_from is not None and t >= keep_from:
                # 等权后验样本 (权重感知), 供后验比较/批处理 KL 判据
                kept.append(self.pf.posterior_sample())
        out = {
            "history": hist,
            "final_state": self.state(),
            "data": {k: v for k, v in data.items() if k != "raw"},
            "truth": data["truth"],
        }
        if keep_from is not None and kept:
            out["pooled_particles"] = np.vstack(kept)
        return out

    def batch_reference(self, obs_amp: np.ndarray, obs_f: np.ndarray,
                        init: Optional[np.ndarray] = None,
                        n_iter: int = 40000) -> Dict[str, object]:
        return batch_posterior(self.prior, self.forward, obs_amp, obs_f,
                               temper=self.cfg.temper, init=init, n_iter=n_iter)


def run_full_verification(theta_true: Optional[np.ndarray] = None,
                          n_steps: int = 100, seed_data: int = 7,
                          keep_from: int = 90, mcmc_iter: int = 80000,
                          config: Optional[TwinConfig] = None) -> Dict[str, object]:
    """跑完 5 条机器可算判据 (a)-(e 见 tests), 返回结构化结果。

    短算例保护: 当 ``keep_from >= n_steps`` (例如 HTTP ``/run-case`` 传
    ``n_steps=5`` 而默认 ``keep_from=90``) 时全部时间窗都会被跳过, 池化粒子为
    空, ``np.vstack([])`` 抛 ``ValueError`` → HTTP 500。此时把 ``keep_from``
    收敛到 ``n_steps // 2``; 正常算例 (``n_steps=100, keep_from=90``) 的行为
    不变。若池化样本仍不足 32 个, KL 判据退化为 ``None`` 并在
    ``criteria["a_note"]`` 中说明, 其余判据照常给出。
    """
    prior = IceLoadPrior()
    keep_from = int(keep_from)
    if keep_from >= int(n_steps):
        keep_from = max(0, int(n_steps) // 2)
    if theta_true is None:
        theta_true = prior.theta_from_physical(F=9.5e6, f=0.22, x_frac=0.87)
    twin = IceLoadDigitalTwin(prior=prior, config=config)
    res = twin.run_synthetic_case(theta_true, n_steps=n_steps, seed=seed_data,
                                  keep_from=keep_from, model_err_sigma=0.0)
    hist = res["history"]
    truth = res["truth"]
    prior_var = twin._prior_sd

    # (a) KL: 在线收敛后验 (第 keep_from 步起池化粒子) vs 批处理后验
    obs_amp = np.array([h["obs_amp"] for h in hist])
    obs_f = np.array([h["obs_f"] for h in hist])
    # 批处理参考: 初值由先验×似然粗筛得到 (不以滤波均值为初值, 避免链被困)
    batch = twin.batch_reference(obs_amp, obs_f, n_iter=mcmc_iter)
    pooled = res.get("pooled_particles")
    if pooled is not None and pooled.shape[0] >= 32:
        kl = kl_divergence_gaussian(pooled, batch["samples"])
        kl_kde = kl_divergence_kde(pooled, batch["samples"], n_eval=1500, h_scale=0.6)
        a_note = None
    else:
        kl = kl_kde = None
        a_note = ("pooled samples insufficient for KL criterion "
                  f"(n={0 if pooled is None else pooled.shape[0]}, need >= 32): "
                  "increase n_steps")

    # (b) 100 步后参数后验方差缩减 (相对先验方差)
    last = hist[-1]
    var_red = {
        "F": 1.0 - last["F_std"] ** 2 / prior_var["F"],
        "f": 1.0 - last["f_std"] ** 2 / prior_var["f"],
        "x_frac": 1.0 - last["x_std"] ** 2 / prior_var["x_frac"],
    }

    # (c) 实时性
    steps = np.array([h["step_seconds"] for h in hist])

    # (d) 端到端: 冰载荷预测误差 + 各测点应变幅预测误差
    F_post = last["F_median"]
    err_F = abs(F_post - truth["F"]) / truth["F"]
    pred_amp = np.array([s["amp_uE_median"] for s in
                         res["final_state"]["prediction"]["sensor_strain_amp_uE"]])
    true_amp = (PEAK_FACTOR * truth["daf"] * (truth["F"] / 1e6)
                * np.asarray(truth["transfer_uE_per_MN"]))
    err_amp = np.abs(pred_amp - true_amp) / true_amp

    return {
        "truth": {k: (float(v) if np.ndim(v) == 0 else np.asarray(v).tolist())
                  for k, v in truth.items()},
        "final_state": res["final_state"],
        "history": hist,
        "criteria": {
            # (a) 主度量: 矩匹配 KL (p=在线收敛后验, q=批处理后验)
            "a_kl_divergence_joint": None if kl is None else float(kl["kl_joint"]),
            "a_kl_divergence_marginal": (None if kl is None else
                                         {k: float(v) for k, v in kl["kl_marginal"].items()}),
            "a_mean_shift_sigma": None if kl is None else float(kl["mean_shift_sigma"]),
            "a_kl_kde_crosscheck": None if kl_kde is None else float(kl_kde["kl_joint"]),
            "a_kl_estimator_floor": float(kl_estimator_floor(batch["samples"])),
            "a_note": a_note,
            "a_pass": bool(kl is not None and kl["kl_joint"] < 0.01),
            "b_variance_reduction_frac": {k: float(v) for k, v in var_red.items()},
            "b_pass": bool(min(var_red.values()) >= 0.80),
            "c_max_step_seconds": float(steps.max()),
            "c_mean_step_seconds": float(steps.mean()),
            "c_pass": bool(steps.max() < 1.0),
            "d_end_to_end_F_error_frac": float(err_F),
            "d_end_to_end_strain_error_frac": float(np.max(err_amp)),
            "d_pass": bool(err_F < 0.10 and float(np.max(err_amp)) < 0.10),
            "d_F_prediction_MN": float(F_post / 1e6),
            "d_F_true_MN": float(truth["F"] / 1e6),
        },
        "batch_posterior": batch["posterior"],
        "batch_acceptance": batch["acceptance"],
        "n_particles": twin.cfg.n_particles,
        "n_steps": n_steps,
        "mcmc_iter": mcmc_iter,
    }