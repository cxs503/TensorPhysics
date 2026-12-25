"""
结构响应预测与疲劳损伤累积 (冰载荷数字孪生的下游)
==================================================

链条
----
后验参数 θ -> 载荷峰值/频率 -> 名义应变幅 -> 名义应力幅 -> 热点应力幅 (SCF)
-> S-N 曲线 (DNV-RP-C203 曲线 D, 空气中) -> Palmgren-Miner 损伤累积
-> 损伤率 dD/dt 与剩余疲劳寿命。

S-N 曲线 (DNV-RP-C203, 曲线 D, 空气中, 双斜率)
    N = a1 Δσ^-m1,  m1 = 3,  log10 a1 = 12.164   (N ≤ 1e7)
    N = a2 Δσ^-m2,  m2 = 5,  log10 a2 = 15.606   (N > 1e7)
    拐点在 Δσ = 52.62 MPa, N = 1e7 (曲线在拐点连续: a2 = 1e7·52.62^5 = 4.03e15)。

雨流计数
--------
ASTM E1049 三点法的标准实现, 用于把时间历程压成 (幅值, 次数) 直方图;
窄带高斯过程的雨流损伤与 Bendat 解析式比对 (tests 中验证):
    D_bendat = (ν0 T / a) (2√2 σ)^m Γ(1 + m/2)
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0


# ----------------------------------------------------------------------------
# S-N 曲线
# ----------------------------------------------------------------------------
@dataclass
class SNCurve:
    """双斜率 S-N 曲线。Δσ 单位 MPa。"""

    log_a1: float = 12.164
    m1: float = 3.0
    log_a2: float = 15.606
    m2: float = 5.0
    knee_cycles: float = 1.0e7
    name: str = "DNV-RP-C203 D in air"

    def cycles_to_failure(self, delta_sigma_MPa) -> np.ndarray:
        ds = np.maximum(np.asarray(delta_sigma_MPa, dtype=float), 1e-6)
        n1 = 10.0 ** self.log_a1 * ds ** (-self.m1)
        n2 = 10.0 ** self.log_a2 * ds ** (-self.m2)
        return np.where(n1 <= self.knee_cycles, n1, n2)


DEFAULT_SN = SNCurve()


def miner_damage(delta_sigma_MPa, n_cycles, sn: SNCurve = DEFAULT_SN) -> float:
    ds = np.atleast_1d(np.asarray(delta_sigma_MPa, dtype=float))
    n = np.atleast_1d(np.asarray(n_cycles, dtype=float))
    if ds.size != n.size:
        raise ValueError("delta_sigma 与 n_cycles 长度不一致")
    return float(np.sum(n / sn.cycles_to_failure(ds)))


# ----------------------------------------------------------------------------
# 雨流计数
# ----------------------------------------------------------------------------
def turning_points(x: np.ndarray) -> np.ndarray:
    """提取局部极值序列 (去掉单调段中间点)。

    注意 (m9326 修复): 数字化/量化信号的峰值常为**平顶** (相邻两点等值), 此时平台
    两侧斜率之积 = 0, 三点法 "斜率变号" 判据不成立, 真实峰谷会被整段丢弃 (损伤被
    低估)。故先折叠平台 (相邻等值点只保留最后一个) 再判极值。
    """
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return x
    x = x[np.concatenate([np.diff(x) != 0, [True]])]
    if x.size < 3:
        return x
    dx = np.diff(x)
    keep = np.concatenate([[True], (dx[1:] * dx[:-1]) < 0, [True]])
    tp = x[keep]
    # 去掉等值平台造成的重复
    if tp.size > 2:
        m = np.concatenate([[True], np.diff(tp) != 0])
        tp = tp[m]
    return tp


def rainflow_ranges(x: np.ndarray) -> np.ndarray:
    """ASTM E1049 三点法雨流计数, 返回每次循环的应力/应变范围数组。"""
    x = turning_points(x)
    stack = []
    ranges = []
    for val in x:
        stack.append(val)
        while len(stack) >= 3:
            r1 = abs(stack[-2] - stack[-3])
            r2 = abs(stack[-1] - stack[-2])
            if r2 < r1:
                ranges.append(r1)
                del stack[-3:-1]
            else:
                break
    # 残余半循环按整循环计入 (偏保守, 见局限说明)
    for k in range(len(stack) - 1):
        ranges.append(abs(stack[k + 1] - stack[k]))
    out = np.asarray(ranges, dtype=float)
    return out[out > 1e-12]        # 丢弃数值零 (单调段残留)


def rainflow_damage(series: np.ndarray, sn: SNCurve = DEFAULT_SN) -> float:
    r = rainflow_ranges(series)
    return miner_damage(r, np.ones_like(r), sn)


def bendat_narrowband_damage(sigma: float, nu0: float, duration: float,
                             sn: SNCurve = DEFAULT_SN) -> float:
    """窄带高斯过程 (Rayleigh 幅值) 的解析疲劳损伤 (Bendat)。σ 为应力标准差。"""
    from math import gamma
    a = 10.0 ** sn.log_a1
    s_rms = 2.0 * np.sqrt(2.0) * sigma
    return float(nu0 * duration / a * s_rms ** sn.m1 * gamma(1.0 + sn.m1 / 2.0))


# ----------------------------------------------------------------------------
# 冰致疲劳评估
# ----------------------------------------------------------------------------
@dataclass
class FatigueAssessment:
    """由名义应力时程 (或等效常幅块) 评估冰致疲劳。"""

    scf_hotspot: float = 2.5          # 冰带肘板/纵骨贯穿孔等细节的应力集中系数
    sn: SNCurve = field(default_factory=lambda: SNCurve())

    def hotspot_range(self, nominal_stress_range_MPa):
        return np.asarray(nominal_stress_range_MPa, dtype=float) * self.scf_hotspot

    def damage_rate(self, nominal_stress_range_MPa, cycles_per_second) -> float:
        """常幅等效块的损伤率 dD/dt [1/s] (支持数组广播: 后验逐样本计算)。"""
        ds_hot = self.hotspot_range(nominal_stress_range_MPa)
        n_fail = self.sn.cycles_to_failure(ds_hot)
        rate = np.asarray(cycles_per_second, dtype=float) / n_fail
        return rate if rate.ndim else float(rate)

    def remaining_life_years(self, damage_rate_per_s: float,
                             accumulated_damage: float = 0.0) -> float:
        if damage_rate_per_s <= 0:
            return float("inf")
        return float((1.0 - accumulated_damage) / damage_rate_per_s / SECONDS_PER_YEAR)

    def assess_from_history(self, stress_series_MPa: np.ndarray, dt: float,
                            accumulated_damage: float = 0.0) -> Dict[str, float]:
        """直接对名义应力时序做雨流计数 + Miner 累积。"""
        ranges = rainflow_ranges(stress_series_MPa)
        duration = len(stress_series_MPa) * dt
        dmg = miner_damage(self.hotspot_range(ranges), np.ones_like(ranges), self.sn)
        rate = dmg / duration if duration > 0 else 0.0
        return {"damage": dmg, "duration_s": duration,
                "damage_rate_per_s": rate,
                "cycle_count": int(ranges.size),
                "mean_range_MPa": float(ranges.mean()) if ranges.size else 0.0,
                "remaining_life_years": self.remaining_life_years(rate, accumulated_damage)}


def operation_advice(F_median: float, damage_rate_per_s: float,
                     remaining_life_years: float, design_ice_force: float = 12.0e6,
                     life_threshold_years: float = 5.0) -> Dict[str, object]:
    """把后验与疲劳评估翻译成操作建议 (规则显式, 无隐藏阈值)。"""
    actions = []
    level = "normal"
    F_MN = F_median / 1e6
    if F_MN > design_ice_force / 1e6:
        actions.append({
            "action": "reduce_speed",
            "reason": f"后验冰载荷中位数 {F_MN:.1f} MN 超过设计冰载 "
                      f"{design_ice_force/1e6:.1f} MN",
        })
        level = "warning"
    if remaining_life_years < life_threshold_years:
        actions.append({
            "action": "reduce_speed_or_alter_course",
            "reason": f"冰致疲劳剩余寿命 {remaining_life_years:.1f} a < 阈值 "
                      f"{life_threshold_years:.1f} a (损伤率 {damage_rate_per_s:.2e} 1/s)",
        })
        level = "alarm" if remaining_life_years < 0.5 * life_threshold_years else "warning"
    if not actions:
        actions.append({"action": "continue",
                        "reason": f"载荷与损伤率在阈值内 (F={F_MN:.1f} MN, "
                                  f"剩余寿命 {remaining_life_years:.1f} a)"})
    return {"level": level, "actions": actions}