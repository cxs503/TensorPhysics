"""
船体梁结构模型 —— 冰载荷数字孪生的应变-载荷传递函数 (Strain-Load Transfer Function)
================================================================================

物理表述
--------
船体总纵弯曲用 Euler-Bernoulli 梁单元有限元离散:

    EI w''''(x) = q(x)          (x ∈ [0, L], 两端简支: w(0)=w(L)=0)

冰载荷被参数化为作用在 [a1, a2] 区间上的均布压力合力 F (即冰挤压接触区的
合力), 分布集度 q = F/(a2-a1)。FE 求解得到节点位移 [w, θ], 由单元形函数
二阶导数得到曲率 κ(x), 进而:

    M(x) = EI κ(x),      ε(x) = κ(x) · y

其中 y 为测点至中和轴的距离 (甲板为正, 船底为负)。测点为船体应力监测系统
(HSMS) 的应变计站位, 因此 ε 是可测的物理量。

动力放大 (DAF)
--------------
冰挤压是准静态过程但存在周期性破碎, 激励频率 f 接近船体梁垂向二节点固有
频率 f_n 时响应被放大。单自由度放大系数:

    DAF(f) = 1 / sqrt( (1-r^2)^2 + (2 ζ r)^2 ),   r = f / f_n

f_n 由结构参数直接导出 (不是拟合值):

    f_n = (π / (2 L^2)) · sqrt(EI / m)

m 为单位长度质量 (含附连水), ζ 为船体梁垂向弯曲阻尼比 (0.5%~2%, 取 1.5%)。

验证
----
FE 弯矩与简支梁解析解逐点比对 (见 tests: test_fe_moment_matches_analytic_*)。
组集/求解为真实有限元: 4 点 Gauss 积分一致节点载荷, 直接法求解。
"""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

E_STEEL = 2.1e11  # Pa, 船用钢弹性模量


# ----------------------------------------------------------------------------
# 梁单元核
# ----------------------------------------------------------------------------
def _hermite(Le: float, xi: np.ndarray) -> np.ndarray:
    """Hermite 形函数 (4, n)。"""
    return np.array([
        1.0 - 3.0 * xi ** 2 + 2.0 * xi ** 3,
        Le * (xi - 2.0 * xi ** 2 + xi ** 3),
        3.0 * xi ** 2 - 2.0 * xi ** 3,
        Le * (-xi ** 2 + xi ** 3),
    ])


def _hermite_d2(Le: float, xi: np.ndarray) -> np.ndarray:
    """Hermite 形函数对 s 的二阶导数 (4, n)。"""
    return np.array([
        (-6.0 + 12.0 * xi),
        Le * (-4.0 + 6.0 * xi),
        (6.0 - 12.0 * xi),
        Le * (-2.0 + 6.0 * xi),
    ]) / Le ** 2


def _k_elem(Le: float, EI: float) -> np.ndarray:
    return (EI / Le ** 3) * np.array([
        [12.0, 6.0 * Le, -12.0, 6.0 * Le],
        [6.0 * Le, 4.0 * Le ** 2, -6.0 * Le, 2.0 * Le ** 2],
        [-12.0, -6.0 * Le, 12.0, -6.0 * Le],
        [6.0 * Le, 2.0 * Le ** 2, -6.0 * Le, 4.0 * Le ** 2],
    ])


_GAUSS_XI = np.array([0.0694318442029737, 0.3300094782075719,
                      0.6699905217924281, 0.9305681557970263])
_GAUSS_W = np.array([0.1739274225687269, 0.3260725774312731,
                     0.3260725774312731, 0.1739274225687269])


@dataclass
class HullGirder:
    """船体梁 FE 模型 (冰区加强型油船/散货船量级参数)。"""

    L: float = 200.0            # m  垂线间长
    B: float = 32.0             # m  型宽
    D: float = 18.0             # m  型深
    T: float = 12.0             # m  吃水
    I: float = 200.0            # m^4 中横剖面惯性矩
    y_deck: float = 11.0        # m  甲板测点距中和轴
    y_keel: float = -7.0        # m  船底测点距中和轴
    E: float = E_STEEL
    n_elem: int = 100
    mass_per_length: float = 90.0e3   # kg/m 含附连水
    zeta: float = 0.015               # 船体梁垂向弯曲阻尼比
    # 测点: (名称, x[m], y[m])
    sensors: List[Tuple[str, float, float]] = field(default=None)

    def __post_init__(self):
        self.Le = self.L / self.n_elem
        self.n_node = self.n_elem + 1
        self.ndof = 2 * self.n_node
        if self.sensors is None:
            self.sensors = [
                ("G1_deck_L/4", 0.25 * self.L, self.y_deck),
                ("G2_deck_L/2", 0.50 * self.L, self.y_deck),
                ("G3_deck_3L/4", 0.75 * self.L, self.y_deck),
                ("G4_keel_L/2", 0.50 * self.L, self.y_keel),
                # 艏部甲板测点: 冰载荷位置可辨识性的关键 (见 README "可辨识性"),
                # 载荷位于其后时 M(x) 与载荷位置强相关 (0.75L~0.87L 变化 >2 倍)
                ("G5_deck_fore_0.98L", 0.98 * self.L, self.y_deck),
            ]
        self.K = self._assemble()
        self._free = self._free_dofs()
        self._Kff = self.K[np.ix_(self._free, self._free)]

    # -- 结构属性 -----------------------------------------------------------
    @property
    def EI(self) -> float:
        return self.E * self.I

    @property
    def f_n(self) -> float:
        """船体梁垂向二节点固有频率 [Hz] (由 EI 与质量分布导出)。"""
        return float((np.pi / (2.0 * self.L ** 2)) * np.sqrt(self.EI / self.mass_per_length))

    # -- 有限元 -------------------------------------------------------------
    def _assemble(self) -> np.ndarray:
        K = np.zeros((self.ndof, self.ndof))
        ke = _k_elem(self.Le, self.EI)
        for e in range(self.n_elem):
            idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
            K[np.ix_(idx, idx)] += ke
        return K

    def _free_dofs(self) -> np.ndarray:
        fixed = {0, 2 * self.n_elem}  # 两端简支: w 约束, 转角自由
        return np.array([d for d in range(self.ndof) if d not in fixed])

    def load_vector(self, a1: float, a2: float, total_load: float) -> np.ndarray:
        """区间 [a1, a2] 上总合力 total_load [N] 的一致节点载荷 (Gauss 积分)。"""
        a1 = max(0.0, float(a1))
        a2 = min(self.L, float(a2))
        if a2 <= a1:
            raise ValueError("载荷区间无效: a2 必须大于 a1")
        q = total_load / (a2 - a1)
        F = np.zeros(self.ndof)
        e_lo = int(np.floor(a1 / self.Le))
        e_hi = int(np.floor((a2 - 1e-12) / self.Le))
        for e in range(e_lo, min(e_hi, self.n_elem - 1) + 1):
            x0, x1 = e * self.Le, (e + 1) * self.Le
            lo, hi = max(a1, x0), min(a2, x1)
            if hi <= lo:
                continue
            # 把 [lo, hi] 映射到单元的 [xi_lo, xi_hi]
            xi_lo, xi_hi = (lo - x0) / self.Le, (hi - x0) / self.Le
            xi = xi_lo + (xi_hi - xi_lo) * _GAUSS_XI
            jac = (xi_hi - xi_lo) * self.Le               # dx = jac * dxi
            N = _hermite(self.Le, xi)                     # (4, ngp)
            fe = (N * (q * jac * _GAUSS_W)).sum(axis=1)
            idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
            F[idx] += fe
        return F

    def solve(self, a1: float, a2: float, total_load: float) -> np.ndarray:
        """静力求解, 返回全局位移向量 u (w, θ)。"""
        F = self.load_vector(a1, a2, total_load)
        u = np.zeros(self.ndof)
        u[self._free] = np.linalg.solve(self._Kff, F[self._free])
        return u

    def curvature(self, x: float, u: np.ndarray) -> float:
        """测点 x 处曲率 κ [1/m], 中拱(sagging)为正: κ = -w''(x)。

        FE 位移取 w 向下为正, 故 w'' 与中拱弯矩反号; 该符号约定与解析式
        `analytic_simply_supported_moment` (中拱为正) 一致。
        """
        x = min(max(float(x), 0.0), self.L - 1e-12)
        e = int(np.floor(x / self.Le))
        e = min(e, self.n_elem - 1)
        xi = (x - e * self.Le) / self.Le
        d2N = _hermite_d2(self.Le, np.array([xi]))
        ue = u[[2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]]
        return float(-(d2N[:, 0] * ue).sum())

    def moment(self, x: float, u: np.ndarray) -> float:
        """弯矩 M(x) = EI κ(x) [N·m]。"""
        return self.EI * self.curvature(x, u)

    def strain(self, x: float, y: float, u: np.ndarray) -> float:
        """应变 [-]: ε = -κ(x)·y (y 为测点至中和轴距离, 甲板正/船底负)。

        中拱时甲板(y>0)受压 ε<0, 船底受拉 ε>0 —— 与梁理论一致。
        """
        return -self.curvature(x, u) * y

    # -- 传递函数 -----------------------------------------------------------
    def unit_strain_transfer(self, x_ice: float, l_ice: float = 3.0,
                             load: float = 1.0e6) -> np.ndarray:
        """单位冰载荷 (默认 1 MN) 在 x_ice 处作用时各测点应变幅值 [µε]。"""
        u = self.solve(x_ice - 0.5 * l_ice, x_ice + 0.5 * l_ice, load)
        return np.array([abs(self.strain(x, y, u)) * 1e6
                         for (_, x, y) in self.sensors])

    def reaction_left(self, a1: float, a2: float, total_load: float) -> float:
        """左支座反力 (用于平衡校核)。"""
        F = self.load_vector(a1, a2, total_load)
        # 对节点 0 取矩: R_left = Σ (nodal force_i * (1 - x_i/L)) ... 用静力平衡:
        # R_left + R_right = total_load, R_right 由对 z 轴取矩得
        xs = np.arange(self.n_node) * self.Le
        w_forces = F[0::2]
        R_right = float((w_forces * xs).sum() / self.L)
        return total_load - R_right

    def support_reactions(self, a1: float, a2: float, total_load: float) -> Tuple[float, float]:
        R_l = self.reaction_left(a1, a2, total_load)
        return R_l, total_load - R_l


def analytic_simply_supported_moment(x: np.ndarray, a1: float, a2: float,
                                     total_load: float, L: float) -> np.ndarray:
    """简支梁在 [a1, a2] 均布载荷下的解析弯矩 (验证基准)。"""
    x = np.asarray(x, dtype=float)
    l = a2 - a1
    q = total_load / l
    a_m = 0.5 * (a1 + a2)
    R_l = total_load * (L - a_m) / L
    R_r = total_load - R_l
    M = np.where(x <= a1, R_l * x,
                 np.where(x < a2, R_l * x - 0.5 * q * (x - a1) ** 2, R_r * (L - x)))
    return M


def dynamic_amplification(f, f_n: float, zeta: float = 0.015):
    """SDOF 动力放大系数 (标量或数组)。"""
    r = np.asarray(f, dtype=float) / f_n
    return 1.0 / np.sqrt((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)


class StrainTransferTable:
    """把 x_ice -> 应变传递函数制成表并线性插值 (在线滤波的热路径)。

    FE 每次求解约 400 DOF, 在线粒子滤波每步需 N=1000 次前向计算; 传递函数只
    依赖 x_ice, 故预表 + 插值, 误差 << 观测噪声。
    """

    def __init__(self, girder: HullGirder, x_frac_min: float = 0.55,
                 x_frac_max: float = 0.99, n: int = 161, l_ice: float = 3.0):
        self.girder = girder
        self.l_ice = l_ice
        self.x_min = x_frac_min * girder.L
        self.x_max = x_frac_max * girder.L
        self.xs = np.linspace(self.x_min, self.x_max, n)
        self.eps = np.array([girder.unit_strain_transfer(x, l_ice) for x in self.xs])

    def __call__(self, x_ice) -> np.ndarray:
        """返回 (n_sensors, ...) 的应变传递 [µε/MN], 支持数组 x_ice。"""
        x = np.atleast_1d(np.asarray(x_ice, dtype=float))
        out = np.empty((x.size, self.eps.shape[1]))
        for k in range(self.eps.shape[1]):
            out[:, k] = np.interp(x, self.xs, self.eps[:, k])
        return out if np.ndim(x_ice) else out[0]