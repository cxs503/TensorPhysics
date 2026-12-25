"""冰载荷数字孪生在线贝叶斯校准模块 (TensorPhysics, 结构性能/冰区航行域)。

自 ship-performance-platform 的 ``backend/modules/ice_load_twin`` 移植核心
5 文件 (structure / ice_load / bayes / fatigue / twin), 并新增
``field_monitoring`` —— 现场监测数据验证面 (m35094 素材缺口单):

- 报告 #846 的验证语料是理想化合成记录 (单一静态冰况、零传感器偏置、无丢窗);
- ``field_monitoring`` 在传感器层注入已声明的现场缺陷 (逐测点标定偏置、
  慢漂移、Bernoulli 丢窗、非平稳冰况切换), 用同一物理链生成真值已知的
  "现场型" 监测记录, 在线孪生逐窗更新并与真值逐项计分, 同时以未校准
  先验中位数为基线对照。

诚实边界: 现场型记录是合成替代 (synthetic field surrogate), 不是真实 HSMS
数据; 它验证孪生在字段缺陷下的优雅退化, 不验证对实船的绝对精度 (WITHHELD)。

公开接口:
    HullGirder / StrainTransferTable / dynamic_amplification   结构模型
    IceLoadPrior / strain_histories / ForwardModel             冰载荷参数化 + 前向模型
    ParticleFilter / batch_posterior / kl_divergence_kde       在线/批处理贝叶斯
    FatigueAssessment / rainflow_ranges / miner_damage         疲劳
    IceLoadDigitalTwin / run_full_verification                 数字孪生与验收
    IceState / FieldScenario / default_field_scenario          现场监测场景
    generate_field_record / run_field_validation               现场记录生成与验证
"""

from .bayes import (PFConfig, ParticleFilter, batch_posterior, gaussian_kde_logpdf,
                    kl_divergence_gaussian, kl_divergence_kde, kl_estimator_floor,
                    systematic_resample)
from .fatigue import (DEFAULT_SN, FatigueAssessment, SNCurve, bendat_narrowband_damage,
                      miner_damage, operation_advice, rainflow_damage, rainflow_ranges,
                      turning_points)
from .field_monitoring import (FieldScenario, IceState, default_field_scenario,
                               generate_field_record, run_field_validation)
from .ice_load import (FORM_FACTOR, HALF_RANGE, PEAK_FACTOR, SENSOR_NOISE_UE, ForwardModel,
                       IceLoadPrior, estimate_frequency, ice_load_history,
                       strain_histories, window_amplitude, window_features,
                       window_observation)
from .structure import (E_STEEL, HullGirder, StrainTransferTable,
                        analytic_simply_supported_moment, dynamic_amplification)
from .twin import IceLoadDigitalTwin, TwinConfig, run_full_verification

__all__ = [
    # structure
    "E_STEEL", "HullGirder", "StrainTransferTable",
    "analytic_simply_supported_moment", "dynamic_amplification",
    # ice load
    "FORM_FACTOR", "HALF_RANGE", "PEAK_FACTOR", "SENSOR_NOISE_UE",
    "ForwardModel", "IceLoadPrior", "estimate_frequency", "ice_load_history",
    "strain_histories", "window_amplitude", "window_features", "window_observation",
    # bayes
    "PFConfig", "ParticleFilter", "batch_posterior", "gaussian_kde_logpdf",
    "kl_divergence_gaussian", "kl_divergence_kde", "kl_estimator_floor",
    "systematic_resample",
    # fatigue
    "DEFAULT_SN", "FatigueAssessment", "SNCurve", "bendat_narrowband_damage",
    "miner_damage", "operation_advice", "rainflow_damage", "rainflow_ranges",
    "turning_points",
    # twin
    "IceLoadDigitalTwin", "TwinConfig", "run_full_verification",
    # field monitoring (m35094)
    "IceState", "FieldScenario", "default_field_scenario",
    "generate_field_record", "run_field_validation",
]
