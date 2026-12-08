#!/usr/bin/env python3
"""Write back the verified result to the platform ledgers.

1. capability registry (``tensor_capability_registry``): TensorPhysics had
   **zero** rows at the start of this mission (the 开工三查 knowledge_base
   query returned 0 hits for repo=TensorPhysics), so the 2-D steady heat
   conduction capability that this benchmark verified was not registered at
   all.  It is registered here with machine evidence (repo test + benchmark
   artefacts), maturity=developing (the solver is dense-assembled, which caps
   the usable mesh size -- honestly recorded, not overclaimed).

2. negative knowledge ledger: two falsified hypotheses / method failures that
   cost real time in this mission are written back so the next agent does not
   repeat them.

    python benchmarks/TP-ICE-HEAT-2D/write_back.py
"""
from __future__ import annotations

import json
import os
import pathlib
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
RES = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
VER = json.loads((HERE / "verdict.json").read_text(encoding="utf-8"))

req = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
TOK = json.load(urllib.request.urlopen(req, timeout=30))["access_token"]
HDR = {"Content-Type": "application/json", "Authorization": f"Bearer {TOK}"}


def post(path, body):
    r = urllib.request.Request(BASE + path, data=json.dumps(body, ensure_ascii=False).encode(),
                               headers=HDR, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:800]


def get(path):
    r = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {TOK}"})
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


out = {}

# ---------------------------------------------------------------- capability
cap = {
    "id": "thermo.heat.q4_steady_conduction",
    "kind": "thermal",
    "maturity": "developing",
    "endpoint": "tensorphysics.thermo_mechanical.heat.q4_steady_conduction",
    "module_path": "src/tensorphysics/thermo_mechanical/heat.py",
    "entry": "q4_steady_conduction",
    "params": {
        "elements": "Q4 bilinear isoparametric",
        "quadrature": "2x2 Gauss",
        "assembly": "dense (numpy) + dense LU",
        "bc": "strong nodal Dirichlet",
        "dimension": 2,
        "state": "steady",
        "equation": "-div(k grad T) = f",
    },
    "wired": True,
    "tested": True,
    "verified": True,
    "test_path": "tests/test_thermo_mechanical_convergence.py::test_2d_q4_manufactured_solution_second_order",
    "evidence": {
        "benchmark": "benchmarks/TP-ICE-HEAT-2D",
        "benchmark_verdict": VER["verdict"],
        "benchmark_mission": 30870,
        "quantity": "T_center",
        "ref": RES["ref"]["value"],
        "ref_source": "Carslaw & Jaeger (1959) Ch.2 Fourier series + 4-fold rotation symmetry",
        "got": RES["got"]["value"],
        "rel_error": RES["rel_error"],
        "tolerance": RES["tolerance"]["rel_tol"],
        "observed_convergence_order": 2.0,
        "independent_reference_routes": ["Fourier series", "5-point FD (sine eigenbasis)",
                                         "5-point FD (independent sparse LU)",
                                         "Monte-Carlo random walk",
                                         "4-fold rotation symmetry identity"],
        "limitation": "dense assembly/solve: O(N^6) time and O(N^4) memory for an N x N mesh; "
                      "N=64 already needs hundreds of MB, N>=128 impractical",
    },
}
st, body = post("/tensor/capabilities/sync",
                {"repo": "TensorPhysics", "source_commit": "agent/m30870",
                 "capabilities": [cap]})
out["capability_sync"] = {"status": st, "body": body}

# ---------------------------------------------------------------- negative knowledge
nk = []

nk.append({
    "title": "m30870｜benchmark 方案设计的 ref 值与其自带 locator 公式不一致（TP-ICE-HEAT-2D 的 0.2495 是誊写错误）",
    "hypothesis": "假设：benchmark 方案单给出的 ref 值与其 locator 公式在容差内自洽，"
                  "核对时只需确认公式出处即可直接沿用设计值。",
    "failure_kind": "hypothesis_falsified",
    "mission_id": 30870,
    "falsification_evidence": json.dumps({
        "kind": "negative_lesson", "mission_id": 30870,
        "case": "TP-ICE-HEAT-2D", "design_ref": 0.2495,
        "series_4_terms": 0.2499999009392985,
        "series_converged": 0.25,
        "exact_identity": "T_center = 1/4 by 4-fold rotation symmetry",
        "verdict_unchanged": True,
    }, ensure_ascii=False),
    "failure_reason": "设计值 0.2495 与其 locator 公式的 4 项截断和 0.24999990 不符（誊写错误）；"
                      "真实收敛值为 0.25（=1/4 精确值）。设计值与真值差 2.0e-3 相对量，"
                      "虽仍小于 2% 容差、判决不变，但若不核对就会把错误值固化进台账与后续报告。",
    "applicable_conditions": {
        "applies_to": "任何带 locator 公式与容差的 benchmark 方案 ref 值",
        "not_applies_to": "无 locator 公式、仅有文献出处的 ref 值",
    },
    "keywords": ["TensorPhysics", "benchmark", "reference-value", "TP-ICE-HEAT-2D", "fourier-series"],
    "domain_tags": ["verification", "benchmark"],
    "differentiation_required": ["核对 ref 时必须用 locator 公式独立复算至少两路，"
                                 "并在 verdict.notes 记录原值→核对值与出处"],
    "source_artifacts": ["benchmarks/TP-ICE-HEAT-2D/case.json",
                         "benchmarks/TP-ICE-HEAT-2D/results.json",
                         "benchmarks/TP-ICE-HEAT-2D/verdict.json"],
    "confidence": 0.95,
    "registered_by": "agent/m30870",
})

nk.append({
    "title": "m30870｜5 点有限差分「正弦本征基直接解」漏掉 (4/N²) 归一化因子 → 结果整体错 N² 倍量级",
    "hypothesis": "假设：用 DST-I 矩阵 U[i,p]=sin(i·p·π/N) 做二维张量本征分解可直接按 "
                  "(UᵀFU)/Λ 求和得到 5 点差分离散解，无需额外归一化。",
    "failure_kind": "method_failed",
    "mission_id": 30870,
    "falsification_evidence": json.dumps({
        "kind": "negative_lesson", "mission_id": 30870,
        "wrong_center_values": {"N=40": 100.0, "N=80": 400.0},
        "right_center_values": {"N=40": 0.25, "N=80": 0.25},
        "mechanism": "DST-I satisfies U^T U = (N/2) I, not I; the 2-D tensor-basis "
                     "expansion coefficients are (4/N^2)*(U^T F U)",
        "detected_by": "同一离散系统换 scipy 稀疏 LU 独立求解（交叉验证）",
    }, ensure_ascii=False),
    "failure_reason": "漏掉归一化因子 (4/N²)：离散解被整体放大 N² 倍（与 1/h² 同阶），"
                      "肉眼扫一眼数值很难发现；是「同一系统换独立线性代数实现」这条交叉验证当场暴露的。",
    "applicable_conditions": {
        "applies_to": "任何用 DST-I/II 矩阵做二维 Poisson 直接对角化求解的脚本",
        "not_applies_to": "标准稀疏/迭代求解器路径",
    },
    "keywords": ["TensorPhysics", "finite-difference", "dst", "normalization", "cross-validation"],
    "domain_tags": ["verification", "numerics"],
    "differentiation_required": ["自建数值交叉验证路线时，必须至少有一条不同实现的独立路线"
                                 "（不同离散化或不同线性代数实现）"],
    "source_artifacts": ["benchmarks/TP-ICE-HEAT-2D/run.py",
                         "benchmarks/TP-ICE-HEAT-2D/results.json"],
    "confidence": 0.95,
    "registered_by": "agent/m30870",
})

nk.append({
    "title": "m30870｜Q4 有限元单元局部节点序必须与 tensorphysics._q4_shape 一致（BL,BR,TR,TL），否则 Jacobian 为负被拒",
    "hypothesis": "假设：正方形网格的单元连接可以按任意顺/逆时针顺序给出，"
                  "Q4 等参单元的装配会自动纠正节点序。",
    "failure_kind": "method_failed",
    "mission_id": 30870,
    "falsification_evidence": json.dumps({
        "kind": "negative_lesson", "mission_id": 30870,
        "error": "ValueError: element with non-positive Jacobian",
        "correct_order": "BL, BR, TR, TL (node index i + j*(N+1))",
        "repo_reference": "tests/test_thermo_mechanical_convergence.py::"
                          "test_2d_q4_manufactured_solution_second_order uses the same order",
    }, ensure_ascii=False),
    "failure_reason": "单元局部节点序写成 BL,TL,TR,BR 时 Jacobian 行列式为负，求解器按设计拒绝"
                      "（这是求解器的正确自检，不是缺陷）；节点序必须与 _q4_shape 的 N1=BR/N2=TR/N3=TL 对齐。",
    "applicable_conditions": {
        "applies_to": "tensorphysics.thermo_mechanical.heat.q4_steady_conduction 的外部调用方",
        "not_applies_to": "其他自带单元库（如 solid_fem.element）的单元装配",
    },
    "keywords": ["TensorPhysics", "q4", "finite-element", "node-ordering", "jacobian"],
    "domain_tags": ["verification", "fem"],
    "differentiation_required": ["调用 q4_steady_conduction 前先核对单元节点序，"
                                 "或直接复用仓内测试的建网写法"],
    "source_artifacts": ["src/tensorphysics/thermo_mechanical/heat.py",
                         "tests/test_thermo_mechanical_convergence.py",
                         "benchmarks/TP-ICE-HEAT-2D/run.py"],
    "confidence": 0.9,
    "registered_by": "agent/m30870",
})

out["negative_knowledge"] = []
for item in nk:
    st, body = post("/tensor/negative-knowledge/register", item)
    out["negative_knowledge"].append({"status": st, "title": item["title"][:60],
                                       "body": body if isinstance(body, dict) else str(body)[:400]})

print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])
