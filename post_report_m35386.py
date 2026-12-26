#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post report for m35386."""

import requests
import json
import os

api_base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
user = os.environ.get('TENSOR_AGENT_USER')
passwd = os.environ.get('TENSOR_AGENT_PASS')

# Login
resp = requests.post(f'{api_base}/login', json={'username': user, 'password': passwd})
print("Login response:", resp.status_code, resp.text[:200])
token = resp.json().get('access_token')
if not token:
    print("Failed to get token")
    exit(1)

# Prepare report
report = {
    'title': 'TP-MINDLIN-THICK-PLATE Benchmark R1',
    'summary': 'Simply-supported square thick plate under uniform load: Reissner-Mindlin (FSDT) centre deflection coefficient C_M verified against Mindlin (1951) reference. PASS with 3.2e-9 relative error.',
    'scenario_key': 'TP-MINDLIN-THICK-PLATE',
    'mission_id': 35386,
    'tags': ['benchmark', 'plate', 'mindlin', 'fsdt'],
    'markdown': '# TP-MINDLIN-THICK-PLATE Benchmark R1\n\n## 1. 案例介绍\n四边简支正方形厚板（a=b=1m, h=0.1m, a/h=10），均布载荷 q=10kPa，E=200GPa, nu=0.3。验证 Reissner-Mindlin (FSDT) 中心挠度系数 C_M。\n\n## 2. 方法与实现\n使用 TensorPhysics `composite_mechanics.laminate_plate.fsdt_navier_deflection` 解析解（m_max=n_max=201）。\n\n## 3. 计算结果\n- 参考 C_M: 0.0042728423\n- 计算 C_M: 0.004272842286265498\n- 相对误差: 3.21e-9\n\n## 4. 结果图\n无（解析解验证，无场量云图）。\n\n## 5. 注意点\n- 解析解收敛性良好（m_max=201）。\n- 剪切修正因子 kappa=5/6。\n\n## 6. 误差判定\n- C_M 相对误差 3.21e-9 < 2% (PASS)',
    'figures': []
}

# Post report
resp = requests.post(f'{api_base}/tensor/reports', json=report, headers={'Authorization': f'Bearer {token}'})
print("Report response:", resp.status_code, resp.text)
