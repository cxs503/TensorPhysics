"""Generate figures for shallow water squat & bank effect verification report."""
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import io
import os

from tensorphysics.shallow_water import squat_max, vantorre_fy, eryuzlu_cs

# Reference vessel
L = 294.0
B = 45.5
T = 14.5
Cb = 0.82
rho = 1025.0
G = 9.81

os.makedirs('artifacts/m34734/figures', exist_ok=True)

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

# Figure 1: Squat vs V^2
fig1, ax1 = plt.subplots(figsize=(6, 4))
speeds = np.linspace(2.0, 10.0, 50)
squats = [squat_max(L, B, T, Cb, v, 20.0).squat_max_m for v in speeds]
ax1.plot(speeds**2, squats, 'b-', label='Eryuzlu squat')
ax1.plot(speeds**2, [eryuzlu_cs(Cb, L/B) * v2 / (G * (20.0 - T)) for v2 in speeds], 'r--', label='Analytical')
ax1.set_xlabel('V² (m²/s²)')
ax1.set_ylabel('Squat (m)')
ax1.set_title('Squat vs Velocity Squared (h=20m)')
ax1.legend()
ax1.grid(True)
fig1.tight_layout()
b64_1 = fig_to_base64(fig1)
plt.close(fig1)

# Figure 2: F_y vs d_bank
fig2, ax2 = plt.subplots(figsize=(6, 4))
d_banks = np.linspace(50.0, 200.0, 50)
fys = [vantorre_fy(L, B, T, 5.14, rho, d).fy_n for d in d_banks]
ax2.plot(d_banks, fys, 'g-')
ax2.set_xlabel('d_bank (m)')
ax2.set_ylabel('F_y (N)')
ax2.set_title('Bank Effect Lateral Force vs Distance')
ax2.grid(True)
fig2.tight_layout()
b64_2 = fig_to_base64(fig2)
plt.close(fig2)

# Figure 3: Safety Envelope
fig3, ax3 = plt.subplots(figsize=(6, 4))
V_safe = 5.14 / 2.0
V_danger = 5.14
squat_safe = squat_max(L, B, T, Cb, V_safe, 20.0).squat_max_m
squat_danger = squat_max(L, B, T, Cb, V_danger, 20.0).squat_max_m
ax3.scatter([V_safe, V_danger], [squat_safe, squat_danger], c=['green', 'red'], s=100, zorder=5)
ax3.axhline(y=0.05, color='k', linestyle='--', label='Clearance limit')
ax3.set_xlabel('Speed (m/s)')
ax3.set_ylabel('Squat (m)')
ax3.set_title('Safety Envelope: Squat vs Speed')
ax3.legend()
ax3.grid(True)
fig3.tight_layout()
b64_3 = fig_to_base64(fig3)
plt.close(fig3)

# Save figures
for i, b64 in enumerate([b64_1, b64_2, b64_3], 1):
    with open(f'artifacts/m34734/figures/fig{i}.png', 'wb') as f:
        f.write(base64.b64decode(b64))

print("Figures generated successfully.")
print(f"Fig 1: {len(b64_1)} chars")
print(f"Fig 2: {len(b64_2)} chars")
print(f"Fig 3: {len(b64_3)} chars")
