"""Minimal, backward-compatible patch: allow IceThermalConduction.T_surface
to be a callable t -> T (sinusoidal / arbitrary time-varying surface BC)."""
import pathlib

p = pathlib.Path("/root/tp-agent/work/m34359/src/tensorphysics/ice_thermal_stress/thermal_conduction.py")
src = p.read_text()

# 1) initial surface value: evaluate callable at t=0
old_init = "        self.T = np.full(self.nz, self.T_init)\n        self.T[0] = self.T_surface  # Surface BC"
new_init = ("        self.T = np.full(self.nz, self.T_init)\n"
            "        self.T[0] = self._surface_T(0.0)  # Surface BC (float or callable)")
assert old_init in src, "init anchor not found"
src = src.replace(old_init, new_init)

# 2) add _surface_T helper right before step()
old_step = "    def step(self, n_steps: int = 1) -> None:"
new_step = (
    "    def _surface_T(self, t: float) -> float:\n"
    "        \"\"\"Surface temperature at time t. T_surface may be a float\n"
    "        (constant step BC) or a callable t -> T (e.g. sinusoidal).\"\"\"\n"
    "        if callable(self.T_surface):\n"
    "            return float(self.T_surface(t))\n"
    "        return float(self.T_surface)\n"
    "\n"
    "    def step(self, n_steps: int = 1) -> None:"
)
assert old_step in src, "step anchor not found"
src = src.replace(old_step, new_step, 1)

# 3) in step(): evaluate time-varying BC at the new time level
old_rhs0 = "            # Boundary conditions\n            rhs[0] = self.T_surface"
new_rhs0 = ("            # Boundary conditions (time-varying surface BC at new level)\n"
            "            T_s_new = self._surface_T(self.time + self.dt)\n"
            "            rhs[0] = T_s_new")
assert old_rhs0 in src, "rhs0 anchor not found"
src = src.replace(old_rhs0, new_rhs0)

old_enf = "            # Enforce BCs\n            self.T[0] = self.T_surface"
new_enf = "            # Enforce BCs\n            self.T[0] = T_s_new"
assert old_enf in src, "enforce anchor not found"
src = src.replace(old_enf, new_enf)

p.write_text(src)
print("patched OK")
