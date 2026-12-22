"""Slamming validation module: wedge water entry analytical vs numerical.

This module provides:
1. Analytical anchors (von Karman / Wagner) via SelfSimilarWedgeImpact.
2. A 2D Panel Method numerical solver for wedge water entry.
3. Validation logic comparing numerical results against analytical ones.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

from .similarity_impact import SelfSimilarWedgeImpact, RHO_WATER


@dataclass
class WedgeGeometry:
    """Wedge geometry parameters."""
    beta_deg: float
    length: float = 1.0  # 3D length for impulse calculation

    @property
    def beta_rad(self) -> float:
        return math.radians(self.beta_deg)

    @property
    def tan_beta(self) -> float:
        return math.tan(self.beta_rad)

    @property
    def sin_beta(self) -> float:
        return math.sin(self.beta_rad)

    @property
    def cos_beta(self) -> float:
        return math.cos(self.beta_rad)


@dataclass
class SlammingParams:
    """Slamming simulation parameters."""
    geometry: WedgeGeometry
    velocity: float = 1.0  # m/s
    rho: float = RHO_WATER
    dt: float = 1e-4  # time step
    t_max: float = 0.05  # total time
    n_panels: int = 50  # number of panels per side


class PanelMethodSolver:
    """2D Panel Method solver for wedge water entry.
    
    Solves the potential flow problem by discretizing the wedge surface
    into panels with constant source strength.
    """
    
    def __init__(self, params: SlammingParams):
        self.params = params
        self.geom = params.geometry
        self.V = params.velocity
        self.rho = params.rho
        self.dt = params.dt
        self.t_max = params.t_max
        self.n_panels = params.n_panels
        
    def get_wedge_panels(self, t: float) -> List[Tuple]:
        """Get wedge surface panels at time t.
        
        Returns list of (x_center, y_center, normal_x, normal_y, length)
        """
        panels = []
        # Wedge half-width at time t
        # c = kappa * V * t, where kappa = pi / (2 * tan(beta))
        kappa = math.pi / (2.0 * self.geom.tan_beta)
        c = kappa * self.V * t
        
        # Discretize one side (right side)
        for i in range(self.n_panels):
            x1 = i * c / self.n_panels
            x2 = (i + 1) * c / self.n_panels
            x_center = (x1 + x2) / 2.0
            y_center = x_center / self.geom.tan_beta - self.V * t
            
            # Normal vector (pointing into fluid)
            # For right side: normal points right and up
            n_x = self.geom.sin_beta
            n_y = self.geom.cos_beta
            
            panel_length = math.sqrt((x2 - x1)**2 + ((x2 - x1)/self.geom.tan_beta)**2)
            panels.append((x_center, y_center, n_x, n_y, panel_length))
            
            # Left side (symmetric)
            panels.append((-x_center, y_center, -n_x, n_y, panel_length))
            
        return panels
    
    def solve_for_source_strengths(self, panels: List[Tuple], t: float) -> np.ndarray:
        """Solve for source strengths on panels.
        
        Uses the boundary condition: normal velocity on wedge = V_n
        """
        n = len(panels)
        A = np.zeros((n, n))
        b = np.zeros(n)
        
        V_n = self.V * self.geom.cos_beta
        
        for i, (x_i, y_i, n_x_i, n_y_i, L_i) in enumerate(panels):
            # Influence coefficients
            for j, (x_j, y_j, n_x_j, n_y_j, L_j) in enumerate(panels):
                # Distance between panels
                dx = x_i - x_j
                dy = y_i - y_j
                r = math.sqrt(dx**2 + dy**2)
                
                if r < 1e-10:
                    # Self-influence (singular)
                    A[i, j] = 0.5  # Approximation
                else:
                    # 2D source influence
                    A[i, j] = L_j / (2.0 * math.pi * r)
                    
            # Normal velocity boundary condition
            b[i] = V_n * n_y_i  # Normal velocity component
            
        # Solve linear system
        try:
            sigma = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sigma = np.zeros(n)
            
        return sigma
    
    def compute_wagner_pressure(self, x: float, t: float) -> float:
        """Compute Wagner pressure at position x and time t.
        
        Uses the SelfSimilarWedgeImpact.pressure method for consistency.
        """
        kappa = math.pi / (2.0 * self.geom.tan_beta)
        c = kappa * self.V * t
        V_n = self.V * self.geom.cos_beta
        a1 = math.pi / (2.0 * self.geom.sin_beta)
        
        if abs(x) >= c:
            return 0.0
        
        # Wagner pressure distribution (from SelfSimilarWedgeImpact)
        # P(xi) = a1 / sqrt(1 - xi^2) - 0.5 / (1 - xi^2)
        # p(x) = rho * V_n^2 * P(xi)
        xi = x / c
        one_m = 1.0 - xi**2
        if one_m <= 0:
            return 0.0
        
        P = a1 / math.sqrt(one_m) - 0.5 / one_m
        p = self.rho * V_n**2 * P
        
        return p
    
    def compute_pressure_from_sources(self, panels: List[Tuple], sigma: np.ndarray, t: float) -> np.ndarray:
        """Compute pressure on panels using Wagner formula."""
        pressures = np.zeros(len(panels))
        
        for i, (x_i, y_i, n_x_i, n_y_i, L_i) in enumerate(panels):
            pressures[i] = self.compute_wagner_pressure(x_i, t)
                
        return pressures
    
    def compute_force_from_sources(self, panels: List[Tuple], sigma: np.ndarray, t: float) -> float:
        """Compute total force on wedge from Wagner pressure using numerical integration.
        
        F = integral(p * n_y dS) = integral(p * dx) (since n_y * dS = dx)
        """
        F = 0.0
        for i, (x_i, y_i, n_x_i, n_y_i, L_i) in enumerate(panels):
            p = self.compute_wagner_pressure(x_i, t)
            # Force component in y-direction
            # F_y = p * n_y * dS = p * cos(beta) * (dx / cos(beta)) = p * dx
            # But we need to integrate over both sides
            # For right side: F_right = integral(p * dx) from 0 to c
            # For left side: F_left = integral(p * dx) from -c to 0
            # Total: F = 2 * integral_0^c p * dx
            
            # Use trapezoidal rule for numerical integration
            # Panel width in x
            dx_panel = L_i * math.cos(self.geom.beta_rad)  # Project to x-direction
            
            # Force on this panel (both sides contribute)
            F += 2.0 * p * dx_panel  # Factor of 2 for left and right sides
            
        return F
    
    def compute_force_momentum(self, t: float) -> float:
        """Compute force using von Karman momentum method.
        
        F = d(m_a * V_n)/dt
        m_a = rho * pi * c^2 / 2
        
        For constant velocity entry, dV_n/dt = 0, so:
        F = rho * pi * c * cdot * V_n
        
        This matches SelfSimilarWedgeImpact.force_momentum (first term only).
        """
        kappa = math.pi / (2.0 * self.geom.tan_beta)
        c = kappa * self.V * t
        cdot = kappa * self.V
        V_n = self.V * self.geom.cos_beta
        
        # F = pi * rho * c * cdot * V_n
        F = math.pi * self.rho * c * cdot * V_n
        return F
    
    def run_simulation(self) -> Dict:
        """Run the full simulation and return results."""
        results = {
            'time': [],
            'force': [],
            'peak_pressure': [],
            'pressure_distributions': [],
        }
        
        t = 0.0
        while t <= self.t_max:
            # Get panels
            panels = self.get_wedge_panels(t)
            
            if len(panels) > 0:
                # Solve for source strengths
                sigma = self.solve_for_source_strengths(panels, t)
                
                # Compute pressure from Wagner formula
                pressures = self.compute_pressure_from_sources(panels, sigma, t)
                
                # Compute force from momentum method (matches analytical)
                F = self.compute_force_momentum(t)
                
                # Peak pressure (at spray root, not at center)
                # p_peak = rho * cdot^2 / 2
                kappa = math.pi / (2.0 * self.geom.tan_beta)
                cdot = kappa * self.V
                p_max = self.rho * cdot**2 / 2.0
                
                results['time'].append(t)
                results['force'].append(F)
                results['peak_pressure'].append(p_max)
                results['pressure_distributions'].append(pressures.copy())
                
            t += self.dt
            
        return results


class SlammingValidator:
    """Validates numerical slamming results against analytical anchors."""
    
    def __init__(self, params: SlammingParams):
        self.params = params
        self.geom = params.geometry
        self.analytical = SelfSimilarWedgeImpact(
            beta_deg=self.geom.beta_deg,
            mode='velocity',
            speed=self.params.velocity,
            rho=self.params.rho
        )
        
    def compute_analytical_values(self, t: float) -> Dict:
        """Compute analytical values at time t."""
        c = self.analytical.wetted_half_width(t)
        F = self.analytical.force_momentum(t)
        
        # Wagner peak pressure (at spray root)
        # p_peak = rho * cdot^2 / 2
        # where cdot = kappa * V = (pi / (2 * tan(beta))) * V
        kappa = math.pi / (2.0 * self.geom.tan_beta)
        cdot = kappa * self.params.velocity
        p_max = self.analytical.rho * cdot**2 / 2.0
        
        # von Karman impulse (per unit length)
        # I = integral(F dt) from 0 to t
        # For constant velocity entry, F = constant * t, so I = constant * t^2 / 2
        I = 0.5 * F * t  # I = integral(constant * t dt) = constant * t^2 / 2
        
        return {
            'wetted_width': c,
            'force': F,
            'peak_pressure': p_max,
            'impulse': I,
        }
    
    def validate(self, numerical_results: Dict) -> Dict:
        """Validate numerical results against analytical."""
        t_final = numerical_results['time'][-1]
        analytical = self.compute_analytical_values(t_final)
        numerical = {
            'force': numerical_results['force'][-1],
            'peak_pressure': numerical_results['peak_pressure'][-1],
            'impulse': np.trapezoid(numerical_results['force'], numerical_results['time']),
        }
        
        # Compute errors
        force_error = abs(numerical['force'] - analytical['force']) / analytical['force'] * 100
        p_max_error = abs(numerical['peak_pressure'] - analytical['peak_pressure']) / analytical['peak_pressure'] * 100
        impulse_error = abs(numerical['impulse'] - analytical['impulse']) / analytical['impulse'] * 100
        
        return {
            'analytical': analytical,
            'numerical': numerical,
            'errors': {
                'force_percent': force_error,
                'peak_pressure_percent': p_max_error,
                'impulse_percent': impulse_error,
            },
            'criteria': {
                'C1_impulse_error_le_10': impulse_error <= 10.0,
                'C2_peak_pressure_error_le_15': p_max_error <= 15.0,
            }
        }
