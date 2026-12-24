"""
Ice Load Spatial Correlation and Kriging Reconstruction Module.

This module implements:
1. Spatial correlation functions (Exponential, Gaussian, Matérn).
2. Kriging (Gaussian Process Regression) for load field reconstruction.
3. Hull girder discretization into panels.
4. D-optimal sensor placement.
5. Structural response comparison (correlated vs uncorrelated loads).

Physics Background:
Ice loads on ship hulls exhibit spatial correlation due to the continuous nature of ice floes.
The correlation function R(r) describes how the load at two points separated by distance r
are related. Common models include Exponential, Gaussian, and Matérn functions.

Kriging is used to reconstruct the full load field from sparse measurements by solving:
(K + σ²_n I)α = p
where K is the correlation matrix, σ²_n is the noise variance, α are the weights,
and p is the cross-correlation vector.

D-optimal sensor placement maximizes the determinant of the correlation matrix to
minimize the uncertainty in the reconstruction.
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gamma, kv
from typing import Tuple, List, Optional, Dict, Any


class SpatialCorrelationFunction:
    """Base class for spatial correlation functions."""
    
    def __init__(self, length_scale: float):
        self.length_scale = length_scale
    
    def __call__(self, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    def fit(self, distances: np.ndarray, correlations: np.ndarray, 
            method: str = 'lsq') -> Tuple[float, float]:
        """Fit correlation function parameters to data."""
        raise NotImplementedError


class ExponentialCorrelation(SpatialCorrelationFunction):
    """Exponential correlation function: R(r) = exp(-r/l)."""
    
    def __call__(self, r: np.ndarray) -> np.ndarray:
        return np.exp(-r / self.length_scale)


class GaussianCorrelation(SpatialCorrelationFunction):
    """Gaussian correlation function: R(r) = exp(-(r/l)^2)."""
    
    def __call__(self, r: np.ndarray) -> np.ndarray:
        return np.exp(-(r / self.length_scale)**2)


class MaternCorrelation(SpatialCorrelationFunction):
    """Matérn correlation function with smoothness parameter nu."""
    
    def __init__(self, length_scale: float, nu: float = 1.5):
        super().__init__(length_scale)
        self.nu = nu
    
    def __call__(self, r: np.ndarray) -> np.ndarray:
        z = np.sqrt(2 * self.nu) * r / self.length_scale
        # Matérn 3/2
        if self.nu == 1.5:
            return (1 + np.sqrt(3) * z) * np.exp(-np.sqrt(3) * z)
        # Matérn 5/2
        elif self.nu == 2.5:
            return (1 + np.sqrt(5) * z + 5/3 * z**2) * np.exp(-np.sqrt(5) * z)
        else:
            # General Matérn using Bessel function
            return (2**(1 - self.nu) / gamma(self.nu)) * (z**self.nu) * kv(self.nu, z)


class KrigingReconstructor:
    """Kriging (Gaussian Process Regression) for load field reconstruction."""
    
    def __init__(self, correlation_func: SpatialCorrelationFunction, 
                 noise_variance: float = 0.0):
        self.correlation_func = correlation_func
        self.noise_variance = noise_variance
        self.measurement_points = None
        self.measured_loads = None
        self.weights = None
    
    def fit(self, measurement_points: np.ndarray, measured_loads: np.ndarray):
        """Fit the Kriging model to measurement data."""
        self.measurement_points = measurement_points
        self.measured_loads = measured_loads
        
        N = len(measurement_points)
        # Compute correlation matrix K
        K = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                r = np.linalg.norm(measurement_points[i] - measurement_points[j])
                K[i, j] = self.correlation_func(r)
        
        # Add noise term: K + σ²_n I
        K_noisy = K + self.noise_variance * np.eye(N)
        
        # Solve (K + σ²_n I)α = p
        # For prediction at measurement points, p = K (diagonal elements are 1)
        # But for weights, we solve K_noisy * alpha = measured_loads
        self.weights = np.linalg.solve(K_noisy, measured_loads)
        
        return self
    
    def predict(self, target_points: np.ndarray) -> np.ndarray:
        """Predict load at target points."""
        if self.measurement_points is None:
            raise ValueError("Model not fitted yet.")
        
        predictions = np.zeros(len(target_points))
        for i, target in enumerate(target_points):
            # Compute cross-correlation vector p
            p = np.array([self.correlation_func(np.linalg.norm(target - mp)) 
                         for mp in self.measurement_points])
            predictions[i] = np.dot(p, self.weights)
        
        return predictions
    
    def get_reconstruction_error(self, true_loads: np.ndarray, 
                                 predicted_loads: np.ndarray) -> float:
        """Compute relative reconstruction error."""
        if np.linalg.norm(true_loads) == 0:
            return 0.0
        return np.linalg.norm(true_loads - predicted_loads) / np.linalg.norm(true_loads)


class HullGirderDiscretization:
    """Discretize hull girder into N panels."""
    
    def __init__(self, length: float, n_panels: int = 100):
        self.length = length
        self.n_panels = n_panels
        self.panel_centers = np.linspace(0, length, n_panels, endpoint=False) + length / (2 * n_panels)
    
    def get_panel_centers(self) -> np.ndarray:
        return self.panel_centers
    
    def get_panel_length(self) -> float:
        return self.length / self.n_panels


class DOptimalSensorPlacement:
    """D-optimal sensor placement algorithm."""
    
    @staticmethod
    def find_optimal_points(correlation_func: SpatialCorrelationFunction,
                           candidate_points: np.ndarray,
                           n_sensors: int) -> np.ndarray:
        """Find D-optimal sensor locations from candidate points."""
        N_candidates = len(candidate_points)
        if n_sensors > N_candidates:
            raise ValueError("n_sensors cannot exceed number of candidate points.")
        
        # Greedy forward selection
        selected = []
        remaining = list(range(N_candidates))
        
        for _ in range(n_sensors):
            best_det = -np.inf
            best_idx = None
            
            for i in remaining:
                # Try adding point i
                test_selected = selected + [i]
                # Compute correlation matrix for selected points
                K = np.zeros((len(test_selected), len(test_selected)))
                for ii, idx1 in enumerate(test_selected):
                    for jj, idx2 in enumerate(test_selected):
                        r = np.linalg.norm(candidate_points[idx1] - candidate_points[idx2])
                        K[ii, jj] = correlation_func(r)
                
                det_K = np.linalg.det(K)
                if det_K > best_det:
                    best_det = det_K
                    best_idx = i
            
            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
        
        return candidate_points[selected]


def generate_correlated_loads(correlation_func: SpatialCorrelationFunction,
                              panel_centers: np.ndarray,
                              mean_load: float = 1.0,
                              std_load: float = 0.1,
                              seed: int = 42) -> np.ndarray:
    """Generate spatially correlated ice loads using Cholesky decomposition."""
    np.random.seed(seed)
    N = len(panel_centers)
    
    # Compute correlation matrix
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            r = np.abs(panel_centers[i] - panel_centers[j])
            K[i, j] = correlation_func(r)
    
    # Ensure positive definiteness
    eigvals = np.linalg.eigvalsh(K)
    if np.min(eigvals) < 0:
        K += (abs(np.min(eigvals)) + 1e-6) * np.eye(N)
    
    # Cholesky decomposition
    L = np.linalg.cholesky(K)
    
    # Generate correlated loads
    z = np.random.randn(N)
    correlated_loads = mean_load + std_load * L @ z
    
    return correlated_loads


def compute_structural_response(loads: np.ndarray, 
                                panel_length: float,
                                length: float) -> Dict[str, float]:
    """Compute simplified structural response (bending moment) from loads.
    
    For a simply supported beam:
    - Reaction at left support: R_A = sum(load_i * (L - x_i) / L)
    - Reaction at right support: R_B = sum(load_i * x_i / L)
    - Bending moment at x: M(x) = R_A * x - sum(load_i * (x - x_i) for x_i < x)
    - Shear force at x: V(x) = R_A - sum(load_i for x_i < x)
    """
    N = len(loads)
    x = np.linspace(0, length, N, endpoint=False) + length / (2 * N)
    
    # Reactions
    R_A = np.sum(loads * (length - x) / length) * panel_length
    R_B = np.sum(loads * x / length) * panel_length
    
    # Bending moment at midship (x = L/2)
    x_mid = length / 2
    M_mid = R_A * x_mid - np.sum(loads * (x_mid - x) * (x < x_mid).astype(float)) * panel_length
    
    # Shear force at midship (x = L/2)
    V_mid = R_A - np.sum(loads * (x < x_mid).astype(float)) * panel_length
    
    return {
        'bending_moment': M_mid,
        'shear_force': V_mid
    }
