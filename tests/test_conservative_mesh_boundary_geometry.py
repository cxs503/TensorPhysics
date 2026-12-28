"""Independent analytic geometry regressions for conforming volume meshes."""
import numpy as np
import pytest

from tensorphysics.conservative_field_mapping.mesh import (
    HexMesh, TetMesh, mesh_to_trimesh,
)


def test_cube_exterior_only():
    mesh = HexMesh.uniform_grid((2, 2, 2))
    surface = mesh_to_trimesh(mesh)
    assert surface.is_watertight and surface.is_winding_consistent
    assert len(surface.faces) == 48
    assert surface.volume == pytest.approx(1.0, abs=1e-12)


def test_translated_anisotropic_grid():
    mesh = HexMesh.uniform_grid((2, 3, 4), (3, -2, 7, 7, 4, 9))
    expected = np.stack(np.meshgrid(
        [4., 6.], [-1., 1., 3.], [7.25, 7.75, 8.25, 8.75],
        indexing="ij"), axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(mesh.centroids(), expected, atol=1e-12)
    np.testing.assert_allclose(mesh.volumes(), 2., atol=1e-12)
    surface = mesh_to_trimesh(mesh)
    assert surface.is_watertight and surface.is_winding_consistent
    assert surface.volume == pytest.approx(48., abs=1e-12)


def test_random_tet_exterior_agrees_with_cell_integral():
    mesh = TetMesh.random_points(100, seed=42)
    surface = mesh_to_trimesh(mesh)
    assert surface.is_watertight and surface.is_winding_consistent
    assert surface.volume == pytest.approx(1.0, abs=1e-12)
    assert surface.volume == pytest.approx(mesh.volumes().sum(), abs=1e-12)


def test_nonmanifold_volume_face_is_rejected():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.],
                         [0., 1., 0.], [0., 0., 1.]])
    mesh = TetMesh(vertices, np.repeat([[0, 1, 2, 3]], 3, axis=0))
    with pytest.raises(ValueError, match="non-manifold"):
        mesh_to_trimesh(mesh)
