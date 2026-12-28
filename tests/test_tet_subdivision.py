import numpy as np
import pytest
from tensorphysics.conservative_field_mapping.mesh import HexMesh, TetMesh, mesh_to_trimesh


@pytest.mark.parametrize('n', [1, 2, 3])
def test_refined_box_volume_and_conformity(n):
    source = HexMesh.uniform_grid((2, 3, 1), (3., -2., 7., 7., 4., 9.))
    mesh = TetMesh.from_hexmesh(source, n_subdiv=n)
    assert mesh.n_elements == 6 * 6 * n**3
    assert mesh.n_vertices == (2*n+1)*(3*n+1)*(n+1)
    assert np.issubdtype(mesh.tets.dtype, np.integer)
    assert mesh.tets.min() >= 0 and mesh.tets.max() < mesh.n_vertices
    v = mesh.vertices[mesh.tets]
    signed = np.einsum('ij,ij->i', v[:,1]-v[:,0], np.cross(v[:,2]-v[:,0], v[:,3]-v[:,0])) / 6
    assert np.all(signed > 0)
    np.testing.assert_allclose(signed, 48 / mesh.n_elements, rtol=1e-12)
    np.testing.assert_allclose(mesh.volumes().sum(), 48, rtol=1e-12)
    faces = np.concatenate([mesh.tets[:, a] for a in ([0,1,2],[0,1,3],[0,2,3],[1,2,3])])
    _, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2
    assert np.count_nonzero(counts == 1) == 4*(2*3+2*1+3*1)*n**2
    surface = mesh_to_trimesh(mesh)
    assert surface.is_watertight and surface.is_winding_consistent
    np.testing.assert_allclose(surface.volume, 48, rtol=1e-12)
    print(f'n={n}: tets={mesh.n_elements}, vertices={mesh.n_vertices}, volume={signed.sum():.15g}, boundary_faces={np.count_nonzero(counts == 1)}')


@pytest.mark.parametrize('n', [0, -1, 1.5, True])
def test_invalid_subdivision(n):
    with pytest.raises(ValueError, match='positive integer'):
        TetMesh.from_hexmesh(HexMesh.uniform_grid((1,1,1)), n)


def test_non_box_rejected():
    mesh = HexMesh.uniform_grid((1,1,1))
    mesh.vertices[0,0] += 0.1
    with pytest.raises(ValueError, match='axis-aligned'):
        TetMesh.from_hexmesh(mesh, 1)
