"""Analytic geometry and independent mesh-conservation regressions."""
import itertools
import numpy as np
import pytest
from scipy.spatial import Delaunay
from tensorphysics.conservative_field_mapping.intersection import intersection_volume, validate_box
from tensorphysics.conservative_field_mapping.mesh import HexMesh, TetMesh
from tensorphysics.conservative_field_mapping.overlap import build_overlap_table

T = np.vstack((np.zeros(3), np.eye(3)))
B = np.array(list(itertools.product((0., 1.), repeat=3)))

@pytest.mark.parametrize('shift,expected', [(0.,1/6),(.25,.75**3/6),(.5,.5**3/6),(1.,0.)])
def test_shift(shift, expected):
    moved = T + [shift,0,0]
    assert intersection_volume(T,moved) == pytest.approx(expected, abs=2e-14)
    assert intersection_volume(moved,T) == pytest.approx(expected, abs=2e-14)

def test_mixed():
    box = B * [.5,1,1]
    assert intersection_volume(box,T) == pytest.approx(7/48, abs=2e-14)
    assert intersection_volume(T,box) == pytest.approx(7/48, abs=2e-14)
    assert intersection_volume(T,1-T) == 0
    assert validate_box(box) == .5
    skew = B.copy(); skew[0,0] += .1
    with pytest.raises(ValueError): validate_box(skew)

def test_translated_anisotropic():
    s = np.array([.002,3,200.]); offset = [10.,-30.,40.]
    assert intersection_volume(T*s+offset,(T+[.25,0,0])*s+offset) == pytest.approx(.75**3/6*np.prod(s),rel=1e-10)

@pytest.mark.parametrize('bbox_filter', [True, False])
def test_independent_mesh_conservation(bbox_filter):
    meshes=[]
    for seed in (14,29):
        v=np.vstack((B,np.random.default_rng(seed).uniform(.15,.85,(4,3))))
        meshes.append(TetMesh(v,Delaunay(v).simplices))
    a,b=meshes
    table=build_overlap_table(a,b,bbox_filter=bbox_filter)
    ac,bc=a.vertices[a.tets],b.vertices[b.tets]
    va=np.abs(np.linalg.det(ac[:,1:]-ac[:,:1]))/6
    vb=np.abs(np.linalg.det(bc[:,1:]-bc[:,:1]))/6
    M=table.M.toarray()
    np.testing.assert_allclose(M.sum(0),va,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(M.sum(1),vb,rtol=1e-10,atol=1e-13)
    phi=1+ac.mean(1) @ [1.,2.,3.]
    assert (M@phi).sum() == pytest.approx(va@phi,rel=1e-10)

@pytest.mark.parametrize('bbox_filter', [True, False])
def test_mixed_table(bbox_filter):
    a=HexMesh(B*[.5,1,1],np.arange(8).reshape(1,8))
    b=TetMesh(T,np.arange(4).reshape(1,4))
    for source,target in ((a,b),(b,a)):
        table=build_overlap_table(source,target,bbox_filter=bbox_filter)
        assert table.M[0,0] == pytest.approx(7/48,abs=2e-14)
        assert table.coverage[0] == pytest.approx(7/48,abs=2e-14)
    assert build_overlap_table(b,TetMesh(1-T,b.tets),bbox_filter=bbox_filter).M.nnz == 0
