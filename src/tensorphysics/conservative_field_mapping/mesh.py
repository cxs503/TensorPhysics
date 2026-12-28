"""3D mesh containers for hexahedral and tetrahedral meshes.

Provides lightweight mesh classes that can be converted to trimesh objects
for boolean operations (intersection, union, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "HexMesh",
    "TetMesh",
    "mesh_to_trimesh",
]


def mesh_to_trimesh(mesh) -> "trimesh.Trimesh":  # noqa: F821
    """Convert a HexMesh or TetMesh to a trimesh.Trimesh object.
    
    For HexMesh, each hexahedron is converted to a trimesh by creating
    its 6 faces (as triangles).
    For TetMesh, each tetrahedron is used directly.
    """
    import trimesh
    
    if isinstance(mesh, HexMesh):
        return hexmesh_to_trimesh(mesh)
    elif isinstance(mesh, TetMesh):
        return tetmesh_to_trimesh(mesh)
    else:
        raise TypeError(f"Unknown mesh type: {type(mesh)}")


# Local face connectivity for the documented HexMesh ordering.
_HEX_FACES = ((0, 3, 7, 4), (1, 5, 6, 2), (0, 4, 5, 1),
              (3, 2, 6, 7), (0, 1, 2, 3), (4, 7, 6, 5))
_TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def _boundary_surface(vertices, cells, local_faces):
    """Extract exterior faces and orient them away from their owning cell.

    Shared faces of conforming volume cells are not surface faces.
    """
    import trimesh

    faces = {}
    for cell in cells:
        center = vertices[cell].mean(axis=0)
        for local in local_faces:
            face = tuple(int(cell[i]) for i in local)
            key = tuple(sorted(face))
            if key in faces:
                count, prior = faces[key]
                if count != 1:
                    raise ValueError("non-manifold volume face")
                faces[key] = (2, prior)
                continue
            xyz = vertices[list(face)]
            normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            outward = np.dot(normal, xyz.mean(axis=0) - center)
            if not np.isfinite(outward) or outward == 0:
                raise ValueError("degenerate volume face")
            if outward < 0:
                face = face[::-1]
            faces[key] = (1, face)
    triangles = []
    for count, face in faces.values():
        if count == 1:
            triangles.extend((face[0], face[i], face[i + 1])
                             for i in range(1, len(face) - 1))
    return trimesh.Trimesh(vertices=vertices,
                           faces=np.asarray(triangles, dtype=int).reshape(-1, 3),
                           process=True)


def hexmesh_to_trimesh(mesh: "HexMesh") -> "trimesh.Trimesh":  # noqa: F821
    """Convert the exterior of a conforming hexahedral volume mesh."""
    return _boundary_surface(mesh.vertices, mesh.hexes, _HEX_FACES)


def tetmesh_to_trimesh(mesh: "TetMesh") -> "trimesh.Trimesh":  # noqa: F821
    """Convert the exterior of a conforming tetrahedral volume mesh."""
    return _boundary_surface(mesh.vertices, mesh.tets, _TET_FACES)


@dataclass
class HexMesh:
    """Hexahedral mesh (structured or unstructured).
    
    Parameters
    ----------
    vertices : (N, 3) array
        Vertex coordinates.
    hexes : (M, 8) array
        Hexahedron connectivity (8 vertex indices per hex).
    label : str
        Optional label for the mesh.
    """
    vertices: np.ndarray
    hexes: np.ndarray
    label: str = ""
    
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])
    
    @property
    def n_elements(self) -> int:
        return int(self.hexes.shape[0])
    
    def volumes(self) -> np.ndarray:
        """Compute positive cell volumes from consistently oriented faces."""
        vols = np.zeros(self.n_elements)
        local_cell = np.arange(8).reshape(1, 8)
        for i, cell in enumerate(self.hexes):
            surface = _boundary_surface(self.vertices[cell], local_cell, _HEX_FACES)
            vols[i] = surface.volume
        return vols

    def centroids(self) -> np.ndarray:
        """Compute centroid of each hexahedron (average of 8 vertices)."""
        return self.vertices[self.hexes].mean(axis=1)
    
    def bounding_boxes(self) -> np.ndarray:
        """(M, 6) = (xmin, xmax, ymin, ymax, zmin, zmax) per element."""
        vs = self.vertices[self.hexes]  # (M, 8, 3)
        return np.stack([
            vs[:, :, 0].min(axis=1),
            vs[:, :, 0].max(axis=1),
            vs[:, :, 1].min(axis=1),
            vs[:, :, 1].max(axis=1),
            vs[:, :, 2].min(axis=1),
            vs[:, :, 2].max(axis=1),
        ], axis=1)
    
    def validate(self, expected_volume: float | None = None) -> dict:
        """Validate mesh geometry."""
        vols = self.volumes()
        total = float(vols.sum())
        q = {
            "n_vertices": self.n_vertices,
            "n_elements": self.n_elements,
            "total_volume": total,
            "min_volume": float(vols.min()),
            "ok": bool(vols.min() > 0.0),
        }
        if expected_volume is not None:
            q["volume_error_rel"] = abs(total - expected_volume) / expected_volume
        return q
    
    @staticmethod
    def uniform_grid(
        shape: tuple[int, int, int],
        domain: tuple[float, float, float, float, float, float] = (0, 0, 0, 1, 1, 1),
    ) -> "HexMesh":
        """Create a structured hexahedral grid.
        
        Parameters
        ----------
        shape : (nx, ny, nz)
            Number of cells per axis.
        domain : (x0, y0, z0, x1, y1, z1)
            Domain bounds.
        """
        nx, ny, nz = shape
        x0, y0, z0, x1, y1, z1 = domain
        
        # Create vertices
        x = np.linspace(x0, x1, nx + 1)
        y = np.linspace(y0, y1, ny + 1)
        z = np.linspace(z0, z1, nz + 1)
        xv, yv, zv = np.meshgrid(x, y, z, indexing="ij")
        vertices = np.stack([xv.ravel(), yv.ravel(), zv.ravel()], axis=1)
        
        # C-order flattening: z varies fastest, followed by y and x.
        stride_x = (ny + 1) * (nz + 1)
        stride_y = nz + 1
        hexes = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    a = i * stride_x + j * stride_y + k
                    b = a + stride_x
                    hexes.append([a, a + 1, a + stride_y + 1, a + stride_y,
                                  b, b + 1, b + stride_y + 1, b + stride_y])

        return HexMesh(
            vertices=vertices,
            hexes=np.array(hexes, dtype=int),
            label=f"hex_{nx}x{ny}x{nz}",
        )


@dataclass
class TetMesh:
    """Tetrahedral mesh (unstructured).
    
    Parameters
    ----------
    vertices : (N, 3) array
        Vertex coordinates.
    tets : (M, 4) array
        Tetrahedron connectivity (4 vertex indices per tet).
    label : str
        Optional label for the mesh.
    """
    vertices: np.ndarray
    tets: np.ndarray
    label: str = ""
    
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])
    
    @property
    def n_elements(self) -> int:
        return int(self.tets.shape[0])
    
    def volumes(self) -> np.ndarray:
        """Compute volume of each tetrahedron."""
        v = self.vertices[self.tets]  # (M, 4, 3)
        vols = np.zeros(self.n_elements)
        for i in range(self.n_elements):
            vols[i] = abs(np.dot(v[i, 1] - v[i, 0], np.cross(v[i, 2] - v[i, 0], v[i, 3] - v[i, 0]))) / 6.0
        return vols
    
    def centroids(self) -> np.ndarray:
        """Compute centroid of each tetrahedron (average of 4 vertices)."""
        return self.vertices[self.tets].mean(axis=1)
    
    def bounding_boxes(self) -> np.ndarray:
        """(M, 6) = (xmin, xmax, ymin, ymax, zmin, zmax) per element."""
        vs = self.vertices[self.tets]  # (M, 4, 3)
        return np.stack([
            vs[:, :, 0].min(axis=1),
            vs[:, :, 0].max(axis=1),
            vs[:, :, 1].min(axis=1),
            vs[:, :, 1].max(axis=1),
            vs[:, :, 2].min(axis=1),
            vs[:, :, 2].max(axis=1),
        ], axis=1)
    
    def validate(self, expected_volume: float | None = None) -> dict:
        """Validate mesh geometry."""
        vols = self.volumes()
        total = float(vols.sum())
        q = {
            "n_vertices": self.n_vertices,
            "n_elements": self.n_elements,
            "total_volume": total,
            "min_volume": float(vols.min()),
            "ok": bool(vols.min() > 0.0),
        }
        if expected_volume is not None:
            q["volume_error_rel"] = abs(total - expected_volume) / expected_volume
        return q
    
    @staticmethod
    def random_points(
        n_points: int,
        domain: tuple[float, float, float, float, float, float] = (0, 0, 0, 1, 1, 1),
        seed: int = 42,
    ) -> "TetMesh":
        """Create an unstructured tetrahedral mesh from random points using Delaunay triangulation.
        
        Parameters
        ----------
        n_points : int
            Number of random points.
        domain : (x0, y0, z0, x1, y1, z1)
            Domain bounds.
        seed : int
            Random seed.
        """
        from scipy.spatial import Delaunay
        
        rng = np.random.default_rng(seed)
        x0, y0, z0, x1, y1, z1 = domain
        
        # Generate random points
        points = rng.uniform([x0, y0, z0], [x1, y1, z1], size=(n_points, 3))
        
        # Add boundary points to ensure the domain is covered
        boundary_points = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ])
        points = np.vstack([boundary_points, points])
        
        # Delaunay triangulation
        tri = Delaunay(points)
        
        return TetMesh(
            vertices=points,
            tets=tri.simplices,
            label=f"tet_{n_points}_random",
        )
    
    @staticmethod
    def from_hexmesh(hex_mesh: HexMesh, n_subdiv: int = 2) -> "TetMesh":
        """Subdivide conforming axis-aligned hex cells into 6*n_subdiv**3 tets.

        Shared grid points and face diagonals are identical across adjacent
        boxes. Non-box cells are unsupported, as in the overlap builder.
        """
        from .intersection import validate_box

        if (isinstance(n_subdiv, (bool, np.bool_)) or
                not isinstance(n_subdiv, (int, np.integer)) or n_subdiv < 1):
            raise ValueError("n_subdiv must be a positive integer")
        n = int(n_subdiv)
        vertices, tets, vertex_ids = [], [], {}
        # Uniform_grid uses the same global xyz ordering for every box.
        # The six tetrahedra share the 0--6 body diagonal.
        ring = (1, 2, 3, 7, 4, 5)
        pattern = [(0, ring[i], ring[(i + 1) % 6], 6) for i in range(6)]
        for cell in hex_mesh.hexes:
            xyz = hex_mesh.vertices[cell]
            validate_box(xyz)
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            grid = HexMesh.uniform_grid((n, n, n), tuple(lo) + tuple(hi))
            indices = []
            for point in grid.vertices:
                key = tuple(point)
                if key not in vertex_ids:
                    vertex_ids[key] = len(vertices)
                    vertices.append(point)
                indices.append(vertex_ids[key])
            for subcell in grid.hexes:
                for local in pattern:
                    tet = [indices[subcell[i]] for i in local]
                    v = np.asarray([vertices[i] for i in tet])
                    signed6 = np.dot(v[1] - v[0], np.cross(v[2] - v[0], v[3] - v[0]))
                    if not np.isfinite(signed6) or signed6 == 0:
                        raise ValueError("degenerate tetrahedron after subdivision")
                    if signed6 < 0:
                        tet[1], tet[2] = tet[2], tet[1]
                    tets.append(tet)
        return TetMesh(
            vertices=np.asarray(vertices, dtype=float).reshape(-1, 3),
            tets=np.asarray(tets, dtype=int).reshape(-1, 4),
            label=f"tet_from_hex_{hex_mesh.label}",
        )
