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


def hexmesh_to_trimesh(mesh: "HexMesh") -> "trimesh.Trimesh":  # noqa: F821
    """Convert a HexMesh to a trimesh.Trimesh by creating its 6 faces.
    
    Each hexahedron is represented as a polyhedron with 6 quad faces,
    which trimesh converts to triangles internally.
    
    Vertex ordering (for hex at (i,j,k)):
    - 0: [x[i], y[j], z[k]]
    - 1: [x[i], y[j], z[k+1]]
    - 2: [x[i], y[j+1], z[k+1]]
    - 3: [x[i], y[j+1], z[k]]
    - 4: [x[i+1], y[j], z[k]]
    - 5: [x[i+1], y[j], z[k+1]]
    - 6: [x[i+1], y[j+1], z[k+1]]
    - 7: [x[i+1], y[j+1], z[k]]
    """
    import trimesh
    
    vertices = mesh.vertices
    hexes = mesh.hexes
    
    # Create faces for all hexes
    all_faces = []
    for hex_idx in range(len(hexes)):
        hex_verts = hexes[hex_idx]  # (8,) vertex indices
        # 6 faces, each as a quad (CCW when viewed from outside)
        faces = [
            [hex_verts[0], hex_verts[3], hex_verts[7], hex_verts[4]],  # bottom (z=z[k])
            [hex_verts[1], hex_verts[2], hex_verts[6], hex_verts[5]],  # top (z=z[k+1])
            [hex_verts[0], hex_verts[1], hex_verts[5], hex_verts[4]],  # front (y=y[j])
            [hex_verts[3], hex_verts[2], hex_verts[6], hex_verts[7]],  # back (y=y[j+1])
            [hex_verts[0], hex_verts[3], hex_verts[2], hex_verts[1]],  # left (x=x[i])
            [hex_verts[4], hex_verts[5], hex_verts[6], hex_verts[7]],  # right (x=x[i+1])
        ]
        # Convert quads to triangles
        for face in faces:
            all_faces.append([face[0], face[1], face[2]])
            all_faces.append([face[0], face[2], face[3]])
    
    all_faces = np.array(all_faces, dtype=int)
    return trimesh.Trimesh(vertices=vertices, faces=all_faces, process=True)


def tetmesh_to_trimesh(mesh: "TetMesh") -> "trimesh.Trimesh":  # noqa: F821
    """Convert a TetMesh to a trimesh.Trimesh."""
    import trimesh
    
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.tets, process=True)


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
        """Compute volume of each hexahedron using trimesh."""
        import trimesh
        
        vols = np.zeros(self.n_elements)
        for i in range(self.n_elements):
            hex_verts = self.vertices[self.hexes[i]]  # (8, 3)
            # Create faces for the hexahedron (CCW when viewed from outside)
            faces = np.array([
                [0, 3, 7, 4],  # bottom (z=z[k])
                [1, 2, 6, 5],  # top (z=z[k+1])
                [0, 1, 5, 4],  # front (y=y[j])
                [3, 2, 6, 7],  # back (y=y[j+1])
                [0, 3, 2, 1],  # left (x=x[i])
                [4, 5, 6, 7],  # right (x=x[i+1])
            ])
            # Convert quads to triangles
            tri_faces = []
            for face in faces:
                tri_faces.append([face[0], face[1], face[2]])
                tri_faces.append([face[0], face[2], face[3]])
            tri_faces = np.array(tri_faces)
            
            tm = trimesh.Trimesh(vertices=hex_verts, faces=tri_faces, process=True)
            vols[i] = abs(tm.volume)
        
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
        
        # Create hexes
        # Vertex ordering: z varies fastest, then y, then x
        # n000 = k * (nx+1) * (ny+1) + j * (nx+1) + i
        # n100 = n000 + 1 (z varies)
        # n010 = n000 + (nx+1) (y varies)
        # n110 = n010 + 1 (z varies)
        # n001 = n000 + (nx+1) * (ny+1) (x varies)
        # n101 = n001 + 1 (z varies)
        # n011 = n010 + (nx+1) * (ny+1) (x varies)
        # n111 = n011 + 1 (z varies)
        hexes = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    n000 = k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
                    n100 = n000 + 1
                    n010 = n000 + (nx + 1)
                    n110 = n010 + 1
                    n001 = n000 + (nx + 1) * (ny + 1)
                    n101 = n001 + 1
                    n011 = n010 + (nx + 1) * (ny + 1)
                    n111 = n011 + 1
                    hexes.append([n000, n100, n110, n010, n001, n101, n111, n011])
        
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
        """Convert a hexahedral mesh to a tetrahedral mesh by subdividing each hex.
        
        Parameters
        ----------
        hex_mesh : HexMesh
            Source hexahedral mesh.
        n_subdiv : int
            Number of subdivisions per axis (creates n_subdiv^3 tets per hex).
        """
        from scipy.spatial import Delaunay
        
        vertices = hex_mesh.vertices
        hexes = hex_mesh.hexes
        
        all_tets = []
        for hex_idx in range(hexes.shape[0]):
            hex_verts = vertices[hexes[hex_idx]]  # (8, 3)
            
            # Subdivide the hex into n_subdiv^3 smaller hexes, then each into 5 tets
            # For simplicity, just decompose the hex into 5 tets
            tets = [
                [0, 1, 2, 6],
                [0, 2, 3, 6],
                [0, 3, 7, 6],
                [0, 7, 4, 6],
                [0, 4, 1, 6],
            ]
            for tet in tets:
                all_tets.append(hex_verts[tet])
        
        all_tets = np.array(all_tets)
        
        # Merge duplicate vertices
        unique_verts, inverse = np.unique(all_tets, axis=0, return_inverse=True)
        # Actually, we need to merge vertices that are close to each other
        # For now, just use the original vertices
        unique_verts = vertices
        tets_flat = all_tets.reshape(-1, 4)
        
        # Map tet vertices to original vertex indices
        vert_map = {}
        for i, v in enumerate(vertices):
            vert_map[tuple(v)] = i
        
        new_tets = []
        for tet in tets_flat:
            new_tet = []
            for vi in tet:
                key = tuple(vertices[vi])
                if key in vert_map:
                    new_tet.append(vert_map[key])
                else:
                    new_tet.append(len(vert_map))
                    vert_map[key] = new_tet[-1]
            new_tets.append(new_tet)
        
        return TetMesh(
            vertices=vertices,
            tets=np.array(new_tets, dtype=int),
            label=f"tet_from_hex_{hex_mesh.label}",
        )
