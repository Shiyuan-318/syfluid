#!/usr/bin/env python3
"""Generate a 2D lid-driven cavity mesh in Gmsh ASCII v4 format.

Usage:
    python3 generate_mesh.py

This creates 'cavity.msh' in the same directory.
Requires: pip install gmsh
"""

import os
import sys

try:
    import gmsh
except ImportError:
    print("Error: gmsh Python package not found. Install with: pip install gmsh")
    sys.exit(1)

def main():
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.model.add("cavity")

    # Cavity dimensions
    L = 1.0  # length
    H = 1.0  # height

    # Mesh size
    mesh_size = 0.05

    # Create geometry
    p1 = gmsh.model.occ.addPoint(0, 0, 0, mesh_size)
    p2 = gmsh.model.occ.addPoint(L, 0, 0, mesh_size)
    p3 = gmsh.model.occ.addPoint(L, H, 0, mesh_size)
    p4 = gmsh.model.occ.addPoint(0, H, 0, mesh_size)

    l1 = gmsh.model.occ.addLine(p1, p2)  # bottom
    l2 = gmsh.model.occ.addLine(p2, p3)  # right
    l3 = gmsh.model.occ.addLine(p3, p4)  # top (moving wall)
    l4 = gmsh.model.occ.addLine(p4, p1)  # left

    curve_loop = gmsh.model.occ.addCurveLoop([l1, l2, l3, l4])
    surface = gmsh.model.occ.addPlaneSurface([curve_loop])

    gmsh.model.occ.synchronize()

    # Physical groups for boundary conditions
    # Moving wall (top)
    gmsh.model.addPhysicalGroup(1, [l3], name="moving_wall")
    # Fixed walls (bottom, left, right)
    gmsh.model.addPhysicalGroup(1, [l1, l2, l4], name="fixed_walls")
    # Fluid domain
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")

    # Generate 2D mesh
    gmsh.model.mesh.generate(2)

    # Write mesh
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_path = os.path.join(script_dir, "cavity.msh")
    gmsh.write(mesh_path)

    print(f"Mesh written to {mesh_path}")
    print(f"Nodes: {gmsh.model.mesh.getNodes()[0].shape[0]}")

    gmsh.finalize()

if __name__ == "__main__":
    main()
