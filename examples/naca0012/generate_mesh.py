#!/usr/bin/env python3
"""Generate a Gmsh v4 ASCII mesh around a NACA0012 airfoil.

This script creates a C-shaped farfield domain with the NACA0012 profile
at the center. The mesh uses structured quad elements near the airfoil
and unstructured triangles in the farfield.

Usage:
    python generate_mesh.py [--farfield_radius R] [--chord C] [--refine N]

Author: Shiyuan
"""

import argparse
import math
import os
import sys


def naca0012_y(x: float) -> float:
    """Compute the half-thickness of a NACA0012 airfoil at position x.

    The NACA0012 profile equation:
        y_t = 5*t * (0.2969*sqrt(x) - 0.1260*x - 0.3516*x^2 + 0.2843*x^3 - 0.1015*x^4)
    where t = 0.12 for NACA0012, x in [0, 1].

    Args:
        x: Chordwise position in [0, 1].

    Returns:
        Half-thickness at the given chordwise position.
    """
    t = 0.12
    yt = 5.0 * t * (
        0.2969 * math.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x ** 2
        + 0.2843 * x ** 3
        - 0.1015 * x ** 4
    )
    return yt


def generate_naca0012_mesh(
    farfield_radius: float = 10.0,
    chord: float = 1.0,
    n_airfoil_pts: int = 40,
    n_farfield_pts: int = 30,
    n_radial: int = 12,
    output_file: str = "naca0012.msh",
) -> None:
    """Generate a Gmsh v4 ASCII mesh for the NACA0012 airfoil case.

    Creates a C-shaped farfield with structured radial layers near the
    airfoil surface. The mesh consists of:
    - Boundary line elements on the airfoil surface (physical group 1)
    - Boundary line elements on the farfield (physical group 2)
    - Triangular cell elements in the fluid domain (physical group 3)

    Args:
        farfield_radius: Radius of the C-shaped farfield boundary.
        chord: Chord length of the airfoil.
        n_airfoil_pts: Number of points on the airfoil surface (per side).
        n_farfield_pts: Number of points on the farfield boundary.
        n_radial: Number of radial layers between airfoil and farfield.
        output_file: Path to the output .msh file.
    """
    # Generate airfoil points (upper surface TE -> LE -> lower surface TE)
    airfoil_upper = []
    airfoil_lower = []

    for i in range(n_airfoil_pts + 1):
        x = 0.5 * (1.0 - math.cos(math.pi * i / n_airfoil_pts))
        yt = naca0012_y(x) * chord
        airfoil_upper.append((x * chord, yt))
        airfoil_lower.append((x * chord, -yt))

    # Generate farfield points (C-shape, opening to the right)
    farfield_pts = []
    for i in range(n_farfield_pts + 1):
        angle = math.pi * i / n_farfield_pts  # 0 to pi (left semicircle)
        fx = -farfield_radius * math.cos(angle) + 0.5 * chord
        fy = farfield_radius * math.sin(angle)
        farfield_pts.append((fx, fy))

    # Add right-side farfield points (top and bottom)
    n_right = 5
    for i in range(1, n_right):
        frac = i / n_right
        # Top right
        farfield_pts.append((0.5 * chord + farfield_radius, farfield_radius * (1.0 - frac)))
    for i in range(1, n_right):
        frac = i / n_right
        # Bottom right
        farfield_pts.append((0.5 * chord + farfield_radius, -farfield_radius * frac))

    # Collect all unique nodes
    nodes = []  # (tag, x, y, z)
    node_tag = 1

    # Airfoil upper surface nodes
    airfoil_upper_tags = []
    for (x, y) in airfoil_upper:
        nodes.append((node_tag, x, y, 0.0))
        airfoil_upper_tags.append(node_tag)
        node_tag += 1

    # Airfoil lower surface nodes
    airfoil_lower_tags = []
    for (x, y) in airfoil_lower:
        nodes.append((node_tag, x, y, 0.0))
        airfoil_lower_tags.append(node_tag)
        node_tag += 1

    # Farfield nodes
    farfield_tags = []
    for (x, y) in farfield_pts:
        nodes.append((node_tag, x, y, 0.0))
        farfield_tags.append(node_tag)
        node_tag += 1

    # Generate intermediate radial layers
    radial_layers = []  # list of lists of node tags
    for layer in range(1, n_radial):
        r_frac = layer / n_radial
        layer_tags = []
        # Interpolate between airfoil and farfield
        # Upper surface interpolation
        for i, (ax, ay) in enumerate(airfoil_upper):
            # Find corresponding farfield point
            fi = min(i, len(farfield_pts) - 1)
            fx, fy = farfield_pts[fi]
            ix = ax + r_frac * (fx - ax)
            iy = ay + r_frac * (fy - ay)
            nodes.append((node_tag, ix, iy, 0.0))
            layer_tags.append(node_tag)
            node_tag += 1

        # Lower surface interpolation
        for i, (ax, ay) in enumerate(airfoil_lower):
            fi = min(i, len(farfield_pts) - 1)
            fx, fy = farfield_pts[fi]
            ix = ax + r_frac * (fx - ax)
            iy = ay + r_frac * (fy - ay)
            nodes.append((node_tag, ix, iy, 0.0))
            layer_tags.append(node_tag)
            node_tag += 1

        radial_layers.append(layer_tags)

    # Build elements
    elements = []  # (tag, elem_type, entity_dim, entity_tag, [node_tags])
    elem_tag = 1

    # Airfoil boundary line elements (physical group 1: "airfoil")
    # Upper surface: from TE to LE
    for i in range(len(airfoil_upper_tags) - 1):
        elements.append((elem_tag, 1, 1, 1, [airfoil_upper_tags[i], airfoil_upper_tags[i + 1]]))
        elem_tag += 1
    # Lower surface: from LE to TE
    for i in range(len(airfoil_lower_tags) - 1):
        elements.append((elem_tag, 1, 1, 1, [airfoil_lower_tags[i], airfoil_lower_tags[i + 1]]))
        elem_tag += 1

    # Farfield boundary line elements (physical group 2: "farfield")
    for i in range(len(farfield_tags) - 1):
        elements.append((elem_tag, 1, 1, 2, [farfield_tags[i], farfield_tags[i + 1]]))
        elem_tag += 1
    # Close the farfield (last to first)
    elements.append((elem_tag, 1, 1, 2, [farfield_tags[-1], farfield_tags[0]]))
    elem_tag += 1

    # Fluid domain triangular elements (physical group 3: "fluid")
    # Create triangles between consecutive radial layers
    all_layers = [airfoil_upper_tags + airfoil_lower_tags] + radial_layers + [farfield_tags]

    for layer_idx in range(len(all_layers) - 1):
        layer_a = all_layers[layer_idx]
        layer_b = all_layers[layer_idx + 1]

        n_a = len(layer_a)
        n_b = len(layer_b)

        # Map indices between layers of different sizes
        for i in range(min(n_a, n_b) - 1):
            j_b = int(i * n_b / n_a)
            j_b_next = int((i + 1) * n_b / n_a)
            if j_b_next >= n_b:
                j_b_next = n_b - 1

            # Triangle 1
            elements.append((elem_tag, 2, 2, 3, [layer_a[i], layer_a[i + 1], layer_b[j_b]]))
            elem_tag += 1

            # Additional triangles if farfield layer is coarser
            for k in range(j_b, j_b_next):
                elements.append((elem_tag, 2, 2, 3, [layer_a[i + 1], layer_b[k + 1], layer_b[k]]))
                elem_tag += 1

    # Write Gmsh v4 ASCII file
    num_nodes = len(nodes)
    num_elements = len(elements)

    # Count element blocks
    line_airfoil = [e for e in elements if e[2] == 1 and e[3] == 1]
    line_farfield = [e for e in elements if e[2] == 1 and e[3] == 2]
    tri_fluid = [e for e in elements if e[2] == 2 and e[3] == 3]

    blocks = []
    if line_airfoil:
        blocks.append((1, 1, 1, len(line_airfoil), line_airfoil))
    if line_farfield:
        blocks.append((1, 2, 1, len(line_farfield), line_farfield))
    if tri_fluid:
        blocks.append((2, 3, 2, len(tri_fluid), tri_fluid))

    with open(output_file, "w") as f:
        f.write("$MeshFormat\n")
        f.write("4.1 0 8\n")
        f.write("$EndMeshFormat\n")

        # Physical names
        f.write("$PhysicalNames\n")
        f.write("3\n")
        f.write('1 1 "airfoil"\n')
        f.write('1 2 "farfield"\n')
        f.write('2 3 "fluid"\n')
        f.write("$EndPhysicalNames\n")

        # Nodes
        f.write("$Nodes\n")
        f.write(f"1 {num_nodes} 1 {num_nodes}\n")
        f.write(f"2 1 0 {num_nodes}\n")
        # Node tags
        tag_line = " ".join(str(n[0]) for n in nodes)
        f.write(tag_line + "\n")
        # Node coordinates
        for n in nodes:
            f.write(f"{n[1]} {n[2]} {n[3]}\n")
        f.write("$EndNodes\n")

        # Elements
        f.write("$Elements\n")
        f.write(f"{len(blocks)} {num_elements} 1 {num_elements}\n")
        for entity_dim, entity_tag, elem_type, count, elems in blocks:
            f.write(f"{entity_dim} {entity_tag} {elem_type} {count}\n")
            for e in elems:
                node_str = " ".join(str(nt) for nt in e[4])
                f.write(f"{e[0]} {node_str}\n")
        f.write("$EndElements\n")

    print(f"Mesh written to {output_file}")
    print(f"  Nodes: {num_nodes}")
    print(f"  Elements: {num_elements}")
    print(f"    Airfoil boundary lines: {len(line_airfoil)}")
    print(f"    Farfield boundary lines: {len(line_farfield)}")
    print(f"    Fluid triangles: {len(tri_fluid)}")


def main():
    parser = argparse.ArgumentParser(description="Generate NACA0012 airfoil mesh")
    parser.add_argument("--farfield_radius", type=float, default=10.0,
                        help="Farfield radius (default: 10.0)")
    parser.add_argument("--chord", type=float, default=1.0,
                        help="Airfoil chord length (default: 1.0)")
    parser.add_argument("--n_airfoil_pts", type=int, default=40,
                        help="Points per airfoil surface side (default: 40)")
    parser.add_argument("--n_farfield_pts", type=int, default=30,
                        help="Points on farfield semicircle (default: 30)")
    parser.add_argument("--n_radial", type=int, default=12,
                        help="Number of radial layers (default: 12)")
    parser.add_argument("--output", type=str, default="naca0012.msh",
                        help="Output mesh file (default: naca0012.msh)")
    args = parser.parse_args()

    generate_naca0012_mesh(
        farfield_radius=args.farfield_radius,
        chord=args.chord,
        n_airfoil_pts=args.n_airfoil_pts,
        n_farfield_pts=args.n_farfield_pts,
        n_radial=args.n_radial,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
