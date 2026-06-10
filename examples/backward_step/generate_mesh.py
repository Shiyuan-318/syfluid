#!/usr/bin/env python3
"""Generate a Gmsh v4 ASCII mesh for the backward-facing step benchmark.

Geometry:
    - Inlet channel: height H=1, length 3H (upstream of step)
    - Step height: h=1
    - Outlet channel: height 2H, length 30H (downstream of step)
    - Total domain: 0 <= x <= 33, -1 <= y <= 1

The mesh uses structured quad elements for the channel flow regions.

Usage:
    python generate_mesh.py [--nx_upstream N] [--nx_downstream N] [--ny_small N] [--ny_large N]

Author: Shiyuan
"""

import argparse
import os
import sys


def generate_backward_step_mesh(
    H: float = 1.0,
    h: float = 1.0,
    upstream_length: float = 3.0,
    downstream_length: float = 30.0,
    nx_upstream: int = 15,
    nx_downstream: int = 60,
    ny_small: int = 10,
    ny_large: int = 10,
    output_file: str = "backward_step.msh",
) -> None:
    """Generate a Gmsh v4 ASCII mesh for the backward-facing step case.

    The domain is decomposed into three structured blocks:
      Block A: Upstream channel (0 <= x <= 3, 0 <= y <= 1)
      Block B: Downstream lower (3 <= x <= 33, -1 <= y <= 0)
      Block C: Downstream upper (3 <= x <= 33, 0 <= y <= 1)

    Boundary physical groups:
      1: "inlet"  - left face of upstream channel
      2: "outlet" - right face of downstream channel
      3: "walls"  - all wall boundaries
      4: "fluid"  - fluid domain (2D cells)

    Args:
        H: Inlet channel height.
        h: Step height.
        upstream_length: Length of the upstream channel section.
        downstream_length: Length of the downstream channel section.
        nx_upstream: Number of cells in x-direction upstream.
        nx_downstream: Number of cells in x-direction downstream.
        ny_small: Number of cells in y-direction for the small channel.
        ny_large: Number of cells in y-direction for the step region.
        output_file: Path to the output .msh file.
    """
    L_up = upstream_length
    L_down = downstream_length
    L_total = L_up + L_down

    # --- Generate nodes ---
    nodes = []  # (tag, x, y, z)
    node_tag = 1

    # Block A: Upstream channel (0 <= x <= L_up, 0 <= y <= H)
    block_a_nodes = []  # [j][i] -> node tag
    for j in range(ny_small + 1):
        row = []
        for i in range(nx_upstream + 1):
            x = L_up * i / nx_upstream
            y = H * j / ny_small
            nodes.append((node_tag, x, y, 0.0))
            row.append(node_tag)
            node_tag += 1
        block_a_nodes.append(row)

    # Block B: Downstream lower (L_up <= x <= L_total, -h <= y <= 0)
    block_b_nodes = []
    for j in range(ny_large + 1):
        row = []
        for i in range(nx_downstream + 1):
            x = L_up + L_down * i / nx_downstream
            y = -h + h * j / ny_large
            nodes.append((node_tag, x, y, 0.0))
            row.append(node_tag)
            node_tag += 1
        block_b_nodes.append(row)

    # Block C: Downstream upper (L_up <= x <= L_total, 0 <= y <= H)
    block_c_nodes = []
    for j in range(ny_small + 1):
        row = []
        for i in range(nx_downstream + 1):
            x = L_up + L_down * i / nx_downstream
            y = H * j / ny_small
            nodes.append((node_tag, x, y, 0.0))
            row.append(node_tag)
            node_tag += 1
        block_c_nodes.append(row)

    # --- Generate elements ---
    elements = []
    elem_tag = 1

    # Boundary line elements
    # Inlet: left face of block A (x=0, y from 0 to H) - physical group 1
    for j in range(ny_small):
        n0 = block_a_nodes[j][0]
        n1 = block_a_nodes[j + 1][0]
        elements.append((elem_tag, 1, 1, 1, [n0, n1]))
        elem_tag += 1

    # Outlet: right face of blocks B and C (x=L_total) - physical group 2
    for j in range(ny_large):
        n0 = block_b_nodes[j][nx_downstream]
        n1 = block_b_nodes[j + 1][nx_downstream]
        elements.append((elem_tag, 1, 1, 2, [n0, n1]))
        elem_tag += 1
    for j in range(ny_small):
        n0 = block_c_nodes[j][nx_downstream]
        n1 = block_c_nodes[j + 1][nx_downstream]
        elements.append((elem_tag, 1, 1, 2, [n0, n1]))
        elem_tag += 1

    # Walls - physical group 3
    # Top wall of block A (y=H)
    for i in range(nx_upstream):
        n0 = block_a_nodes[ny_small][i]
        n1 = block_a_nodes[ny_small][i + 1]
        elements.append((elem_tag, 1, 1, 3, [n0, n1]))
        elem_tag += 1

    # Top wall of block C (y=H)
    for i in range(nx_downstream):
        n0 = block_c_nodes[ny_small][i]
        n1 = block_c_nodes[ny_small][i + 1]
        elements.append((elem_tag, 1, 1, 3, [n0, n1]))
        elem_tag += 1

    # Bottom wall of block B (y=-h)
    for i in range(nx_downstream):
        n0 = block_b_nodes[0][i]
        n1 = block_b_nodes[0][i + 1]
        elements.append((elem_tag, 1, 1, 3, [n0, n1]))
        elem_tag += 1

    # Step face: vertical wall at x=L_up, y from -h to 0
    n0 = block_b_nodes[ny_large][0]
    n1 = block_a_nodes[0][nx_upstream]
    elements.append((elem_tag, 1, 1, 3, [n0, n1]))
    elem_tag += 1

    # Bottom wall of block A (y=0, x from 0 to L_up) - this is the top of the step
    for i in range(nx_upstream):
        n0 = block_a_nodes[0][i]
        n1 = block_a_nodes[0][i + 1]
        elements.append((elem_tag, 1, 1, 3, [n0, n1]))
        elem_tag += 1

    # Fluid domain quad elements - physical group 4
    # Block A quads
    for j in range(ny_small):
        for i in range(nx_upstream):
            n0 = block_a_nodes[j][i]
            n1 = block_a_nodes[j][i + 1]
            n2 = block_a_nodes[j + 1][i + 1]
            n3 = block_a_nodes[j + 1][i]
            elements.append((elem_tag, 3, 2, 4, [n0, n1, n2, n3]))
            elem_tag += 1

    # Block B quads
    for j in range(ny_large):
        for i in range(nx_downstream):
            n0 = block_b_nodes[j][i]
            n1 = block_b_nodes[j][i + 1]
            n2 = block_b_nodes[j + 1][i + 1]
            n3 = block_b_nodes[j + 1][i]
            elements.append((elem_tag, 3, 2, 4, [n0, n1, n2, n3]))
            elem_tag += 1

    # Block C quads
    for j in range(ny_small):
        for i in range(nx_downstream):
            n0 = block_c_nodes[j][i]
            n1 = block_c_nodes[j][i + 1]
            n2 = block_c_nodes[j + 1][i + 1]
            n3 = block_c_nodes[j + 1][i]
            elements.append((elem_tag, 3, 2, 4, [n0, n1, n2, n3]))
            elem_tag += 1

    # --- Write Gmsh v4 ASCII file ---
    num_nodes = len(nodes)
    num_elements = len(elements)

    # Group elements into blocks by (entity_dim, entity_tag, elem_type)
    line_inlet = [e for e in elements if e[2] == 1 and e[3] == 1]
    line_outlet = [e for e in elements if e[2] == 1 and e[3] == 2]
    line_walls = [e for e in elements if e[2] == 1 and e[3] == 3]
    quad_fluid = [e for e in elements if e[2] == 2 and e[3] == 4]

    blocks = []
    if line_inlet:
        blocks.append((1, 1, 1, len(line_inlet), line_inlet))
    if line_outlet:
        blocks.append((1, 2, 1, len(line_outlet), line_outlet))
    if line_walls:
        blocks.append((1, 3, 1, len(line_walls), line_walls))
    if quad_fluid:
        blocks.append((2, 4, 3, len(quad_fluid), quad_fluid))

    with open(output_file, "w") as f:
        f.write("$MeshFormat\n")
        f.write("4.1 0 8\n")
        f.write("$EndMeshFormat\n")

        # Physical names
        f.write("$PhysicalNames\n")
        f.write("4\n")
        f.write('1 1 "inlet"\n')
        f.write('1 2 "outlet"\n')
        f.write('1 3 "walls"\n')
        f.write('2 4 "fluid"\n')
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
    print(f"    Inlet boundary lines: {len(line_inlet)}")
    print(f"    Outlet boundary lines: {len(line_outlet)}")
    print(f"    Wall boundary lines: {len(line_walls)}")
    print(f"    Fluid quads: {len(quad_fluid)}")


def main():
    parser = argparse.ArgumentParser(description="Generate backward-facing step mesh")
    parser.add_argument("--nx_upstream", type=int, default=15,
                        help="Cells in x-direction upstream (default: 15)")
    parser.add_argument("--nx_downstream", type=int, default=60,
                        help="Cells in x-direction downstream (default: 60)")
    parser.add_argument("--ny_small", type=int, default=10,
                        help="Cells in y-direction small channel (default: 10)")
    parser.add_argument("--ny_large", type=int, default=10,
                        help="Cells in y-direction step region (default: 10)")
    parser.add_argument("--output", type=str, default="backward_step.msh",
                        help="Output mesh file (default: backward_step.msh)")
    args = parser.parse_args()

    generate_backward_step_mesh(
        nx_upstream=args.nx_upstream,
        nx_downstream=args.nx_downstream,
        ny_small=args.ny_small,
        ny_large=args.ny_large,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
