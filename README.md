# SyFluid v0.1.0

**Industrial-grade Computational Fluid Dynamics (CFD) Software**

Author: Shiyuan

---

## Overview

SyFluid is a from-scratch CFD solver built entirely in **Rust**, using the **Finite Volume Method (FVM)** for spatial discretization. It supports 2D/3D steady and transient simulations with a complete pre-processing, solving, and post-processing pipeline.

> **Note**: This is a Phase 1 (MVP) release. The core infrastructure is in place with a working SIMPLE solver for incompressible laminar flow. Advanced features (turbulence, compressible flow, multiphase) have defined interfaces and are planned for future phases.

## Features

### Core Solver
- **Pressure-based solver**: SIMPLE algorithm for incompressible/weakly compressible flow
- **Spatial discretization**: Second-order upwind, Green-Gauss gradient, Rhie-Chow interpolation
- **Linear solvers**: Conjugate Gradient (CG), BiCGSTAB, GMRES(m) with ILU0 preconditioning
- **Time discretization**: Steady-state (Phase 1), transient planned for Phase 2

### Mesh System
- Unstructured mesh support (tetrahedral, hexahedral, polyhedral)
- Gmsh ASCII v4 format reader (.msh)
- Mesh quality assessment (non-orthogonality, skewness, aspect ratio)
- 2D and 3D mesh support

### Boundary Conditions
- Velocity inlet (fixed velocity, turbulence specification)
- Pressure outlet (gauge pressure, backflow suppression)
- Wall (no-slip, slip, moving wall)
- Symmetry, Outflow, Far-field, Empty (2D)

### Material Properties
- Built-in fluid libraries (air, water)
- Ideal gas equation of state
- Sutherland's law for temperature-dependent viscosity
- Boussinesq approximation for buoyancy

### Turbulence Models (Interface Defined)
- Spalart-Allmaras (1-equation)
- k-epsilon Standard / RNG / Realizable (2-equation)
- k-omega SST (2-equation)
- LES: Smagorinsky-Lilly, WALE

### I/O & Post-processing
- VTK unstructured grid output (.vtu) — compatible with ParaView
- PVD time-series files for transient results
- CSV output for probe/monitor data
- Force and moment computation (lift/drag coefficients)
- Probe point sampling

### Parallel Computing
- Rayon-based shared-memory parallelism
- BFS-based mesh partitioning
- Parallel field operations

## Project Structure

```
syfluid/
├── Cargo.toml
├── src/
│   ├── main.rs              # CLI entry point
│   ├── lib.rs               # Library root
│   ├── geometry/            # Vector3D, Tensor3D
│   ├── mesh/                # Cell, Face, Node, Gmsh reader, quality
│   ├── material/            # Fluid properties, ideal gas
│   ├── discretization/      # FVM, gradient, convection, diffusion, flux
│   ├── solver/              # SIMPLE, linear solvers (CG, BiCGSTAB, GMRES)
│   ├── turbulence/          # SA, k-ε, k-ω SST, LES interfaces
│   ├── boundary/            # BC types and application
│   ├── io/                  # VTK, CSV, TOML config
│   ├── parallel/            # Rayon parallel ops, partitioning
│   └── postprocess/         # Forces, probes
└── examples/
    └── cavity/              # Lid-driven cavity flow
        ├── case.toml
        ├── cavity.msh
        └── generate_mesh.py
```

## Quick Start

### Build

```bash
cargo build --release
```

### Run a Simulation

```bash
# Using the CLI
./target/release/syfluid examples/cavity/case.toml

# With verbose logging
RUST_LOG=debug ./target/release/syfluid examples/cavity/case.toml
```

### Run Tests

```bash
cargo test
```

### Configuration

Each simulation is driven by a TOML configuration file:

```toml
[case]
name = "cavity"
dimension = 2
mesh_file = "cavity.msh"

[solver]
type = "pressure-based"
scheme = "SIMPLE"
space_discretization = "second_order_upwind"
time_discretization = "steady"
max_iterations = 1000
convergence_criteria = 1e-6

[material]
type = "air"
temperature = 300.0
pressure = 101325.0

[[boundary]]
name = "inlet"
type = "velocity-inlet"
velocity = [1.0, 0.0, 0.0]

[[boundary]]
name = "outlet"
type = "pressure-outlet"
pressure = 0.0

[[boundary]]
name = "walls"
type = "wall"

[output]
format = "vtk"
interval = 100
monitor_points = [[0.5, 0.5, 0.0]]
```

## Example: Lid-Driven Cavity Flow

The `examples/cavity/` directory contains a classic CFD validation case:

1. **Generate the mesh** (requires Gmsh):
   ```bash
   cd examples/cavity
   python3 generate_mesh.py
   ```

2. **Run the simulation**:
   ```bash
   ../../target/release/syfluid case.toml
   ```

3. **Visualize results** in ParaView:
   - Open `results/cavity_0.vtu`

## Technical Details

### Numerical Methods
| Component | Method |
|-----------|--------|
| Spatial discretization | Finite Volume Method (FVM) |
| Pressure-velocity coupling | SIMPLE (Rhie-Chow interpolation) |
| Convection scheme | Second-order upwind |
| Gradient | Green-Gauss cell-based |
| Diffusion | Orthogonal + non-orthogonal correction |
| Linear solver | CG/BiCGSTAB/GMRES + ILU0 |

### Sparse Matrix Format
Custom CSR (Compressed Sparse Row) implementation with:
- COO accumulation phase for efficient assembly
- CSR finalization for fast SpMV
- ILU0 preconditioning

### Performance
- Rayon parallelism for field operations and cell loops
- LTO-optimized release builds
- Zero-allocation hot paths where possible

## Roadmap

### Phase 1 (Current - v0.1.0)
- [x] Geometry and vector operations
- [x] Gmsh mesh reader
- [x] FVM discretization framework
- [x] SIMPLE algorithm (laminar, steady)
- [x] Basic boundary conditions
- [x] VTK output
- [x] Linear solvers (CG, BiCGSTAB, GMRES + ILU0)
- [x] Lid-driven cavity example

### Phase 2 (Planned)
- [ ] Turbulence models (k-epsilon, k-omega SST)
- [ ] Density-based solver (compressible flow)
- [ ] Energy equation and heat transfer
- [ ] VOF multiphase
- [ ] Rayon parallelization of cell loops
- [ ] Adaptive time stepping
- [ ] Standard validation cases (NACA0012, backward-facing step)

### Phase 3 (Future)
- [ ] LES models
- [ ] Dynamic mesh / sliding mesh
- [ ] Chemical reaction flow
- [ ] MPI distributed parallelism
- [ ] GUI (Tauri/Iced)

## Dependencies

| Crate | Purpose |
|-------|---------|
| `nalgebra` | Linear algebra primitives |
| `ndarray` | N-dimensional arrays |
| `rayon` | Data parallelism |
| `toml` + `serde` | Configuration parsing |
| `tracing` | Structured logging |
| `thiserror` | Error handling |

## License

MIT

## Citation

If you use SyFluid in your research, please cite:

```
SyFluid v0.1.0 - Industrial-grade CFD Software
Author: Shiyuan
https://github.com/ShiyuanTech/syfluid
```
