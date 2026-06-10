# SyFluid v0.2.0

**Industrial-grade Computational Fluid Dynamics (CFD) Software**

Author: Shiyuan

---

## Overview

SyFluid is a from-scratch CFD solver built entirely in **Rust**, using the **Finite Volume Method (FVM)** for spatial discretization. It supports 2D/3D steady and transient simulations with a complete pre-processing, solving, and post-processing pipeline.

> **Note**: This is a Phase 2 release. In addition to the core SIMPLE solver, this version adds density-based compressible flow, turbulence models, energy equation, VOF multiphase, adaptive time stepping, and Rayon parallelization.

## Features

### Core Solvers
- **Pressure-based solver**: SIMPLE algorithm for incompressible/weakly compressible flow
- **Density-based solver**: Compressible Euler equations with Roe, AUSM, and Van Leer flux schemes
- **Spatial discretization**: Second-order upwind, Green-Gauss gradient, Rhie-Chow interpolation
- **Linear solvers**: Conjugate Gradient (CG), BiCGSTAB, GMRES(m) with ILU0 preconditioning
- **Time discretization**: Steady-state and transient with adaptive time stepping

### Turbulence Models
- **Spalart-Allmaras** (1-equation)
- **k-epsilon** Standard / RNG / Realizable (2-equation)
- **k-omega SST** (2-equation)
- **LES**: Smagorinsky-Lilly, WALE

### Compressible Flow (Density-Based Solver)
- **Flux schemes**: Roe approximate Riemann solver, AUSM, Van Leer flux vector splitting
- **Reconstruction**: First-order and MUSCL second-order
- **Time integration**: Explicit Euler, 4-stage Runge-Kutta
- **Boundary conditions**: Far-field, supersonic inlet/outlet, reflective wall

### Energy Equation and Heat Transfer
- Enthalpy-based energy equation
- Conjugate heat transfer interface
- Temperature-dependent material properties
- Boussinesq approximation for buoyancy-driven flows

### Multiphase (VOF)
- Volume of Fluid (VOF) method for interface capturing
- Piecewise Linear Interface Calculation (PLIC) reconstruction
- Surface tension modeling
- Phase property interpolation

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

### Adaptive Time Stepping
- CFL-based adaptive time step computation
- Configurable CFL target, growth/shrink factors
- dt_min / dt_max clamping
- Per-cell CFL field computation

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
- Parallel cell loop execution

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
│   ├── solver/              # SIMPLE, density-based, energy, multiphase, linear solvers
│   ├── turbulence/          # SA, k-ε, k-ω SST, LES implementations
│   ├── boundary/            # BC types and application
│   ├── io/                  # VTK, CSV, TOML config
│   ├── parallel/            # Rayon parallel ops, partitioning
│   └── postprocess/         # Forces, probes
└── examples/
    ├── cavity/              # Lid-driven cavity flow
    │   ├── case.toml
    │   ├── cavity.msh
    │   └── generate_mesh.py
    ├── naca0012/            # NACA 0012 airfoil (compressible)
    │   └── case.toml
    └── backward_step/       # Backward-facing step (turbulent)
        └── case.toml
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

### Compressible Flow Configuration

```toml
[case]
name = "naca0012"
dimension = 2
mesh_file = "naca0012.msh"

[solver]
type = "density-based"
flux_scheme = "roe"
time_discretization = "transient"
max_iterations = 5000
convergence_criteria = 1e-6

[timestep]
cfl = 1.0
dt_min = 1e-8
dt_max = 1e-3
growth_factor = 1.2
shrink_factor = 0.5

[material]
type = "ideal-gas"
gamma = 1.4
mach = 0.8
```

## Example Cases

### Lid-Driven Cavity Flow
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

### NACA 0012 Airfoil
Compressible flow over a NACA 0012 airfoil at transonic Mach numbers:

```bash
cd examples/naca0012
../../target/release/syfluid case.toml
```

### Backward-Facing Step
Turbulent flow over a backward-facing step (validation with k-epsilon model):

```bash
cd examples/backward_step
../../target/release/syfluid case.toml
```

## Technical Details

### Numerical Methods
| Component | Method |
|-----------|--------|
| Spatial discretization | Finite Volume Method (FVM) |
| Pressure-velocity coupling | SIMPLE (Rhie-Chow interpolation) |
| Compressible flux | Roe / AUSM / Van Leer |
| Convection scheme | Second-order upwind / MUSCL |
| Gradient | Green-Gauss cell-based |
| Diffusion | Orthogonal + non-orthogonal correction |
| Linear solver | CG/BiCGSTAB/GMRES + ILU0 |
| Time integration | Explicit Euler / RK4 / Adaptive CFL |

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

### Phase 1 (v0.1.0)
- [x] Geometry and vector operations
- [x] Gmsh mesh reader
- [x] FVM discretization framework
- [x] SIMPLE algorithm (laminar, steady)
- [x] Basic boundary conditions
- [x] VTK output
- [x] Linear solvers (CG, BiCGSTAB, GMRES + ILU0)
- [x] Lid-driven cavity example

### Phase 2 (v0.2.0 - Current)
- [x] Turbulence models (k-epsilon, k-omega SST)
- [x] Density-based solver (compressible flow)
- [x] Energy equation and heat transfer
- [x] VOF multiphase
- [x] Rayon parallelization of cell loops
- [x] Adaptive time stepping
- [x] Standard validation cases (NACA0012, backward-facing step)

### Phase 3 (Future)
- [ ] LES models (advanced)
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
SyFluid v0.2.0 - Industrial-grade CFD Software
Author: Shiyuan
https://github.com/ShiyuanTech/syfluid
```
