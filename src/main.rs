//! SyFluid - Industrial-grade Computational Fluid Dynamics (CFD) software.
//!
//! CLI entry point for running CFD simulations from TOML configuration files.
//!
//! Author: Shiyuan

use std::path::Path;
use std::process;

use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use syfluid::io::config::CaseConfig;
use syfluid::io::vtk::{FieldData, write_vtu};
use syfluid::material::Fluid;
use syfluid::mesh::io_gmsh::read_gmsh;
use syfluid::mesh::quality::check_mesh_quality;
use syfluid::solver::simple::{SimpleConfig, SimpleSolver};
use syfluid::solver::linear_solver::SolverConfig;
use syfluid::VERSION;

fn main() {
    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    info!("SyFluid v{} - Industrial CFD Solver", VERSION);
    info!("Author: Shiyuan");

    // Parse command line arguments
    let args: Vec<String> = std::env::args().collect();

    match args.len() {
        1 => {
            print_usage();
            process::exit(0);
        }
        2 if args[1] == "--help" || args[1] == "-h" => {
            print_usage();
            process::exit(0);
        }
        2 if args[1] == "--version" || args[1] == "-V" => {
            println!("SyFluid v{}", VERSION);
            process::exit(0);
        }
        2 if args[1] == "--gui" => {
            if let Err(e) = syfluid::gui::run_gui() {
                error!("GUI error: {}", e);
                process::exit(1);
            }
            return;
        }
        2 => {
            let config_path = &args[1];
            if let Err(e) = run_simulation(config_path) {
                error!("Simulation failed: {}", e);
                process::exit(1);
            }
        }
        _ => {
            error!("Too many arguments. Usage: syfluid <config.toml>");
            process::exit(1);
        }
    }
}

fn print_usage() {
    println!("SyFluid v{} - Industrial CFD Solver", VERSION);
    println!();
    println!("USAGE:");
    println!("    syfluid <config.toml>    Run a CFD simulation from TOML config");
    println!("    syfluid --gui            Launch the graphical user interface");
    println!("    syfluid --help           Show this help message");
    println!("    syfluid --version        Show version information");
    println!();
    println!("EXAMPLES:");
    println!("    syfluid examples/cavity/case.toml");
    println!("    syfluid examples/naca0012/case.toml");
}

fn run_simulation(config_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let config_path = Path::new(config_path);

    // Load configuration
    info!("Loading configuration from {:?}", config_path);
    let config = CaseConfig::from_file(config_path)?;
    info!("Case: {} ({}D)", config.case.name, config.case.dimension);

    // Resolve mesh file path relative to config file directory
    let config_dir = config_path
        .parent()
        .unwrap_or_else(|| Path::new("."));
    let mesh_path = config_dir.join(&config.case.mesh_file);

    // Read mesh
    info!("Reading mesh from {:?}", mesh_path);
    let mesh_file = std::fs::File::open(&mesh_path)?;
    let mesh = read_gmsh(mesh_file)?;
    info!(
        "Mesh loaded: {} cells, {} faces, {} nodes",
        mesh.num_cells(),
        mesh.num_faces(),
        mesh.num_nodes()
    );

    // Check mesh quality
    let quality_report = check_mesh_quality(&mesh);
    if quality_report.has_warnings() {
        warn!("Mesh quality warnings:\n{}", quality_report);
    } else {
        info!("Mesh quality: OK");
    }

    // Set up fluid
    let fluid = match config.material.material_type.to_lowercase().as_str() {
        "air" => Fluid::air(),
        "water" => Fluid::water(),
        other => {
            warn!("Unknown material type '{}', defaulting to air", other);
            Fluid::air()
        }
    };
    info!(
        "Fluid: {} (rho={:.3} kg/m³, mu={:.3e} Pa·s)",
        config.material.material_type,
        fluid.density,
        fluid.dynamic_viscosity
    );

    // Configure SIMPLE solver
    let momentum_solver = SolverConfig {
        max_iterations: 500,
        tolerance: 1e-6,
        ..Default::default()
    };
    let pressure_solver = SolverConfig {
        max_iterations: 1000,
        tolerance: 1e-6,
        ..Default::default()
    };

    let simple_config = SimpleConfig {
        pressure_relaxation: 0.3,
        momentum_relaxation: 0.7,
        max_outer_iterations: config.solver.max_iterations,
        convergence_tolerance: config.solver.convergence_criteria,
        momentum_solver_config: momentum_solver,
        pressure_solver_config: pressure_solver,
    };

    info!(
        "Solver: {} / {}, max_iter={}, tol={:.1e}",
        config.solver.solver_type,
        config.solver.scheme,
        config.solver.max_iterations,
        config.solver.convergence_criteria
    );

    // Run SIMPLE solver
    let mut solver = SimpleSolver::new(simple_config, mesh, fluid);
    info!("Starting SIMPLE iterations...");
    let result = solver.solve()?;

    if result.converged {
        info!(
            "Converged in {} iterations! Final residuals: continuity={:.3e}, Ux={:.3e}, Uy={:.3e}",
            result.iterations,
            result.final_residuals.continuity,
            result.final_residuals.momentum_x,
            result.final_residuals.momentum_y,
        );
    } else {
        warn!(
            "Not converged after {} iterations. Final residuals: continuity={:.3e}, Ux={:.3e}, Uy={:.3e}",
            result.iterations,
            result.final_residuals.continuity,
            result.final_residuals.momentum_x,
            result.final_residuals.momentum_y,
        );
    }

    // Write VTK output
    let output_dir = config_dir.join("results");
    std::fs::create_dir_all(&output_dir)?;

    let vtu_path = output_dir.join(format!("{}_0.vtu", config.case.name));
    let pressure_data: Vec<f64> = solver.pressure.values.clone();
    let velocity_data: Vec<[f64; 3]> = solver
        .velocity
        .x
        .values
        .iter()
        .zip(&solver.velocity.y.values)
        .zip(&solver.velocity.z.values)
        .map(|((&u, &v), &w)| [u, v, w])
        .collect();

    let fields = vec![
        FieldData::Scalar {
            name: "pressure".to_string(),
            values: pressure_data,
        },
        FieldData::Vector {
            name: "velocity".to_string(),
            values: velocity_data,
        },
    ];

    write_vtu(&vtu_path, &solver.mesh, &fields)?;
    info!("Results written to {:?}", vtu_path);

    // Write residual history to CSV
    let csv_path = output_dir.join(format!("{}_residuals.csv", config.case.name));
    let mut csv_writer = syfluid::io::csv::CsvWriter::create(
        &csv_path,
        vec![
            "iteration".to_string(),
            "continuity".to_string(),
            "momentum_x".to_string(),
            "momentum_y".to_string(),
            "momentum_z".to_string(),
        ],
    )?;

    for (i, res) in result.residual_history.iter().enumerate() {
        csv_writer.write_row(&[
            (i + 1) as f64,
            res.continuity,
            res.momentum_x,
            res.momentum_y,
            res.momentum_z,
        ])?;
    }
    info!("Residual history written to {:?}", csv_path);

    info!("Simulation complete.");
    Ok(())
}
