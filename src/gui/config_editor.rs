//! Configuration editor submodule for the SyFluid GUI.
//!
//! Provides a form-based interface for creating and editing TOML case
//! configurations. Users can modify case metadata, solver settings,
//! material properties, turbulence models, boundary conditions, and
//! output preferences.
//!
//! Author: Shiyuan

use crate::io::config::{
    BoundaryConfig, CaseConfig, CaseInfo, MaterialConfig, OutputConfig, SolverConfig,
    TurbulenceConfig,
};
use iced::widget::{button, column, container, pick_list, row, text, text_input, Column, Rule};
use iced::{Element, Length};

/// State for the configuration editor tab.
///
/// Holds all form fields that mirror the [`CaseConfig`] structure,
/// allowing the user to edit values before serializing to TOML.
#[derive(Debug, Clone)]
pub struct ConfigEditorState {
    /// Case name.
    pub case_name: String,
    /// Spatial dimension (2 or 3).
    pub dimension: usize,
    /// Path to the mesh file.
    pub mesh_file: String,
    /// Solver type string.
    pub solver_type: String,
    /// Pressure-velocity coupling scheme.
    pub scheme: String,
    /// Spatial discretization scheme.
    pub space_discretization: String,
    /// Temporal discretization scheme.
    pub time_discretization: String,
    /// Maximum number of outer iterations.
    pub max_iterations: String,
    /// Residual convergence threshold.
    pub convergence_criteria: String,
    /// Material model type.
    pub material_type: String,
    /// Reference temperature [K].
    pub temperature: String,
    /// Reference pressure [Pa].
    pub pressure: String,
    /// Whether turbulence is enabled.
    pub turbulence_enabled: bool,
    /// Turbulence model name.
    pub turbulence_model: String,
    /// Turbulence intensity.
    pub turbulence_intensity: String,
    /// Turbulence viscosity ratio.
    pub viscosity_ratio: String,
    /// Boundary condition entries.
    pub boundaries: Vec<BoundaryEntry>,
    /// Output file format.
    pub output_format: String,
    /// Output interval (iterations between writes).
    pub output_interval: String,
    /// Status message shown after save/load.
    pub status_message: String,
}

/// A single boundary condition entry in the editor.
#[derive(Debug, Clone)]
pub struct BoundaryEntry {
    /// Patch name.
    pub name: String,
    /// Boundary condition type.
    pub bc_type: String,
    /// Velocity x component.
    pub vel_x: String,
    /// Velocity y component.
    pub vel_y: String,
    /// Velocity z component.
    pub vel_z: String,
    /// Pressure value.
    pub pressure: String,
    /// Wall motion type.
    pub motion: String,
}

impl Default for ConfigEditorState {
    fn default() -> Self {
        Self {
            case_name: String::from("cavity"),
            dimension: 3,
            mesh_file: String::from("cavity.msh"),
            solver_type: String::from("simple"),
            scheme: String::from("SIMPLEC"),
            space_discretization: String::from("second-order-upwind"),
            time_discretization: String::from("steady"),
            max_iterations: String::from("1000"),
            convergence_criteria: String::from("1e-6"),
            material_type: String::from("constant"),
            temperature: String::from("300.0"),
            pressure: String::from("101325.0"),
            turbulence_enabled: false,
            turbulence_model: String::from("k-omega-sst"),
            turbulence_intensity: String::from("0.05"),
            viscosity_ratio: String::from("10.0"),
            boundaries: vec![BoundaryEntry::default()],
            output_format: String::from("vtu"),
            output_interval: String::from("100"),
            status_message: String::new(),
        }
    }
}

impl Default for BoundaryEntry {
    fn default() -> Self {
        Self {
            name: String::from("wall"),
            bc_type: String::from("wall"),
            vel_x: String::from("0.0"),
            vel_y: String::from("0.0"),
            vel_z: String::from("0.0"),
            pressure: String::from("0.0"),
            motion: String::from("stationary"),
        }
    }
}

/// Messages produced by the configuration editor.
#[derive(Debug, Clone)]
pub enum Message {
    /// Case name changed.
    CaseNameChanged(String),
    /// Dimension selection changed.
    DimensionSelected(usize),
    /// Mesh file path changed.
    MeshFileChanged(String),
    /// Solver type changed.
    SolverTypeChanged(String),
    /// Scheme changed.
    SchemeChanged(String),
    /// Spatial discretization changed.
    SpaceDiscretizationChanged(String),
    /// Temporal discretization changed.
    TimeDiscretizationChanged(String),
    /// Max iterations changed.
    MaxIterationsChanged(String),
    /// Convergence criteria changed.
    ConvergenceCriteriaChanged(String),
    /// Material type changed.
    MaterialTypeChanged(String),
    /// Temperature changed.
    TemperatureChanged(String),
    /// Pressure changed.
    PressureChanged(String),
    /// Turbulence enabled/disabled toggled.
    TurbulenceToggled,
    /// Turbulence model changed.
    TurbulenceModelChanged(String),
    /// Turbulence intensity changed.
    TurbulenceIntensityChanged(String),
    /// Viscosity ratio changed.
    ViscosityRatioChanged(String),
    /// Add a new boundary condition entry.
    AddBoundary,
    /// Remove a boundary condition entry at the given index.
    RemoveBoundary(usize),
    /// Boundary name changed at the given index.
    BoundaryNameChanged(usize, String),
    /// Boundary type changed at the given index.
    BoundaryTypeChanged(usize, String),
    /// Boundary velocity-x changed at the given index.
    BoundaryVelXChanged(usize, String),
    /// Boundary velocity-y changed at the given index.
    BoundaryVelYChanged(usize, String),
    /// Boundary velocity-z changed at the given index.
    BoundaryVelZChanged(usize, String),
    /// Boundary pressure changed at the given index.
    BoundaryPressureChanged(usize, String),
    /// Boundary motion changed at the given index.
    BoundaryMotionChanged(usize, String),
    /// Output format changed.
    OutputFormatChanged(String),
    /// Output interval changed.
    OutputIntervalChanged(String),
    /// Save the current configuration to a TOML file.
    SaveConfig,
    /// Load a configuration from a TOML file.
    LoadConfig,
}

/// Update the configuration editor state in response to a message.
pub fn update(state: &mut ConfigEditorState, message: Message) {
    match message {
        Message::CaseNameChanged(v) => state.case_name = v,
        Message::DimensionSelected(v) => state.dimension = v,
        Message::MeshFileChanged(v) => state.mesh_file = v,
        Message::SolverTypeChanged(v) => state.solver_type = v,
        Message::SchemeChanged(v) => state.scheme = v,
        Message::SpaceDiscretizationChanged(v) => state.space_discretization = v,
        Message::TimeDiscretizationChanged(v) => state.time_discretization = v,
        Message::MaxIterationsChanged(v) => state.max_iterations = v,
        Message::ConvergenceCriteriaChanged(v) => state.convergence_criteria = v,
        Message::MaterialTypeChanged(v) => state.material_type = v,
        Message::TemperatureChanged(v) => state.temperature = v,
        Message::PressureChanged(v) => state.pressure = v,
        Message::TurbulenceToggled => state.turbulence_enabled = !state.turbulence_enabled,
        Message::TurbulenceModelChanged(v) => state.turbulence_model = v,
        Message::TurbulenceIntensityChanged(v) => state.turbulence_intensity = v,
        Message::ViscosityRatioChanged(v) => state.viscosity_ratio = v,
        Message::AddBoundary => {
            state.boundaries.push(BoundaryEntry {
                name: String::from("new_patch"),
                bc_type: String::from("wall"),
                vel_x: String::from("0.0"),
                vel_y: String::from("0.0"),
                vel_z: String::from("0.0"),
                pressure: String::from("0.0"),
                motion: String::from("stationary"),
            });
        }
        Message::RemoveBoundary(idx) => {
            if state.boundaries.len() > 1 {
                state.boundaries.remove(idx);
            }
        }
        Message::BoundaryNameChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.name = v;
            }
        }
        Message::BoundaryTypeChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.bc_type = v;
            }
        }
        Message::BoundaryVelXChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.vel_x = v;
            }
        }
        Message::BoundaryVelYChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.vel_y = v;
            }
        }
        Message::BoundaryVelZChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.vel_z = v;
            }
        }
        Message::BoundaryPressureChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.pressure = v;
            }
        }
        Message::BoundaryMotionChanged(idx, v) => {
            if let Some(b) = state.boundaries.get_mut(idx) {
                b.motion = v;
            }
        }
        Message::OutputFormatChanged(v) => state.output_format = v,
        Message::OutputIntervalChanged(v) => state.output_interval = v,
        Message::SaveConfig => match build_config(state) {
            Ok(config) => match toml::to_string_pretty(&config) {
                Ok(toml_str) => {
                    state.status_message = format!(
                        "Configuration generated successfully ({} bytes). Paste into a .toml file.",
                        toml_str.len()
                    );
                }
                Err(e) => {
                    state.status_message = format!("TOML serialization error: {e}");
                }
            },
            Err(e) => {
                state.status_message = format!("Validation error: {e}");
            }
        },
        Message::LoadConfig => {
            state.status_message = String::from(
                "Load from file: use CLI `syfluid config.toml` or paste TOML content.",
            );
        }
    }
}

/// Build a [`CaseConfig`] from the current editor state.
///
/// Returns an error message string if any field fails to parse.
fn build_config(state: &ConfigEditorState) -> Result<CaseConfig, String> {
    let max_iterations = state
        .max_iterations
        .parse::<usize>()
        .map_err(|e| format!("max_iterations: {e}"))?;

    let convergence_criteria = state
        .convergence_criteria
        .parse::<f64>()
        .map_err(|e| format!("convergence_criteria: {e}"))?;

    let temperature = state
        .temperature
        .parse::<f64>()
        .map_err(|e| format!("temperature: {e}"))?;

    let pressure = state
        .pressure
        .parse::<f64>()
        .map_err(|e| format!("pressure: {e}"))?;

    let output_interval = state
        .output_interval
        .parse::<usize>()
        .map_err(|e| format!("output_interval: {e}"))?;

    let turbulence = if state.turbulence_enabled {
        let intensity = state
            .turbulence_intensity
            .parse::<f64>()
            .map_err(|e| format!("turbulence_intensity: {e}"))?;
        let viscosity_ratio = state
            .viscosity_ratio
            .parse::<f64>()
            .map_err(|e| format!("viscosity_ratio: {e}"))?;
        Some(TurbulenceConfig {
            model: state.turbulence_model.clone(),
            intensity,
            viscosity_ratio,
        })
    } else {
        None
    };

    let mut boundaries = Vec::new();
    for b in &state.boundaries {
        let vel_x = b.vel_x.parse::<f64>().map_err(|e| format!("vel_x: {e}"))?;
        let vel_y = b.vel_y.parse::<f64>().map_err(|e| format!("vel_y: {e}"))?;
        let vel_z = b.vel_z.parse::<f64>().map_err(|e| format!("vel_z: {e}"))?;
        let bc_pressure = b.pressure.parse::<f64>().map_err(|e| format!("pressure: {e}"))?;

        boundaries.push(BoundaryConfig {
            name: b.name.clone(),
            bc_type: b.bc_type.clone(),
            velocity: Some([vel_x, vel_y, vel_z]),
            pressure: Some(bc_pressure),
            turbulence_intensity: None,
            turbulence_length_scale: None,
            motion: if b.motion.is_empty() {
                None
            } else {
                Some(b.motion.clone())
            },
        });
    }

    Ok(CaseConfig {
        case: CaseInfo {
            name: state.case_name.clone(),
            dimension: state.dimension,
            mesh_file: state.mesh_file.clone(),
        },
        solver: SolverConfig {
            solver_type: state.solver_type.clone(),
            scheme: state.scheme.clone(),
            space_discretization: state.space_discretization.clone(),
            time_discretization: state.time_discretization.clone(),
            max_iterations,
            convergence_criteria,
        },
        material: MaterialConfig {
            material_type: state.material_type.clone(),
            temperature,
            pressure,
        },
        turbulence,
        boundary: boundaries,
        output: OutputConfig {
            format: state.output_format.clone(),
            interval: output_interval,
            monitor_points: None,
        },
    })
}

/// Dimension choices for the pick list.
const DIMENSIONS: [usize; 2] = [2, 3];

/// Helper text for solver type options.
const SOLVER_TYPE_HINT: &str = "simple / piso / coupled";
/// Helper text for scheme options.
const SCHEME_HINT: &str = "SIMPLE / SIMPLEC / PISO";
/// Helper text for spatial discretization options.
const SPACE_DISC_HINT: &str = "first-order-upwind / second-order-upwind / quick";
/// Helper text for temporal discretization options.
const TIME_DISC_HINT: &str = "steady / euler / crank-nicolson";
/// Helper text for material type options.
const MATERIAL_TYPE_HINT: &str = "constant / ideal-gas / polynomial";
/// Helper text for turbulence model options.
const TURB_MODEL_HINT: &str = "k-epsilon / k-omega-sst / spalart-allmaras / les-smagorinsky";
/// Helper text for boundary type options.
const BC_TYPE_HINT: &str = "inlet / outlet / wall / symmetry";
/// Helper text for output format options.
const OUTPUT_FORMAT_HINT: &str = "vtu / vtk / ensight";

/// Produce the view for the configuration editor tab.
pub fn view(state: &ConfigEditorState) -> Element<'_, Message> {
    let case_section = column![
        text("Case Configuration").size(18),
        row![
            text("Name:").width(Length::Fixed(140.0)),
            text_input("case name", &state.case_name)
                .on_input(Message::CaseNameChanged)
                .width(Length::Fill),
        ]
        .spacing(8),
        row![
            text("Dimension:").width(Length::Fixed(140.0)),
            pick_list(DIMENSIONS, Some(state.dimension), Message::DimensionSelected)
                .width(Length::Fixed(80.0)),
        ]
        .spacing(8),
        row![
            text("Mesh File:").width(Length::Fixed(140.0)),
            text_input("mesh file path", &state.mesh_file)
                .on_input(Message::MeshFileChanged)
                .width(Length::Fill),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let solver_section = column![
        text("Solver Settings").size(18),
        row![
            text("Type:").width(Length::Fixed(140.0)),
            text_input(SOLVER_TYPE_HINT, &state.solver_type)
                .on_input(Message::SolverTypeChanged)
                .width(Length::Fixed(120.0)),
        ]
        .spacing(8),
        row![
            text("Scheme:").width(Length::Fixed(140.0)),
            text_input(SCHEME_HINT, &state.scheme)
                .on_input(Message::SchemeChanged)
                .width(Length::Fixed(120.0)),
        ]
        .spacing(8),
        row![
            text("Space Disc.:").width(Length::Fixed(140.0)),
            text_input(SPACE_DISC_HINT, &state.space_discretization)
                .on_input(Message::SpaceDiscretizationChanged)
                .width(Length::Fixed(200.0)),
        ]
        .spacing(8),
        row![
            text("Time Disc.:").width(Length::Fixed(140.0)),
            text_input(TIME_DISC_HINT, &state.time_discretization)
                .on_input(Message::TimeDiscretizationChanged)
                .width(Length::Fixed(160.0)),
        ]
        .spacing(8),
        row![
            text("Max Iterations:").width(Length::Fixed(140.0)),
            text_input("1000", &state.max_iterations)
                .on_input(Message::MaxIterationsChanged)
                .width(Length::Fixed(100.0)),
        ]
        .spacing(8),
        row![
            text("Convergence:").width(Length::Fixed(140.0)),
            text_input("1e-6", &state.convergence_criteria)
                .on_input(Message::ConvergenceCriteriaChanged)
                .width(Length::Fixed(100.0)),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let material_section = column![
        text("Material Properties").size(18),
        row![
            text("Type:").width(Length::Fixed(140.0)),
            text_input(MATERIAL_TYPE_HINT, &state.material_type)
                .on_input(Message::MaterialTypeChanged)
                .width(Length::Fixed(120.0)),
        ]
        .spacing(8),
        row![
            text("Temperature [K]:").width(Length::Fixed(140.0)),
            text_input("300.0", &state.temperature)
                .on_input(Message::TemperatureChanged)
                .width(Length::Fixed(100.0)),
        ]
        .spacing(8),
        row![
            text("Pressure [Pa]:").width(Length::Fixed(140.0)),
            text_input("101325.0", &state.pressure)
                .on_input(Message::PressureChanged)
                .width(Length::Fixed(100.0)),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let turbulence_label = if state.turbulence_enabled {
        "Turbulence: ON"
    } else {
        "Turbulence: OFF"
    };
    let mut turbulence_section = column![
        text("Turbulence Model").size(18),
        button(turbulence_label).on_press(Message::TurbulenceToggled),
    ]
    .spacing(8);

    if state.turbulence_enabled {
        turbulence_section = turbulence_section.push(
            column![
                row![
                    text("Model:").width(Length::Fixed(140.0)),
                    text_input(TURB_MODEL_HINT, &state.turbulence_model)
                        .on_input(Message::TurbulenceModelChanged)
                        .width(Length::Fixed(180.0)),
                ]
                .spacing(8),
                row![
                    text("Intensity:").width(Length::Fixed(140.0)),
                    text_input("0.05", &state.turbulence_intensity)
                        .on_input(Message::TurbulenceIntensityChanged)
                        .width(Length::Fixed(80.0)),
                ]
                .spacing(8),
                row![
                    text("Visc. Ratio:").width(Length::Fixed(140.0)),
                    text_input("10.0", &state.viscosity_ratio)
                        .on_input(Message::ViscosityRatioChanged)
                        .width(Length::Fixed(80.0)),
                ]
                .spacing(8),
            ]
            .spacing(8),
        );
    }

    let mut boundary_section = column![
        text("Boundary Conditions").size(18),
        button("+ Add Boundary").on_press(Message::AddBoundary),
    ]
    .spacing(8);

    for (i, b) in state.boundaries.iter().enumerate() {
        let remove_btn: Element<'_, Message> = if state.boundaries.len() > 1 {
            button("Remove")
                .on_press(Message::RemoveBoundary(i))
                .into()
        } else {
            text("").into()
        };

        boundary_section = boundary_section.push(
            column![
                row![
                    text_input("patch name", &b.name)
                        .on_input(move |v| Message::BoundaryNameChanged(i, v))
                        .width(Length::Fixed(120.0)),
                    text_input(BC_TYPE_HINT, &b.bc_type)
                        .on_input(move |v| Message::BoundaryTypeChanged(i, v))
                        .width(Length::Fixed(100.0)),
                    remove_btn,
                ]
                .spacing(4),
                row![
                    text("Vx:").width(Length::Fixed(25.0)),
                    text_input("0.0", &b.vel_x)
                        .on_input(move |v| Message::BoundaryVelXChanged(i, v))
                        .width(Length::Fixed(60.0)),
                    text("Vy:").width(Length::Fixed(25.0)),
                    text_input("0.0", &b.vel_y)
                        .on_input(move |v| Message::BoundaryVelYChanged(i, v))
                        .width(Length::Fixed(60.0)),
                    text("Vz:").width(Length::Fixed(25.0)),
                    text_input("0.0", &b.vel_z)
                        .on_input(move |v| Message::BoundaryVelZChanged(i, v))
                        .width(Length::Fixed(60.0)),
                    text("P:").width(Length::Fixed(20.0)),
                    text_input("0.0", &b.pressure)
                        .on_input(move |v| Message::BoundaryPressureChanged(i, v))
                        .width(Length::Fixed(60.0)),
                ]
                .spacing(4),
            ]
            .spacing(4),
        );
    }

    let output_section = column![
        text("Output Settings").size(18),
        row![
            text("Format:").width(Length::Fixed(140.0)),
            text_input(OUTPUT_FORMAT_HINT, &state.output_format)
                .on_input(Message::OutputFormatChanged)
                .width(Length::Fixed(100.0)),
        ]
        .spacing(8),
        row![
            text("Interval:").width(Length::Fixed(140.0)),
            text_input("100", &state.output_interval)
                .on_input(Message::OutputIntervalChanged)
                .width(Length::Fixed(80.0)),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let action_row = row![
        button("Save TOML").on_press(Message::SaveConfig),
        button("Load TOML").on_press(Message::LoadConfig),
    ]
    .spacing(8);

    let status_text = if state.status_message.is_empty() {
        text("")
    } else {
        text(&state.status_message).size(12)
    };

    let content = column![
        case_section,
        Rule::horizontal(1),
        solver_section,
        Rule::horizontal(1),
        material_section,
        Rule::horizontal(1),
        turbulence_section,
        Rule::horizontal(1),
        boundary_section,
        Rule::horizontal(1),
        output_section,
        Rule::horizontal(1),
        action_row,
        status_text,
    ]
    .spacing(12);

    container(
        Column::new()
            .push(text("Configuration Editor").size(24))
            .push(content)
            .spacing(16),
    )
    .padding(20)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}
