//! Post-processing view submodule for the SyFluid GUI.
//!
//! Provides tools for inspecting simulation results including
//! field selection, probe point editing, and force coefficient display.
//!
//! Author: Shiyuan

use iced::widget::{button, column, container, pick_list, row, text, text_input, Column, Rule};
use iced::{Element, Length};

/// Available field types for post-processing visualization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    /// Pressure field.
    Pressure,
    /// Velocity magnitude field.
    Velocity,
    /// Velocity X component.
    VelocityX,
    /// Velocity Y component.
    VelocityY,
    /// Velocity Z component.
    VelocityZ,
    /// Temperature field.
    Temperature,
    /// Turbulent kinetic energy.
    TurbulentKE,
    /// Specific dissipation rate.
    Omega,
    /// Vorticity magnitude.
    Vorticity,
}

impl std::fmt::Display for FieldType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldType::Pressure => write!(f, "Pressure"),
            FieldType::Velocity => write!(f, "Velocity Magnitude"),
            FieldType::VelocityX => write!(f, "Velocity X"),
            FieldType::VelocityY => write!(f, "Velocity Y"),
            FieldType::VelocityZ => write!(f, "Velocity Z"),
            FieldType::Temperature => write!(f, "Temperature"),
            FieldType::TurbulentKE => write!(f, "Turbulent KE"),
            FieldType::Omega => write!(f, "Specific Dissipation"),
            FieldType::Vorticity => write!(f, "Vorticity"),
        }
    }
}

/// All selectable field types.
const FIELD_TYPES: [FieldType; 9] = [
    FieldType::Pressure,
    FieldType::Velocity,
    FieldType::VelocityX,
    FieldType::VelocityY,
    FieldType::VelocityZ,
    FieldType::Temperature,
    FieldType::TurbulentKE,
    FieldType::Omega,
    FieldType::Vorticity,
];

/// A probe point for extracting field values at specific locations.
#[derive(Debug, Clone)]
pub struct ProbePoint {
    /// X coordinate.
    pub x: String,
    /// Y coordinate.
    pub y: String,
    /// Z coordinate.
    pub z: String,
    /// Probed value (if available).
    pub value: Option<String>,
}

impl Default for ProbePoint {
    fn default() -> Self {
        Self {
            x: String::from("0.5"),
            y: String::from("0.5"),
            z: String::from("0.5"),
            value: None,
        }
    }
}

/// State for the post-processing view tab.
#[derive(Debug, Clone)]
pub struct PostprocessState {
    /// Whether VTK results have been loaded.
    pub results_loaded: bool,
    /// Currently selected field type.
    pub selected_field: FieldType,
    /// Probe points.
    pub probes: Vec<ProbePoint>,
    /// Drag coefficient.
    pub cd: f64,
    /// Lift coefficient.
    pub cl: f64,
    /// Moment coefficient.
    pub cm: f64,
    /// Status message.
    pub status_message: String,
}

impl Default for PostprocessState {
    fn default() -> Self {
        Self {
            results_loaded: false,
            selected_field: FieldType::Pressure,
            probes: vec![ProbePoint::default()],
            cd: 0.0,
            cl: 0.0,
            cm: 0.0,
            status_message: String::from("No results loaded."),
        }
    }
}

/// Messages produced by the post-processing view.
#[derive(Debug, Clone)]
pub enum Message {
    /// Load VTK results from file.
    LoadResults,
    /// Field type selection changed.
    FieldSelected(FieldType),
    /// Add a new probe point.
    AddProbe,
    /// Remove a probe point at the given index.
    RemoveProbe(usize),
    /// Probe X coordinate changed.
    ProbeXChanged(usize, String),
    /// Probe Y coordinate changed.
    ProbeYChanged(usize, String),
    /// Probe Z coordinate changed.
    ProbeZChanged(usize, String),
    /// Sample field values at all probe points.
    SampleProbes,
}

/// Update the post-processing state in response to a message.
pub fn update(state: &mut PostprocessState, message: Message) {
    match message {
        Message::LoadResults => {
            // In a real application this would open a file dialog.
            state.status_message = String::from(
                "Load results: specify the VTK file path via CLI or drag-and-drop.",
            );
        }
        Message::FieldSelected(field) => {
            state.selected_field = field;
        }
        Message::AddProbe => {
            state.probes.push(ProbePoint::default());
        }
        Message::RemoveProbe(idx) => {
            if state.probes.len() > 1 {
                state.probes.remove(idx);
            }
        }
        Message::ProbeXChanged(idx, v) => {
            if let Some(p) = state.probes.get_mut(idx) {
                p.x = v;
            }
        }
        Message::ProbeYChanged(idx, v) => {
            if let Some(p) = state.probes.get_mut(idx) {
                p.y = v;
            }
        }
        Message::ProbeZChanged(idx, v) => {
            if let Some(p) = state.probes.get_mut(idx) {
                p.z = v;
            }
        }
        Message::SampleProbes => {
            if !state.results_loaded {
                state.status_message = String::from("No results loaded. Load VTK data first.");
            } else {
                state.status_message = String::from("Sampling at probe points...");
            }
        }
    }
}

/// Produce the view for the post-processing tab.
pub fn view(state: &PostprocessState) -> Element<'_, Message> {
    let field_section = column![
        text("Field Selection").size(18),
        row![
            text("Field:").width(Length::Fixed(100.0)),
            pick_list(FIELD_TYPES, Some(state.selected_field), Message::FieldSelected),
        ]
        .spacing(8),
    ]
    .spacing(8);

    let mut probe_section = column![
        text("Probe Points").size(18),
        button("+ Add Probe").on_press(Message::AddProbe),
    ]
    .spacing(8);

    for (i, p) in state.probes.iter().enumerate() {
        let remove_btn: Element<'_, Message> = if state.probes.len() > 1 {
            button("Remove")
                .on_press(Message::RemoveProbe(i))
                .into()
        } else {
            text("").into()
        };

        let value_text = match &p.value {
            Some(v) => v.clone(),
            None => String::from("—"),
        };

        probe_section = probe_section.push(
            row![
                text(format!("Probe {}:", i + 1)).width(Length::Fixed(70.0)),
                text("X:").width(Length::Fixed(20.0)),
                text_input("0.0", &p.x)
                    .on_input(move |v| Message::ProbeXChanged(i, v))
                    .width(Length::Fixed(60.0)),
                text("Y:").width(Length::Fixed(20.0)),
                text_input("0.0", &p.y)
                    .on_input(move |v| Message::ProbeYChanged(i, v))
                    .width(Length::Fixed(60.0)),
                text("Z:").width(Length::Fixed(20.0)),
                text_input("0.0", &p.z)
                    .on_input(move |v| Message::ProbeZChanged(i, v))
                    .width(Length::Fixed(60.0)),
                text(format!("= {value_text}")).width(Length::Fixed(100.0)),
                remove_btn,
            ]
            .spacing(4),
        );
    }

    let force_section = column![
        text("Force Coefficients").size(18),
        row![
            text("Cd:").width(Length::Fixed(100.0)),
            text(format!("{:.6}", state.cd)),
        ],
        row![
            text("Cl:").width(Length::Fixed(100.0)),
            text(format!("{:.6}", state.cl)),
        ],
        row![
            text("Cm:").width(Length::Fixed(100.0)),
            text(format!("{:.6}", state.cm)),
        ],
    ]
    .spacing(8);

    let actions = row![
        button("Load VTK Results").on_press(Message::LoadResults),
        button("Sample Probes").on_press(Message::SampleProbes),
    ]
    .spacing(8);

    let status_text = if state.status_message.is_empty() {
        text("")
    } else {
        text(&state.status_message).size(12)
    };

    let content = column![
        field_section,
        Rule::horizontal(1),
        probe_section,
        Rule::horizontal(1),
        force_section,
        Rule::horizontal(1),
        actions,
        status_text,
    ]
    .spacing(12);

    container(
        Column::new()
            .push(text("Post-Processing").size(24))
            .push(content)
            .spacing(16),
    )
    .padding(20)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}
