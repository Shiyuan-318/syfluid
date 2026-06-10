//! Solver monitor submodule for the SyFluid GUI.
//!
//! Provides controls and displays for monitoring the CFD solver
//! progress, including start/pause/stop buttons, iteration counters,
//! residual plots, and convergence status.
//!
//! Author: Shiyuan

use iced::widget::{button, column, container, progress_bar, row, text, Column, Rule};
use iced::{Element, Length};

/// State for the solver monitor tab.
#[derive(Debug, Clone)]
pub struct SolverMonitorState {
    /// Whether the solver is currently running.
    pub running: bool,
    /// Whether the solver has been paused.
    pub paused: bool,
    /// Current iteration number.
    pub iteration: usize,
    /// Maximum iterations configured.
    pub max_iterations: usize,
    /// Continuity residual.
    pub continuity_residual: f64,
    /// X-momentum residual.
    pub momentum_x_residual: f64,
    /// Y-momentum residual.
    pub momentum_y_residual: f64,
    /// Z-momentum residual.
    pub momentum_z_residual: f64,
    /// Whether the solver has converged.
    pub converged: bool,
    /// Convergence threshold.
    pub convergence_criteria: f64,
    /// Residual history for plotting (iteration, continuity, mx, my, mz).
    pub residual_history: Vec<(usize, f64, f64, f64, f64)>,
}

impl Default for SolverMonitorState {
    fn default() -> Self {
        Self {
            running: false,
            paused: false,
            iteration: 0,
            max_iterations: 1000,
            continuity_residual: 1.0,
            momentum_x_residual: 1.0,
            momentum_y_residual: 1.0,
            momentum_z_residual: 1.0,
            converged: false,
            convergence_criteria: 1e-6,
            residual_history: Vec::new(),
        }
    }
}

/// Messages produced by the solver monitor.
#[derive(Debug, Clone)]
pub enum Message {
    /// Start the solver.
    Start,
    /// Pause the running solver.
    Pause,
    /// Stop the solver.
    Stop,
    /// Solver has completed one iteration with updated residuals.
    IterationCompleted {
        /// Iteration number.
        iteration: usize,
        /// Continuity residual.
        continuity: f64,
        /// X-momentum residual.
        momentum_x: f64,
        /// Y-momentum residual.
        momentum_y: f64,
        /// Z-momentum residual.
        momentum_z: f64,
    },
    /// Solver has converged.
    Converged,
    /// Reset the solver state.
    Reset,
}

/// Update the solver monitor state in response to a message.
pub fn update(state: &mut SolverMonitorState, message: Message) {
    match message {
        Message::Start => {
            state.running = true;
            state.paused = false;
        }
        Message::Pause => {
            state.paused = !state.paused;
        }
        Message::Stop => {
            state.running = false;
            state.paused = false;
        }
        Message::IterationCompleted {
            iteration,
            continuity,
            momentum_x,
            momentum_y,
            momentum_z,
        } => {
            state.iteration = iteration;
            state.continuity_residual = continuity;
            state.momentum_x_residual = momentum_x;
            state.momentum_y_residual = momentum_y;
            state.momentum_z_residual = momentum_z;
            state.residual_history.push((iteration, continuity, momentum_x, momentum_y, momentum_z));

            if continuity < state.convergence_criteria
                && momentum_x < state.convergence_criteria
                && momentum_y < state.convergence_criteria
            {
                state.converged = true;
                state.running = false;
            }
        }
        Message::Converged => {
            state.converged = true;
            state.running = false;
        }
        Message::Reset => {
            state.running = false;
            state.paused = false;
            state.iteration = 0;
            state.continuity_residual = 1.0;
            state.momentum_x_residual = 1.0;
            state.momentum_y_residual = 1.0;
            state.momentum_z_residual = 1.0;
            state.converged = false;
            state.residual_history.clear();
        }
    }
}

/// Produce the view for the solver monitor tab.
pub fn view(state: &SolverMonitorState) -> Element<'_, Message> {
    // Control buttons
    let start_btn = if state.running && !state.paused {
        button("Start")
    } else {
        button("Start").on_press(Message::Start)
    };

    let pause_label = if state.paused { "Resume" } else { "Pause" };
    let pause_btn = if state.running {
        button(pause_label).on_press(Message::Pause)
    } else {
        button(pause_label)
    };

    let stop_btn = if state.running {
        button("Stop").on_press(Message::Stop)
    } else {
        button("Stop")
    };

    let reset_btn = button("Reset").on_press(Message::Reset);

    let controls = row![start_btn, pause_btn, stop_btn, reset_btn].spacing(8);

    // Progress
    let progress_ratio = if state.max_iterations > 0 {
        state.iteration as f32 / state.max_iterations as f32
    } else {
        0.0
    };

    let convergence_status = if state.converged {
        "CONVERGED"
    } else if state.running {
        if state.paused {
            "PAUSED"
        } else {
            "RUNNING"
        }
    } else if state.iteration > 0 {
        "STOPPED"
    } else {
        "IDLE"
    };

    let iteration_section = column![
        text("Solver Progress").size(18),
        row![
            text("Status:").width(Length::Fixed(120.0)),
            text(convergence_status),
        ],
        row![
            text("Iteration:").width(Length::Fixed(120.0)),
            text(format!("{} / {}", state.iteration, state.max_iterations)),
        ],
        progress_bar(0.0..=1.0, progress_ratio),
    ]
    .spacing(8);

    // Residuals display
    let residual_section = column![
        text("Current Residuals").size(18),
        row![
            text("Continuity:").width(Length::Fixed(120.0)),
            text(format!("{:.6e}", state.continuity_residual)),
        ],
        row![
            text("Momentum X:").width(Length::Fixed(120.0)),
            text(format!("{:.6e}", state.momentum_x_residual)),
        ],
        row![
            text("Momentum Y:").width(Length::Fixed(120.0)),
            text(format!("{:.6e}", state.momentum_y_residual)),
        ],
        row![
            text("Momentum Z:").width(Length::Fixed(120.0)),
            text(format!("{:.6e}", state.momentum_z_residual)),
        ],
        row![
            text("Convergence:").width(Length::Fixed(120.0)),
            text(format!("{:.1e}", state.convergence_criteria)),
        ],
    ]
    .spacing(8);

    // Residual history table (last 10 entries)
    let mut history_section = column![text("Residual History (last 10)").size(18)];
    let start_idx = if state.residual_history.len() > 10 {
        state.residual_history.len() - 10
    } else {
        0
    };
    for (iter, cont, mx, my, mz) in state.residual_history.iter().skip(start_idx) {
        history_section = history_section.push(row![
            text(format!("Iter {iter}:")).width(Length::Fixed(70.0)),
            text(format!("cont={cont:.3e}")).width(Length::Fixed(130.0)),
            text(format!("mx={mx:.3e}")).width(Length::Fixed(130.0)),
            text(format!("my={my:.3e}")).width(Length::Fixed(130.0)),
            text(format!("mz={mz:.3e}")),
        ]);
    }

    let content = column![
        controls,
        Rule::horizontal(1),
        iteration_section,
        Rule::horizontal(1),
        residual_section,
        Rule::horizontal(1),
        history_section,
    ]
    .spacing(12);

    container(
        Column::new()
            .push(text("Solver Monitor").size(24))
            .push(content)
            .spacing(16),
    )
    .padding(20)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}
