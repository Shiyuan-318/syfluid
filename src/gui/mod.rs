//! GUI module for SyFluid CFD software using Iced.
//!
//! Provides a graphical interface for:
//! - Creating and editing case configurations
//! - Visualizing mesh and results
//! - Monitoring solver progress
//! - Post-processing
//!
//! # Launching the GUI
//!
//! Run the SyFluid binary with the `--gui` flag:
//!
//! ```text
//! syfluid --gui
//! ```
//!
//! # Architecture
//!
//! The GUI follows the Elm architecture pattern used by Iced:
//! - **State** — [`SyFluidApp`] holds all sub-module states
//! - **Messages** — [`Message`] enumerates all user interactions
//! - **View** — The [`view`] function renders the current state
//! - **Update** — The [`update`] function processes messages
//!
//! Author: Shiyuan

pub mod config_editor;
pub mod mesh_viewer;
pub mod postprocess_view;
pub mod solver_monitor;

use iced::widget::{button, column, container, row, text, Rule};
use iced::{Element, Length, Theme, application};

use config_editor::ConfigEditorState;
use mesh_viewer::MeshViewerState;
use solver_monitor::SolverMonitorState;
use postprocess_view::PostprocessState;

/// Main SyFluid GUI application state.
///
/// Contains the state for each tab and tracks which tab is currently
/// displayed.
#[derive(Debug)]
pub struct SyFluidApp {
    /// Currently active tab.
    current_tab: AppTab,
    /// Configuration editor state.
    config_state: ConfigEditorState,
    /// Mesh viewer state.
    mesh_state: MeshViewerState,
    /// Solver monitor state.
    solver_state: SolverMonitorState,
    /// Post-processing view state.
    postprocess_state: PostprocessState,
}

impl Default for SyFluidApp {
    fn default() -> Self {
        Self {
            current_tab: AppTab::Config,
            config_state: ConfigEditorState::default(),
            mesh_state: MeshViewerState::default(),
            solver_state: SolverMonitorState::default(),
            postprocess_state: PostprocessState::default(),
        }
    }
}

/// Available application tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppTab {
    /// Configuration editor tab.
    Config,
    /// Mesh viewer tab.
    Mesh,
    /// Solver monitor tab.
    Solver,
    /// Post-processing tab.
    PostProcess,
}

impl std::fmt::Display for AppTab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AppTab::Config => write!(f, "Configuration"),
            AppTab::Mesh => write!(f, "Mesh Viewer"),
            AppTab::Solver => write!(f, "Solver Monitor"),
            AppTab::PostProcess => write!(f, "Post-Processing"),
        }
    }
}

/// Top-level messages for the SyFluid GUI.
///
/// Each variant either switches tabs or delegates to a sub-module's
/// message handler.
#[derive(Debug, Clone)]
pub enum Message {
    /// Switch to a different tab.
    TabSelected(AppTab),
    /// Message from the configuration editor.
    ConfigMessage(config_editor::Message),
    /// Message from the mesh viewer.
    MeshMessage(mesh_viewer::Message),
    /// Message from the solver monitor.
    SolverMessage(solver_monitor::Message),
    /// Message from the post-processing view.
    PostProcessMessage(postprocess_view::Message),
}

/// Handle a message by updating the application state.
///
/// Delegates to the appropriate sub-module update function based on
/// the message variant.
pub fn update(state: &mut SyFluidApp, message: Message) {
    match message {
        Message::TabSelected(tab) => {
            state.current_tab = tab;
        }
        Message::ConfigMessage(msg) => {
            config_editor::update(&mut state.config_state, msg);
        }
        Message::MeshMessage(msg) => {
            mesh_viewer::update(&mut state.mesh_state, msg);
        }
        Message::SolverMessage(msg) => {
            solver_monitor::update(&mut state.solver_state, msg);
        }
        Message::PostProcessMessage(msg) => {
            postprocess_view::update(&mut state.postprocess_state, msg);
        }
    }
}

/// Render the current application state as an Iced element.
///
/// Displays a tab bar at the top and the content of the currently
/// selected tab below it.
pub fn view(state: &SyFluidApp) -> Element<'_, Message> {
    let tab_bar = row![
        make_tab_button(AppTab::Config, state.current_tab),
        make_tab_button(AppTab::Mesh, state.current_tab),
        make_tab_button(AppTab::Solver, state.current_tab),
        make_tab_button(AppTab::PostProcess, state.current_tab),
    ]
    .spacing(4);

    let tab_content: Element<'_, Message> = match state.current_tab {
        AppTab::Config => config_editor::view(&state.config_state)
            .map(Message::ConfigMessage),
        AppTab::Mesh => mesh_viewer::view(&state.mesh_state)
            .map(Message::MeshMessage),
        AppTab::Solver => solver_monitor::view(&state.solver_state)
            .map(Message::SolverMessage),
        AppTab::PostProcess => postprocess_view::view(&state.postprocess_state)
            .map(Message::PostProcessMessage),
    };

    let header = row![
        text("SyFluid CFD").size(24),
        text(format!("v{}", crate::VERSION)).size(14),
    ]
    .spacing(8)
    .align_y(iced::Alignment::Center);

    let content = column![header, tab_bar, Rule::horizontal(2), tab_content,].spacing(8);

    container(content)
        .padding(10)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

/// Create a tab button element that highlights when it is the active tab.
fn make_tab_button(tab: AppTab, current: AppTab) -> Element<'static, Message> {
    let label = tab.to_string();
    if tab == current {
        text(label).size(14).into()
    } else {
        button(text(label))
            .on_press(Message::TabSelected(tab))
            .into()
    }
}

/// Launch the SyFluid GUI application.
///
/// This function starts the Iced event loop with a dark theme and
/// a centered window. It returns an error if the GUI runtime fails.
///
/// # Errors
///
/// Returns an [`iced::Error`] if the application fails to start or
/// encounters a fatal runtime error.
pub fn run_gui() -> iced::Result {
    application("SyFluid CFD", update, view)
        .theme(|_| Theme::Dark)
        .centered()
        .run()
}
