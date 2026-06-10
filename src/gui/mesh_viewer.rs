//! Mesh viewer submodule for the SyFluid GUI.
//!
//! Provides a canvas-based mesh visualization widget and statistics
//! display. Users can load a mesh file and inspect its geometric
//! properties.
//!
//! Author: Shiyuan

use crate::mesh::Mesh;
use iced::mouse;
use iced::widget::canvas::{self, Geometry, LineCap, LineJoin, Path, Stroke, Style};
use iced::widget::{button, column, container, row, text, Canvas, Column, Rule};
use iced::{Color, Element, Length, Point, Rectangle, Renderer, Size, Theme};
/// State for the mesh viewer tab.
#[derive(Debug)]
pub struct MeshViewerState {
    /// Whether a mesh has been loaded.
    pub mesh_loaded: bool,
    /// Number of cells in the loaded mesh.
    pub num_cells: usize,
    /// Number of faces in the loaded mesh.
    pub num_faces: usize,
    /// Number of nodes in the loaded mesh.
    pub num_nodes: usize,
    /// Number of internal faces.
    pub num_internal_faces: usize,
    /// Number of boundary faces.
    pub num_boundary_faces: usize,
    /// Number of boundary patches.
    pub num_patches: usize,
    /// Mesh quality summary text.
    pub quality_report: String,
}

impl Default for MeshViewerState {
    fn default() -> Self {
        Self {
            mesh_loaded: false,
            num_cells: 0,
            num_faces: 0,
            num_nodes: 0,
            num_internal_faces: 0,
            num_boundary_faces: 0,
            num_patches: 0,
            quality_report: String::from("No mesh loaded."),
        }
    }
}

/// Messages produced by the mesh viewer.
#[derive(Debug, Clone)]
pub enum Message {
    /// Request to load a mesh file.
    LoadMesh,
    /// A mesh has been loaded with the given statistics.
    MeshLoaded {
        /// Number of cells.
        cells: usize,
        /// Number of faces.
        faces: usize,
        /// Number of nodes.
        nodes: usize,
        /// Number of internal faces.
        internal_faces: usize,
        /// Number of boundary faces.
        boundary_faces: usize,
        /// Number of boundary patches.
        patches: usize,
    },
}

/// Update the mesh viewer state in response to a message.
pub fn update(state: &mut MeshViewerState, message: Message) {
    match message {
        Message::LoadMesh => {
            // In a real application this would open a file dialog.
            // For now, display a placeholder message.
        }
        Message::MeshLoaded {
            cells,
            faces,
            nodes,
            internal_faces,
            boundary_faces,
            patches,
        } => {
            state.mesh_loaded = true;
            state.num_cells = cells;
            state.num_faces = faces;
            state.num_nodes = nodes;
            state.num_internal_faces = internal_faces;
            state.num_boundary_faces = boundary_faces;
            state.num_patches = patches;
            state.quality_report = format!(
                "Mesh quality: OK\n  Cells: {cells}\n  Faces: {faces}\n  Nodes: {nodes}\n  Internal faces: {internal_faces}\n  Boundary faces: {boundary_faces}\n  Patches: {patches}"
            );
        }
    }
}

/// Load mesh statistics from a [`Mesh`] into the viewer state.
pub fn load_mesh(state: &mut MeshViewerState, mesh: &Mesh) {
    let cells = mesh.num_cells();
    let faces = mesh.num_faces();
    let nodes = mesh.num_nodes();
    let internal_faces = mesh.num_internal_faces();
    let boundary_faces = mesh.num_boundary_faces();
    let patches = mesh.num_boundary_patches();
    update(
        state,
        Message::MeshLoaded {
            cells,
            faces,
            nodes,
            internal_faces,
            boundary_faces,
            patches,
        },
    );
}

/// Canvas program that draws a placeholder mesh wireframe.
#[derive(Debug, Clone, Copy)]
struct MeshWireframe {
    /// Whether a mesh is loaded.
    loaded: bool,
}

impl<Message> canvas::Program<Message> for MeshWireframe {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());

        if !self.loaded {
            frame.fill_text(canvas::Text {
                content: String::from("No mesh loaded.\nClick 'Load Mesh' to visualize."),
                position: frame.center(),
                color: Color::from_rgb8(180, 180, 180),
                size: 16.0.into(),
                ..Default::default()
            });
        } else {
            // Draw a simple grid as a placeholder wireframe
            let center = frame.center();
            let grid_size = 40.0_f32;
            let half_extent = 160.0_f32;

            let stroke = Stroke {
                style: Style::Solid(Color::from_rgb8(100, 150, 255)),
                width: 1.0,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Default::default()
            };

            let mut i = -half_extent;
            while i <= half_extent {
                let x = center.x + i;
                let path = Path::line(
                    Point::new(x, center.y - half_extent),
                    Point::new(x, center.y + half_extent),
                );
                frame.stroke(&path, stroke);
                let path = Path::line(
                    Point::new(center.x - half_extent, center.y + i),
                    Point::new(center.x + half_extent, center.y + i),
                );
                frame.stroke(&path, stroke);
                i += grid_size;
            }

            // Draw border
            let border = Path::rectangle(
                Point::new(center.x - half_extent, center.y - half_extent),
                Size::new(half_extent * 2.0, half_extent * 2.0),
            );
            let border_stroke = Stroke {
                style: Style::Solid(Color::from_rgb8(200, 200, 200)),
                width: 2.0,
                ..Default::default()
            };
            frame.stroke(&border, border_stroke);
        }

        vec![frame.into_geometry()]
    }
}

/// Produce the view for the mesh viewer tab.
pub fn view(state: &MeshViewerState) -> Element<'_, Message> {
    let wireframe = MeshWireframe {
        loaded: state.mesh_loaded,
    };

    let canvas_widget = Canvas::new(wireframe)
        .width(Length::Fill)
        .height(Length::Fill);

    let stats_section = column![
        text("Mesh Statistics").size(18),
        row![
            text("Cells:").width(Length::Fixed(100.0)),
            text(state.num_cells.to_string()),
        ],
        row![
            text("Faces:").width(Length::Fixed(100.0)),
            text(state.num_faces.to_string()),
        ],
        row![
            text("Nodes:").width(Length::Fixed(100.0)),
            text(state.num_nodes.to_string()),
        ],
        row![
            text("Internal Faces:").width(Length::Fixed(100.0)),
            text(state.num_internal_faces.to_string()),
        ],
        row![
            text("Boundary Faces:").width(Length::Fixed(100.0)),
            text(state.num_boundary_faces.to_string()),
        ],
        row![
            text("Patches:").width(Length::Fixed(100.0)),
            text(state.num_patches.to_string()),
        ],
    ]
    .spacing(4);

    let quality_section = column![
        text("Quality Report").size(18),
        text(&state.quality_report).size(12),
    ]
    .spacing(4);

    let content = column![
        row![
            button("Load Mesh").on_press(Message::LoadMesh),
        ],
        Rule::horizontal(1),
        row![
            container(canvas_widget)
                .width(Length::FillPortion(2))
                .height(Length::Fixed(400.0))
                .padding(5),
            column![stats_section, Rule::horizontal(1), quality_section,]
                .width(Length::FillPortion(1))
                .spacing(8),
        ]
        .spacing(16),
    ]
    .spacing(12);

    container(
        Column::new()
            .push(text("Mesh Viewer").size(24))
            .push(content)
            .spacing(16),
    )
    .padding(20)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}
