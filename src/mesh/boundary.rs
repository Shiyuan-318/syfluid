//! Boundary condition types and boundary patch representation.
//!
//! A [`BoundaryPatch`] groups a set of boundary faces that share the
//! same boundary condition type. The [`BoundaryType`] enum enumerates
//! the supported boundary condition categories.

/// Supported boundary condition types.
///
/// Each variant corresponds to a physical boundary condition that can
/// be applied to a [`BoundaryPatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryType {
    /// Fixed velocity inlet.
    VelocityInlet,
    /// Fixed pressure outlet.
    PressureOutlet,
    /// No-slip or slip wall.
    Wall,
    /// Symmetry plane (zero normal gradient).
    Symmetry,
    /// Periodic boundary (paired with another periodic patch).
    Periodic,
    /// Zero-gradient outflow (convective outlet).
    Outflow,
    /// Far-field / free-stream boundary.
    FarField,
    /// Empty boundary for 2D axis-parallel faces in 2D simulations.
    Empty,
}

impl BoundaryType {
    /// Returns a string label for this boundary type.
    pub fn label(&self) -> &'static str {
        match self {
            BoundaryType::VelocityInlet => "velocityInlet",
            BoundaryType::PressureOutlet => "pressureOutlet",
            BoundaryType::Wall => "wall",
            BoundaryType::Symmetry => "symmetry",
            BoundaryType::Periodic => "periodic",
            BoundaryType::Outflow => "outflow",
            BoundaryType::FarField => "farField",
            BoundaryType::Empty => "empty",
        }
    }

    /// Attempts to parse a boundary type from a string label.
    ///
    /// Returns `None` if the label does not match any known type.
    pub fn from_label(label: &str) -> Option<Self> {
        match label.to_lowercase().as_str() {
            "velocityinlet" | "velocity_inlet" | "velocity-inlet" => Some(BoundaryType::VelocityInlet),
            "pressureoutlet" | "pressure_outlet" | "pressure-outlet" => Some(BoundaryType::PressureOutlet),
            "wall" => Some(BoundaryType::Wall),
            "symmetry" => Some(BoundaryType::Symmetry),
            "periodic" => Some(BoundaryType::Periodic),
            "outflow" => Some(BoundaryType::Outflow),
            "farfield" | "far_field" | "far-field" => Some(BoundaryType::FarField),
            "empty" => Some(BoundaryType::Empty),
            _ => None,
        }
    }
}

impl std::fmt::Display for BoundaryType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label())
    }
}

/// A named group of boundary faces sharing a common boundary condition.
///
/// Boundary patches are used to assign physical boundary conditions to
/// sets of faces on the domain boundary. Each patch has a name, a list
/// of face indices, and a boundary condition type.
///
/// # Examples
///
/// ```
/// use syfluid::mesh::{BoundaryPatch, BoundaryType};
///
/// let patch = BoundaryPatch {
///     name: "inlet".to_string(),
///     face_indices: vec![0, 1, 2],
///     bc_type: BoundaryType::VelocityInlet,
/// };
/// assert_eq!(patch.name, "inlet");
/// assert_eq!(patch.num_faces(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct BoundaryPatch {
    /// Name of the boundary patch (e.g. "inlet", "outlet", "walls").
    pub name: String,
    /// Indices of the faces belonging to this patch.
    pub face_indices: Vec<usize>,
    /// Boundary condition type applied to this patch.
    pub bc_type: BoundaryType,
}

impl BoundaryPatch {
    /// Constructs a new boundary patch.
    ///
    /// # Arguments
    ///
    /// * `name` - Patch name.
    /// * `face_indices` - Face indices in this patch.
    /// * `bc_type` - Boundary condition type.
    pub fn new(name: String, face_indices: Vec<usize>, bc_type: BoundaryType) -> Self {
        Self {
            name,
            face_indices,
            bc_type,
        }
    }

    /// Returns the number of faces in this patch.
    pub fn num_faces(&self) -> usize {
        self.face_indices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boundary_type_label() {
        assert_eq!(BoundaryType::VelocityInlet.label(), "velocityInlet");
        assert_eq!(BoundaryType::Wall.label(), "wall");
        assert_eq!(BoundaryType::Empty.label(), "empty");
    }

    #[test]
    fn test_boundary_type_from_label() {
        assert_eq!(BoundaryType::from_label("wall"), Some(BoundaryType::Wall));
        assert_eq!(BoundaryType::from_label("WALL"), Some(BoundaryType::Wall));
        assert_eq!(
            BoundaryType::from_label("velocity_inlet"),
            Some(BoundaryType::VelocityInlet)
        );
        assert_eq!(BoundaryType::from_label("unknown"), None);
    }

    #[test]
    fn test_boundary_type_display() {
        assert_eq!(format!("{}", BoundaryType::PressureOutlet), "pressureOutlet");
    }

    #[test]
    fn test_boundary_patch_new() {
        let patch = BoundaryPatch::new(
            "outlet".to_string(),
            vec![5, 6, 7],
            BoundaryType::PressureOutlet,
        );
        assert_eq!(patch.name, "outlet");
        assert_eq!(patch.num_faces(), 3);
        assert_eq!(patch.bc_type, BoundaryType::PressureOutlet);
    }
}
