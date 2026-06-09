//! Mesh quality assessment.
//!
//! This module provides functions to evaluate the geometric quality of a
//! mesh. The checks include non-orthogonality, skewness, aspect ratio,
//! and volume positivity. Results are collected into a
//! [`MeshQualityReport`] that can be inspected or logged.

use crate::mesh::{Cell, Face, Mesh};

/// Report summarizing mesh quality metrics.
///
/// Each field contains aggregate statistics across all cells or faces
/// in the mesh.
#[derive(Debug, Clone)]
pub struct MeshQualityReport {
    /// Maximum non-orthogonality angle (degrees) across all internal faces.
    pub max_non_orthogonality: f64,
    /// Average non-orthogonality angle (degrees) across all internal faces.
    pub avg_non_orthogonality: f64,
    /// Maximum skewness (0 = ideal, 1 = degenerate) across all internal faces.
    pub max_skewness: f64,
    /// Average skewness across all internal faces.
    pub avg_skewness: f64,
    /// Maximum aspect ratio across all cells.
    pub max_aspect_ratio: f64,
    /// Average aspect ratio across all cells.
    pub avg_aspect_ratio: f64,
    /// Number of cells with non-positive (zero or negative) volume.
    pub negative_volume_count: usize,
    /// Total number of internal faces checked.
    pub internal_face_count: usize,
    /// Total number of cells checked.
    pub cell_count: usize,
}

impl MeshQualityReport {
    /// Returns `true` if any quality metric exceeds commonly accepted
    /// thresholds.
    ///
    /// Thresholds used:
    /// - Non-orthogonality > 75°
    /// - Skewness > 0.95
    /// - Aspect ratio > 1000.0
    /// - Any negative-volume cells
    pub fn has_warnings(&self) -> bool {
        self.max_non_orthogonality > 75.0
            || self.max_skewness > 0.95
            || self.max_aspect_ratio > 1000.0
            || self.negative_volume_count > 0
    }
}

impl std::fmt::Display for MeshQualityReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== Mesh Quality Report ===")?;
        writeln!(f, "Cells: {}", self.cell_count)?;
        writeln!(f, "Internal faces: {}", self.internal_face_count)?;
        writeln!(f, "Non-orthogonality:  max = {:.2}°, avg = {:.2}°",
            self.max_non_orthogonality, self.avg_non_orthogonality)?;
        writeln!(f, "Skewness:           max = {:.4}, avg = {:.4}",
            self.max_skewness, self.avg_skewness)?;
        writeln!(f, "Aspect ratio:       max = {:.2}, avg = {:.2}",
            self.max_aspect_ratio, self.avg_aspect_ratio)?;
        writeln!(f, "Negative volumes:   {}", self.negative_volume_count)?;
        if self.has_warnings() {
            writeln!(f, "*** WARNING: mesh quality issues detected ***")?;
        } else {
            writeln!(f, "Mesh quality: OK")?;
        }
        Ok(())
    }
}

/// Computes the non-orthogonality angle (in degrees) for an internal face.
///
/// The non-orthogonality is the angle between the face area vector and
/// the vector connecting the owner cell center to the neighbor cell
/// center. A value of 0° means the face is perfectly orthogonal.
fn face_non_orthogonality(face: &Face, owner: &Cell, neighbor: &Cell) -> f64 {
    let d = [
        neighbor.center[0] - owner.center[0],
        neighbor.center[1] - owner.center[1],
        neighbor.center[2] - owner.center[2],
    ];
    let d_mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if d_mag < f64::EPSILON {
        return 90.0;
    }

    let s = face.area_vector;
    let s_mag = face.area();
    if s_mag < f64::EPSILON {
        return 90.0;
    }

    let cos_angle = (s[0] * d[0] + s[1] * d[1] + s[2] * d[2]) / (s_mag * d_mag);
    // Clamp to [-1, 1] to avoid NaN from floating-point rounding
    let cos_clamped = cos_angle.clamp(-1.0, 1.0);
    let angle_rad = cos_clamped.acos();
    // Non-orthogonality is the deviation from 0°
    angle_rad.to_degrees()
}

/// Computes the skewness for an internal face.
///
/// Skewness measures how far the intersection of the owner-to-neighbor
/// line with the face plane deviates from the face center. A value of 0
/// means the line passes through the face center; a value approaching 1
/// means the intersection is near the face boundary.
fn face_skewness(face: &Face, owner: &Cell, neighbor: &Cell) -> f64 {
    let d = [
        neighbor.center[0] - owner.center[0],
        neighbor.center[1] - owner.center[1],
        neighbor.center[2] - owner.center[2],
    ];
    let d_mag_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if d_mag_sq < f64::EPSILON {
        return 1.0;
    }

    // Parameter t where the line owner + t*d intersects the face plane
    let s = face.area_vector;
    let denom = s[0] * d[0] + s[1] * d[1] + s[2] * d[2];
    if denom.abs() < f64::EPSILON {
        return 1.0;
    }

    let fc = face.center;
    let oc = owner.center;
    let numer = s[0] * (fc[0] - oc[0]) + s[1] * (fc[1] - oc[1]) + s[2] * (fc[2] - oc[2]);
    let t = numer / denom;

    // Intersection point
    let intersection = [
        oc[0] + t * d[0],
        oc[1] + t * d[1],
        oc[2] + t * d[2],
    ];

    // Distance from intersection to face center, normalized by the
    // owner-to-neighbor distance
    let dx = intersection[0] - fc[0];
    let dy = intersection[1] - fc[1];
    let dz = intersection[2] - fc[2];
    let offset = (dx * dx + dy * dy + dz * dz).sqrt();
    let d_mag = d_mag_sq.sqrt();

    // Normalized skewness: offset / half-distance
    let skew = if d_mag > f64::EPSILON {
        offset / (0.5 * d_mag)
    } else {
        1.0
    };

    skew.min(1.0)
}

/// Estimates the aspect ratio of a cell.
///
/// The aspect ratio is defined as the ratio of the longest face-area
/// magnitude to the shortest face-area magnitude. For a perfect cube
/// this is 1.0; larger values indicate elongated cells.
fn cell_aspect_ratio(cell: &Cell, faces: &[Face]) -> f64 {
    if cell.face_indices.is_empty() {
        return 1.0;
    }

    let mut max_area: f64 = 0.0;
    let mut min_area: f64 = f64::MAX;

    for &fi in &cell.face_indices {
        if fi < faces.len() {
            let a = faces[fi].area();
            if a > max_area {
                max_area = a;
            }
            if a < min_area {
                min_area = a;
            }
        }
    }

    if min_area < f64::EPSILON {
        return f64::MAX;
    }

    max_area / min_area
}

/// Runs all mesh quality checks and returns a [`MeshQualityReport`].
///
/// # Arguments
///
/// * `mesh` - The mesh to evaluate.
///
/// # Examples
///
/// ```ignore
/// use syfluid::mesh::quality::check_mesh_quality;
/// let report = check_mesh_quality(&mesh);
/// println!("{}", report);
/// ```
pub fn check_mesh_quality(mesh: &Mesh) -> MeshQualityReport {
    let mut max_non_ortho = 0.0_f64;
    let mut sum_non_ortho = 0.0_f64;
    let mut max_skew = 0.0_f64;
    let mut sum_skew = 0.0_f64;
    let mut internal_count = 0usize;

    for face in &mesh.faces {
        if let Some(ni) = face.neighbor {
            if face.owner < mesh.cells.len() && ni < mesh.cells.len() {
                let owner = &mesh.cells[face.owner];
                let neighbor = &mesh.cells[ni];

                let non_ortho = face_non_orthogonality(face, owner, neighbor);
                if non_ortho > max_non_ortho {
                    max_non_ortho = non_ortho;
                }
                sum_non_ortho += non_ortho;

                let skew = face_skewness(face, owner, neighbor);
                if skew > max_skew {
                    max_skew = skew;
                }
                sum_skew += skew;

                internal_count += 1;
            }
        }
    }

    let avg_non_ortho = if internal_count > 0 {
        sum_non_ortho / internal_count as f64
    } else {
        0.0
    };

    let avg_skew = if internal_count > 0 {
        sum_skew / internal_count as f64
    } else {
        0.0
    };

    let mut max_ar = 0.0_f64;
    let mut sum_ar = 0.0_f64;
    let mut neg_vol_count = 0usize;

    for cell in &mesh.cells {
        let ar = cell_aspect_ratio(cell, &mesh.faces);
        if ar > max_ar {
            max_ar = ar;
        }
        sum_ar += ar;

        if cell.volume <= 0.0 {
            neg_vol_count += 1;
        }
    }

    let avg_ar = if !mesh.cells.is_empty() {
        sum_ar / mesh.cells.len() as f64
    } else {
        0.0
    };

    MeshQualityReport {
        max_non_orthogonality: max_non_ortho,
        avg_non_orthogonality: avg_non_ortho,
        max_skewness: max_skew,
        avg_skewness: avg_skew,
        max_aspect_ratio: max_ar,
        avg_aspect_ratio: avg_ar,
        negative_volume_count: neg_vol_count,
        internal_face_count: internal_count,
        cell_count: mesh.cells.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, Node};

    /// Builds a simple 2×1×1 hex mesh (2 cells, 7 faces, 8 nodes).
    fn build_two_cell_mesh() -> Mesh {
        // 8 nodes forming two unit cubes side by side
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0, 0.0, 0.0]),
            Node::new(2, [1.0, 1.0, 0.0]),
            Node::new(3, [0.0, 1.0, 0.0]),
            Node::new(4, [0.0, 0.0, 1.0]),
            Node::new(5, [1.0, 0.0, 1.0]),
            Node::new(6, [1.0, 1.0, 1.0]),
            Node::new(7, [0.0, 1.0, 1.0]),
            Node::new(8, [2.0, 0.0, 0.0]),
            Node::new(9, [2.0, 1.0, 0.0]),
            Node::new(10, [2.0, 0.0, 1.0]),
            Node::new(11, [2.0, 1.0, 1.0]),
        ];

        // Faces: 6 boundary + 1 internal = 7
        let faces = vec![
            // Face 0: left boundary (x=0), owner=cell0
            Face::new(0, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.5], vec![0, 3, 7, 4]),
            // Face 1: bottom boundary (y=0), owner=cell0
            Face::new(1, 0, None, [0.0, -1.0, 0.0], [0.5, 0.0, 0.5], vec![0, 1, 5, 4]),
            // Face 2: back boundary (z=0), owner=cell0
            Face::new(2, 0, None, [0.0, 0.0, -1.0], [0.5, 0.5, 0.0], vec![0, 1, 2, 3]),
            // Face 3: top boundary (y=1), owner=cell0
            Face::new(3, 0, None, [0.0, 1.0, 0.0], [0.5, 1.0, 0.5], vec![3, 2, 6, 7]),
            // Face 4: front boundary (z=1), owner=cell0
            Face::new(4, 0, None, [0.0, 0.0, 1.0], [0.5, 0.5, 1.0], vec![4, 5, 6, 7]),
            // Face 5: internal face (x=1), owner=cell0, neighbor=cell1
            Face::new(5, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.5], vec![1, 2, 6, 5]),
            // Face 6: right boundary (x=2), owner=cell1
            Face::new(6, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.5], vec![8, 9, 11, 10]),
            // Face 7: bottom boundary (y=0), owner=cell1
            Face::new(7, 1, None, [0.0, -1.0, 0.0], [1.5, 0.0, 0.5], vec![1, 8, 10, 5]),
            // Face 8: back boundary (z=0), owner=cell1
            Face::new(8, 1, None, [0.0, 0.0, -1.0], [1.5, 0.5, 0.0], vec![1, 8, 9, 2]),
            // Face 9: top boundary (y=1), owner=cell1
            Face::new(9, 1, None, [0.0, 1.0, 0.0], [1.5, 1.0, 0.5], vec![2, 9, 11, 6]),
            // Face 10: front boundary (z=1), owner=cell1
            Face::new(10, 1, None, [0.0, 0.0, 1.0], [1.5, 0.5, 1.0], vec![5, 10, 11, 6]),
        ];

        let cells = vec![
            Cell::new(
                0,
                [0.5, 0.5, 0.5],
                1.0,
                vec![0, 1, 2, 3, 4, 5],
                vec![1],
                vec![0, 1, 2, 3, 4, 5, 6, 7],
            ),
            Cell::new(
                1,
                [1.5, 0.5, 0.5],
                1.0,
                vec![5, 6, 7, 8, 9, 10],
                vec![0],
                vec![1, 8, 9, 2, 5, 10, 11, 6],
            ),
        ];

        let boundary_patches = vec![
            BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::VelocityInlet),
            BoundaryPatch::new("right".to_string(), vec![6], BoundaryType::PressureOutlet),
            BoundaryPatch::new("walls".to_string(), vec![1, 2, 3, 4, 7, 8, 9, 10], BoundaryType::Wall),
        ];

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches,
            dimension: 3,
        }
    }

    #[test]
    fn test_quality_report_orthogonal_mesh() {
        let mesh = build_two_cell_mesh();
        let report = check_mesh_quality(&mesh);

        // For perfectly orthogonal hex mesh, non-orthogonality should be near 0
        assert!(report.max_non_orthogonality < 1.0, "max_non_ortho = {}", report.max_non_orthogonality);
        assert!(report.avg_non_orthogonality < 1.0);
        assert_eq!(report.internal_face_count, 1);
        assert_eq!(report.cell_count, 2);
        assert_eq!(report.negative_volume_count, 0);
    }

    #[test]
    fn test_quality_report_skewness() {
        let mesh = build_two_cell_mesh();
        let report = check_mesh_quality(&mesh);

        // Perfectly centered face should have near-zero skewness
        assert!(report.max_skewness < 0.1, "max_skew = {}", report.max_skewness);
    }

    #[test]
    fn test_quality_report_aspect_ratio() {
        let mesh = build_two_cell_mesh();
        let report = check_mesh_quality(&mesh);

        // Unit cubes should have aspect ratio near 1.0
        assert!((report.max_aspect_ratio - 1.0).abs() < 0.1, "max_ar = {}", report.max_aspect_ratio);
    }

    #[test]
    fn test_quality_report_no_warnings() {
        let mesh = build_two_cell_mesh();
        let report = check_mesh_quality(&mesh);
        assert!(!report.has_warnings());
    }

    #[test]
    fn test_quality_report_negative_volume() {
        let mut mesh = build_two_cell_mesh();
        mesh.cells[0].volume = -1.0;
        let report = check_mesh_quality(&mesh);
        assert_eq!(report.negative_volume_count, 1);
        assert!(report.has_warnings());
    }

    #[test]
    fn test_quality_report_display() {
        let mesh = build_two_cell_mesh();
        let report = check_mesh_quality(&mesh);
        let s = format!("{}", report);
        assert!(s.contains("Mesh Quality Report"));
        assert!(s.contains("Cells: 2"));
    }

    #[test]
    fn test_non_orthogonality_skewed() {
        let mut mesh = build_two_cell_mesh();
        // Move cell 1 center to introduce non-orthogonality
        mesh.cells[1].center = [1.5, 0.5, 2.0];
        let report = check_mesh_quality(&mesh);
        assert!(report.max_non_orthogonality > 10.0, "max_non_ortho = {}", report.max_non_orthogonality);
    }
}
