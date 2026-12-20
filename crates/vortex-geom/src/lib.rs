//! Geometry intake analysis for vortex-cfd.
//!
//! The first Phase 1 geometry slice checks the properties a voxelizer and a
//! body-fitted solver both rely on: closed, oriented, manifold triangle
//! surfaces with no degenerate or duplicate faces, plus bounds, area, volume,
//! connected bodies and the smallest triangle edge as a feature-size proxy.

pub mod mesh;
pub use mesh::*;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use vortex_ir::{parse_stl_bytes, Point3};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshQuality {
    pub triangles: usize,
    pub vertices: usize,
    pub degenerate_triangles: usize,
    pub duplicate_faces: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_mismatch_edges: usize,
    pub bodies: usize,
    pub signed_volume: f64,
    pub surface_area: f64,
    pub outward: bool,
    pub watertight: bool,
    pub min_feature_length: Option<f64>,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
}

impl MeshQuality {
    /// Parseable, closed, oriented, manifold and outward-facing.
    pub fn valid(&self) -> bool {
        self.watertight && self.outward
    }

    /// Human-readable warnings in stable order; empty when [`Self::valid`].
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.triangles == 0 {
            out.push("mesh has no triangles".to_string());
        }
        if self.boundary_edges > 0 {
            out.push(format!(
                "mesh is open: {} boundary edges",
                self.boundary_edges
            ));
        }
        if self.non_manifold_edges > 0 {
            out.push(format!(
                "mesh is non-manifold: {} edges shared by more than two faces",
                self.non_manifold_edges
            ));
        }
        if self.orientation_mismatch_edges > 0 {
            out.push(format!(
                "mesh has inconsistent face orientation on {} edges",
                self.orientation_mismatch_edges
            ));
        }
        if self.degenerate_triangles > 0 {
            out.push(format!(
                "mesh has {} degenerate triangles",
                self.degenerate_triangles
            ));
        }
        if self.duplicate_faces > 0 {
            out.push(format!("mesh has {} duplicate faces", self.duplicate_faces));
        }
        if self.watertight && !self.outward {
            out.push("mesh normals point inward (signed volume is negative)".to_string());
        }
        out
    }
}

fn bounds(triangles: &[[Point3; 3]]) -> ([f64; 3], [f64; 3], f64) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for tri in triangles {
        for p in tri {
            min[0] = min[0].min(p.x);
            min[1] = min[1].min(p.y);
            min[2] = min[2].min(p.z);
            max[0] = max[0].max(p.x);
            max[1] = max[1].max(p.y);
            max[2] = max[2].max(p.z);
        }
    }
    if !min[0].is_finite() {
        min = [0.0; 3];
        max = [0.0; 3];
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    (min, max, diag)
}

fn orient_ok(a: usize, b: usize, c: usize) -> bool {
    let mut ids = [a, b, c];
    ids.sort_unstable();
    ids[0] != ids[1] && ids[1] != ids[2]
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Analyze a triangle soup as a surface mesh.
pub fn analyze_triangles(triangles: &[[Point3; 3]]) -> MeshQuality {
    let (min, max, diag) = bounds(triangles);
    let area_eps = (diag * 1e-10).powi(2).max(1e-24);
    let tol = (diag * 1e-7).max(1e-12);

    let mut vertex_ids: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut coord_to_id = |p: Point3| -> usize {
        let key = (
            (p.x / tol).round() as i64,
            (p.y / tol).round() as i64,
            (p.z / tol).round() as i64,
        );
        let next = vertex_ids.len();
        *vertex_ids.entry(key).or_insert(next)
    };

    let mut indexed: Vec<[usize; 3]> = Vec::with_capacity(triangles.len());
    let mut degenerate = 0usize;
    let mut duplicate_faces = 0usize;
    let mut face_counts: HashMap<[usize; 3], usize> = HashMap::new();
    // Undirected edge -> (count in ascending vertex order, count in descending order)
    let mut edges: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut surface_area = 0.0f64;
    let mut signed_volume = 0.0f64;
    let mut min_edge = f64::INFINITY;

    for tri in triangles {
        let p0 = tri[0];
        let p1 = tri[1];
        let p2 = tri[2];
        let ax = p1.x - p0.x;
        let ay = p1.y - p0.y;
        let az = p1.z - p0.z;
        let bx = p2.x - p0.x;
        let by = p2.y - p0.y;
        let bz = p2.z - p0.z;
        let cx = ay * bz - az * by;
        let cy = az * bx - ax * bz;
        let cz = ax * by - ay * bx;
        let cross_norm = (cx * cx + cy * cy + cz * cz).sqrt();
        let area = 0.5 * cross_norm;
        let finite = p0.x.is_finite()
            && p0.y.is_finite()
            && p0.z.is_finite()
            && p1.x.is_finite()
            && p1.y.is_finite()
            && p1.z.is_finite()
            && p2.x.is_finite()
            && p2.y.is_finite()
            && p2.z.is_finite();
        if !finite || area <= area_eps {
            degenerate += 1;
            continue;
        }
        let a = coord_to_id(p0);
        let b = coord_to_id(p1);
        let c = coord_to_id(p2);
        if !orient_ok(a, b, c) {
            degenerate += 1;
            continue;
        }
        let mut face_key = [a, b, c];
        face_key.sort_unstable();
        let count = face_counts.entry(face_key).or_insert(0);
        *count += 1;
        if *count >= 2 {
            duplicate_faces += 1;
        }
        surface_area += area;
        signed_volume += (p0.x * (p1.y * p2.z - p1.z * p2.y) - p0.y * (p1.x * p2.z - p1.z * p2.x)
            + p0.z * (p1.x * p2.y - p1.y * p2.x))
            / 6.0;
        for (pa, pb) in [(p0, p1), (p1, p2), (p2, p0)] {
            let dx = pb.x - pa.x;
            let dy = pb.y - pa.y;
            let dz = pb.z - pa.z;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len.is_finite() {
                min_edge = min_edge.min(len);
            }
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u < v {
                let e = edges.entry((u, v)).or_insert((0, 0));
                e.0 += 1;
            } else {
                let e = edges.entry((v, u)).or_insert((0, 0));
                e.1 += 1;
            }
        }
        indexed.push([a, b, c]);
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut orientation_mismatch_edges = 0usize;
    for &(fwd, rev) in edges.values() {
        let total = fwd + rev;
        if total == 1 {
            boundary_edges += 1;
        } else if total == 2 {
            if fwd != 1 || rev != 1 {
                orientation_mismatch_edges += 1;
            }
        } else if total > 2 {
            non_manifold_edges += 1;
        }
    }

    let n_vertices = vertex_ids.len();
    let mut uf = UnionFind::new(n_vertices);
    let mut used = vec![false; n_vertices];
    for [a, b, c] in &indexed {
        used[*a] = true;
        used[*b] = true;
        used[*c] = true;
        uf.union(*a, *b);
        uf.union(*b, *c);
    }
    let mut roots = std::collections::HashSet::new();
    for (i, used_i) in used.iter().enumerate() {
        if *used_i {
            roots.insert(uf.find(i));
        }
    }
    let bodies = roots.len();

    let watertight = !triangles.is_empty()
        && degenerate == 0
        && duplicate_faces == 0
        && boundary_edges == 0
        && non_manifold_edges == 0
        && orientation_mismatch_edges == 0;
    let outward = watertight && signed_volume > 0.0;
    let min_feature_length = if min_edge.is_finite() {
        Some(min_edge)
    } else {
        None
    };

    MeshQuality {
        triangles: triangles.len(),
        vertices: n_vertices,
        degenerate_triangles: degenerate,
        duplicate_faces,
        boundary_edges,
        non_manifold_edges,
        orientation_mismatch_edges,
        bodies,
        signed_volume,
        surface_area,
        outward,
        watertight,
        min_feature_length,
        bounds_min: min,
        bounds_max: max,
    }
}

/// Parse an STL byte buffer and analyze its surface quality.
pub fn analyze_stl(name: &str, bytes: &[u8]) -> Result<MeshQuality, String> {
    let geom = parse_stl_bytes(name, bytes)?;
    Ok(analyze_triangles(&geom.triangles))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(offset: f64) -> Vec<[Point3; 3]> {
        let p = |x: f64, y: f64, z: f64| Point3::new(x + offset, y + offset, z + offset);
        let a = p(0.0, 0.0, 0.0);
        let b = p(1.0, 0.0, 0.0);
        let c = p(1.0, 1.0, 0.0);
        let d = p(0.0, 1.0, 0.0);
        let e = p(0.0, 0.0, 1.0);
        let f = p(1.0, 0.0, 1.0);
        let g = p(1.0, 1.0, 1.0);
        let h = p(0.0, 1.0, 1.0);
        vec![
            [a, d, c],
            [a, c, b],
            [e, f, g],
            [e, g, h],
            [a, b, f],
            [a, f, e],
            [d, h, g],
            [d, g, c],
            [a, e, h],
            [a, h, d],
            [b, c, g],
            [b, g, f],
        ]
    }

    #[test]
    fn closed_cube_is_valid() {
        let q = analyze_triangles(&cube(0.0));
        assert_eq!(q.triangles, 12);
        assert_eq!(q.vertices, 8);
        assert_eq!(q.bodies, 1);
        assert!(q.watertight, "{q:?}");
        assert!(q.outward, "{q:?}");
        assert!(q.valid());
        assert_eq!(q.boundary_edges, 0);
        assert_eq!(q.non_manifold_edges, 0);
        assert_eq!(q.orientation_mismatch_edges, 0);
        assert!((q.signed_volume - 1.0).abs() < 1e-9);
        assert!((q.surface_area - 6.0).abs() < 1e-9);
        assert!((q.min_feature_length.unwrap() - 1.0).abs() < 1e-9);
        assert!(q.warnings().is_empty());
    }

    #[test]
    fn open_surface_is_not_watertight() {
        let tri = [[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ]];
        let q = analyze_triangles(&tri);
        assert!(!q.watertight);
        assert!(!q.valid());
        assert_eq!(q.boundary_edges, 3);
        assert!(q.warnings().iter().any(|w| w.contains("open")));
    }

    #[test]
    fn flipped_face_reports_orientation_mismatch() {
        let mut tris = cube(0.0);
        tris[0] = [tris[0][0], tris[0][2], tris[0][1]];
        let q = analyze_triangles(&tris);
        assert!(!q.watertight);
        assert_eq!(q.orientation_mismatch_edges, 3);
        assert!(q.warnings().iter().any(|w| w.contains("orientation")));
    }

    #[test]
    fn duplicate_face_is_rejected() {
        let mut tris = cube(0.0);
        tris.push(tris[0]);
        let q = analyze_triangles(&tris);
        assert_eq!(q.duplicate_faces, 1);
        assert!(!q.watertight);
        assert_eq!(q.non_manifold_edges, 3);
    }

    #[test]
    fn degenerate_triangle_is_counted() {
        let mut tris = cube(0.0);
        let p = Point3::new(0.0, 0.0, 0.0);
        tris.push([p, p, p]);
        let q = analyze_triangles(&tris);
        assert_eq!(q.degenerate_triangles, 1);
        assert!(!q.watertight);
    }

    #[test]
    fn two_closed_bodies_are_counted() {
        let mut tris = cube(0.0);
        tris.extend(cube(3.0));
        let q = analyze_triangles(&tris);
        assert_eq!(q.bodies, 2);
        assert!(q.watertight);
        assert!(q.outward);
        assert_eq!(q.boundary_edges, 0);
    }

    #[test]
    fn inverted_closed_cube_is_watertight_but_not_outward() {
        let mut tris = cube(0.0);
        for tri in &mut tris {
            tri.swap(1, 2);
        }
        let q = analyze_triangles(&tris);
        assert!(q.watertight, "{q:?}");
        assert!(!q.outward);
        assert!(q.signed_volume < 0.0);
        assert!(!q.valid());
        assert!(q.warnings().iter().any(|w| w.contains("inward")));
    }
}
