//! External mesh intake: Gmsh MSH v2 ASCII and SU2 mesh files.
//!
//! Supported elements are linear triangles (2D) and linear tetrahedra (3D).
//! Boundary topology for tetrahedral meshes is extracted as the set of
//! single-face tetrahedron faces and checked with the same triangle quality
//! analysis as STL surfaces.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use vortex_ir::Point3;

use crate::{analyze_triangles, MeshQuality};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshDocument {
    pub format: String,
    pub dimension: u8,
    pub nodes: usize,
    pub elements: usize,
    pub triangles: usize,
    pub tetrahedra: usize,
    pub boundary: MeshQuality,
    pub volume: Option<f64>,
    pub orientation_fixes: usize,
    pub warnings: Vec<String>,
}

impl MeshDocument {
    /// Closed, manifold, outward boundary for 3D; consistent non-manifold-free
    /// triangles for 2D (a 2D meshed surface naturally has boundary edges).
    pub fn valid(&self) -> bool {
        if self.dimension == 2 {
            self.triangles > 0
                && self.boundary.degenerate_triangles == 0
                && self.boundary.non_manifold_edges == 0
                && self.boundary.orientation_mismatch_edges == 0
        } else {
            self.tetrahedra > 0 && self.boundary.watertight && self.boundary.outward
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryEdge {
    pub nodes: [usize; 2],
    pub physical_tag: i32,
    pub patch_name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct RawMesh {
    pub dimension: u8,
    pub nodes: Vec<Point3>,
    pub triangles: Vec<[usize; 3]>,
    pub quads: Vec<[usize; 4]>,
    pub tetrahedra: Vec<[usize; 4]>,
    pub boundary_edges: Vec<BoundaryEdge>,
    pub physical_names: HashMap<i32, String>,
}

/// Parse a Gmsh v2 ASCII `.msh` file.
pub fn parse_msh_ascii(text: &str) -> Result<RawMesh, String> {
    let mut lines = text.lines();
    let mut raw = RawMesh::default();
    let mut node_index: HashMap<i64, usize> = HashMap::new();
    let mut saw_format = false;
    while let Some(line) = lines.next() {
        let line = line.trim();
        match line {
            "$MeshFormat" => {
                let fmt = lines.next().ok_or("missing $MeshFormat line")?.trim();
                let parts: Vec<&str> = fmt.split_whitespace().collect();
                if parts.len() < 2 || !parts[0].starts_with("2.") {
                    return Err(format!(
                        "unsupported Gmsh mesh format '{fmt}'; only MSH v2 ASCII is supported"
                    ));
                }
                if parts[1] != "0" {
                    return Err(
                        "binary Gmsh .msh files are not supported; export ASCII MSH v2".to_string(),
                    );
                }
                saw_format = true;
            }
            "$PhysicalNames" => {
                let count: usize = lines
                    .next()
                    .ok_or("missing $PhysicalNames count")?
                    .trim()
                    .parse()
                    .map_err(|_| "invalid $PhysicalNames count".to_string())?;
                for _ in 0..count {
                    let row = lines.next().ok_or("truncated $PhysicalNames section")?;
                    let mut it = row.split_whitespace();
                    let _dim: i32 = it
                        .next()
                        .ok_or("missing physical dim")?
                        .parse()
                        .map_err(|_| "invalid physical dim".to_string())?;
                    let tag: i32 = it
                        .next()
                        .ok_or("missing physical tag")?
                        .parse()
                        .map_err(|_| "invalid physical tag".to_string())?;
                    let rest = it.collect::<Vec<_>>().join(" ");
                    let name = rest.trim().trim_matches('"').to_string();
                    if !name.is_empty() {
                        raw.physical_names.insert(tag, name);
                    }
                }
            }
            "$Nodes" => {
                let count: usize = lines
                    .next()
                    .ok_or("missing $Nodes count")?
                    .trim()
                    .parse()
                    .map_err(|_| "invalid $Nodes count".to_string())?;
                if count > 5_000_000 {
                    return Err(format!("node count {count} exceeds the 5,000,000 limit"));
                }
                for _ in 0..count {
                    let row = lines.next().ok_or("truncated $Nodes section")?;
                    let mut it = row.split_whitespace();
                    let id: i64 = it
                        .next()
                        .ok_or("missing node id")?
                        .parse()
                        .map_err(|_| "invalid node id".to_string())?;
                    let x: f64 = it
                        .next()
                        .ok_or("missing node x")?
                        .parse()
                        .map_err(|_| "invalid node x".to_string())?;
                    let y: f64 = it
                        .next()
                        .ok_or("missing node y")?
                        .parse()
                        .map_err(|_| "invalid node y".to_string())?;
                    let z: f64 = it
                        .next()
                        .ok_or("missing node z")?
                        .parse()
                        .map_err(|_| "invalid node z".to_string())?;
                    node_index.insert(id, raw.nodes.len());
                    raw.nodes.push(Point3::new(x, y, z));
                }
            }
            "$Elements" => {
                let count: usize = lines
                    .next()
                    .ok_or("missing $Elements count")?
                    .trim()
                    .parse()
                    .map_err(|_| "invalid $Elements count".to_string())?;
                if count > 5_000_000 {
                    return Err(format!("element count {count} exceeds the 5,000,000 limit"));
                }
                for _ in 0..count {
                    let row = lines.next().ok_or("truncated $Elements section")?;
                    let toks: Vec<&str> = row.split_whitespace().collect();
                    if toks.len() < 4 {
                        return Err("element line has too few fields".to_string());
                    }
                    let etype: u32 = toks[1]
                        .parse()
                        .map_err(|_| "invalid element type".to_string())?;
                    let ntags: usize = toks[2]
                        .parse()
                        .map_err(|_| "invalid element tag count".to_string())?;
                    let physical_tag: i32 = if ntags > 0 && toks.len() > 3 {
                        toks[3].parse().unwrap_or(0)
                    } else {
                        0
                    };
                    let node_start = 3 + ntags;
                    if toks.len() <= node_start {
                        return Err("element line has no node list".to_string());
                    }
                    let ids: Result<Vec<usize>, String> = toks[node_start..]
                        .iter()
                        .map(|t| {
                            let id: i64 = t
                                .parse()
                                .map_err(|_| format!("invalid element node id '{t}'"))?;
                            node_index
                                .get(&id)
                                .copied()
                                .ok_or_else(|| format!("element references unknown node id {id}"))
                        })
                        .collect();
                    let ids = ids?;
                    match etype {
                        15 => {} // point
                        1 if ids.len() == 2 => raw.boundary_edges.push(BoundaryEdge {
                            nodes: [ids[0], ids[1]],
                            physical_tag,
                            patch_name: None,
                        }),
                        2 if ids.len() == 3 => raw.triangles.push([ids[0], ids[1], ids[2]]),
                        3 if ids.len() == 4 => raw.quads.push([ids[0], ids[1], ids[2], ids[3]]),
                        4 if ids.len() == 4 => {
                            raw.tetrahedra.push([ids[0], ids[1], ids[2], ids[3]])
                        }
                        1..=4 => {
                            return Err(format!("element type {etype} has {} nodes", ids.len()));
                        }
                        _ => {}
                    }
                }
            }
            "$EndMeshFormat" | "$EndPhysicalNames" | "$EndNodes" | "$EndElements" => {}
            other if other.starts_with('$') => {
                let end = format!("$End{}", &other[1..]);
                let mut closed = false;
                for skip in lines.by_ref() {
                    if skip.trim() == end {
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(format!("unterminated section {other}"));
                }
            }
            other if !other.is_empty() && !other.starts_with('#') => {
                return Err(format!("unexpected Gmsh content: '{other}'"));
            }
            _ => {}
        }
    }
    if !saw_format {
        return Err("missing $MeshFormat section".to_string());
    }
    finalize_raw(raw)
}

/// Parse a SU2 `.su2` mesh file with linear triangles or tetrahedra.
pub fn parse_su2(text: &str) -> Result<RawMesh, String> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('%') && !l.starts_with('#'))
        .collect();
    let mut raw = RawMesh::default();
    let mut dim: Option<u8> = None;
    let mut i = 0usize;
    let mut saw_points = false;
    while i < lines.len() {
        let line = lines[i];
        let mut parts = line.splitn(2, '=');
        let key = parts.next().unwrap_or("").trim();
        let value = parts.next().unwrap_or("").trim();
        match key {
            "NDIME" => {
                dim = Some(
                    value
                        .parse::<u8>()
                        .map_err(|_| "invalid NDIME".to_string())?,
                );
            }
            "NELEM" => {
                let d = dim.ok_or("NELEM appears before NDIME")?;
                let count: usize = value.parse().map_err(|_| "invalid NELEM".to_string())?;
                i += 1;
                for _ in 0..count {
                    if i >= lines.len() {
                        return Err("truncated NELEM section".to_string());
                    }
                    let toks: Vec<&str> = lines[i].split_whitespace().collect();
                    if toks.len() < 2 {
                        return Err("element line has too few fields".to_string());
                    }
                    let etype: u32 = toks[0]
                        .parse()
                        .map_err(|_| "invalid element type".to_string())?;
                    let ids: Result<Vec<usize>, String> = toks[1..]
                        .iter()
                        .map(|t| {
                            t.parse::<usize>()
                                .map_err(|_| format!("invalid node index '{t}'"))
                        })
                        .collect();
                    let ids = ids?;
                    match (d, etype) {
                        (2, 5) if ids.len() >= 3 => raw.triangles.push([ids[0], ids[1], ids[2]]),
                        (2, 9) if ids.len() >= 4 => {
                            raw.quads.push([ids[0], ids[1], ids[2], ids[3]])
                        }
                        (3, 10) if ids.len() >= 4 => {
                            raw.tetrahedra.push([ids[0], ids[1], ids[2], ids[3]])
                        }
                        (2, 5) | (2, 9) | (3, 10) => {
                            return Err(format!("wrong node count for element type {etype}"))
                        }
                        (_, _) => {
                            return Err(format!(
                                "unsupported SU2 element type {etype} for NDIME={d}; use linear triangles (5), quads (9), or tetrahedra (10)"
                            ))
                        }
                    }
                    i += 1;
                }
                continue;
            }
            "NPOIN" => {
                let d = dim.ok_or("NPOIN appears before NDIME")?;
                let count: usize = value
                    .split_whitespace()
                    .next()
                    .ok_or("missing NPOIN count")?
                    .parse()
                    .map_err(|_| "invalid NPOIN count".to_string())?;
                i += 1;
                if count > 5_000_000 {
                    return Err(format!("node count {count} exceeds the 5,000,000 limit"));
                }
                for _ in 0..count {
                    if i >= lines.len() {
                        return Err("truncated NPOIN section".to_string());
                    }
                    let toks: Vec<&str> = lines[i].split_whitespace().collect();
                    if toks.len() < d as usize {
                        return Err("point line has too few coordinates".to_string());
                    }
                    let x: f64 = toks[0]
                        .parse()
                        .map_err(|_| "invalid x coordinate".to_string())?;
                    let y: f64 = toks[1]
                        .parse()
                        .map_err(|_| "invalid y coordinate".to_string())?;
                    let z: f64 = if d == 3 {
                        toks[2]
                            .parse()
                            .map_err(|_| "invalid z coordinate".to_string())?
                    } else {
                        0.0
                    };
                    raw.nodes.push(Point3::new(x, y, z));
                    i += 1;
                }
                saw_points = true;
                continue;
            }
            "NMARK" => {
                let nmark: usize = value.parse().map_err(|_| "invalid NMARK".to_string())?;
                i += 1;
                for m_idx in 0..nmark {
                    if i >= lines.len() {
                        break;
                    }
                    let mut tag_parts = lines[i].splitn(2, '=');
                    let tag_key = tag_parts.next().unwrap_or("").trim();
                    let tag_val = tag_parts.next().unwrap_or("").trim();
                    if tag_key != "MARKER_TAG" {
                        return Err(format!("expected MARKER_TAG, got '{}'", lines[i]));
                    }
                    let patch_name = tag_val.to_string();
                    let phys_tag = (m_idx + 1) as i32;
                    raw.physical_names.insert(phys_tag, patch_name.clone());
                    i += 1;
                    if i >= lines.len() {
                        return Err("missing MARKER_ELEMS".to_string());
                    }
                    let mut elem_parts = lines[i].splitn(2, '=');
                    let elem_key = elem_parts.next().unwrap_or("").trim();
                    let elem_val = elem_parts.next().unwrap_or("").trim();
                    if elem_key != "MARKER_ELEMS" {
                        return Err(format!("expected MARKER_ELEMS, got '{}'", lines[i]));
                    }
                    let count: usize = elem_val
                        .parse()
                        .map_err(|_| "invalid MARKER_ELEMS".to_string())?;
                    i += 1;
                    for _ in 0..count {
                        if i >= lines.len() {
                            return Err("truncated MARKER_ELEMS section".to_string());
                        }
                        let toks: Vec<&str> = lines[i].split_whitespace().collect();
                        if toks.len() >= 3 && toks[0] == "3" {
                            let a: usize = toks[1]
                                .parse()
                                .map_err(|_| "invalid marker node index".to_string())?;
                            let b: usize = toks[2]
                                .parse()
                                .map_err(|_| "invalid marker node index".to_string())?;
                            raw.boundary_edges.push(BoundaryEdge {
                                nodes: [a, b],
                                physical_tag: phys_tag,
                                patch_name: Some(patch_name.clone()),
                            });
                        }
                        i += 1;
                    }
                }
                break;
            }
            "MARKER_TAG" | "MARKER_ELEMS" => break,
            _ => {}
        }
        i += 1;
    }
    if dim.is_none() {
        return Err("missing NDIME".to_string());
    }
    if !saw_points {
        return Err("missing NPOIN section".to_string());
    }
    for tri in &raw.triangles {
        if tri.iter().any(|&id| id >= raw.nodes.len()) {
            return Err("element references a node index out of range".to_string());
        }
    }
    for tet in &raw.tetrahedra {
        if tet.iter().any(|&id| id >= raw.nodes.len()) {
            return Err("element references a node index out of range".to_string());
        }
    }
    for quad in &raw.quads {
        if quad.iter().any(|&id| id >= raw.nodes.len()) {
            return Err("quad references a node index out of range".to_string());
        }
    }
    for edge in &raw.boundary_edges {
        if edge.nodes.iter().any(|&id| id >= raw.nodes.len()) {
            return Err("boundary edge references a node index out of range".to_string());
        }
    }
    finalize_raw(raw)
}

fn finalize_raw(mut raw: RawMesh) -> Result<RawMesh, String> {
    if raw.nodes.is_empty() {
        return Err("mesh has no nodes".to_string());
    }
    if raw.triangles.is_empty() && raw.quads.is_empty() && raw.tetrahedra.is_empty() {
        return Err(
            "mesh has no supported linear triangle, quad, or tetrahedron elements".to_string(),
        );
    }
    for edge in &mut raw.boundary_edges {
        if edge.patch_name.is_none() {
            if let Some(name) = raw.physical_names.get(&edge.physical_tag) {
                edge.patch_name = Some(name.clone());
            }
        }
    }
    raw.dimension = if !raw.tetrahedra.is_empty() { 3 } else { 2 };
    if raw.dimension == 3 && (!raw.triangles.is_empty() || !raw.quads.is_empty()) {
        // Boundary faces included alongside volume elements are ignored
        // for topology; the tetrahedron boundary is extracted instead.
        raw.triangles.clear();
        raw.quads.clear();
    }
    Ok(raw)
}

fn tetra_signed_volume(a: Point3, b: Point3, c: Point3, d: Point3) -> f64 {
    let ax = b.x - a.x;
    let ay = b.y - a.y;
    let az = b.z - a.z;
    let bx = c.x - a.x;
    let by = c.y - a.y;
    let bz = c.z - a.z;
    let cx = d.x - a.x;
    let cy = d.y - a.y;
    let cz = d.z - a.z;
    (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6.0
}

/// Analyze a parsed raw mesh, extracting the boundary of tetrahedral meshes.
pub fn analyze_raw(format: &str, raw: &RawMesh) -> MeshDocument {
    if raw.dimension == 2 {
        let mut tris: Vec<[Point3; 3]> = raw
            .triangles
            .iter()
            .map(|t| [raw.nodes[t[0]], raw.nodes[t[1]], raw.nodes[t[2]]])
            .collect();
        for q in &raw.quads {
            tris.push([raw.nodes[q[0]], raw.nodes[q[1]], raw.nodes[q[2]]]);
            tris.push([raw.nodes[q[0]], raw.nodes[q[2]], raw.nodes[q[3]]]);
        }
        let elem_count = raw.triangles.len() + raw.quads.len();
        let boundary = analyze_triangles(&tris);
        let mut warnings = Vec::new();
        if boundary.boundary_edges > 0 {
            warnings.push(format!(
                "2D mesh has {} boundary edges (expected for an open domain)",
                boundary.boundary_edges
            ));
        }
        if boundary.degenerate_triangles > 0 {
            warnings.push(format!(
                "mesh has {} degenerate triangles",
                boundary.degenerate_triangles
            ));
        }
        if boundary.orientation_mismatch_edges > 0 {
            warnings.push(format!(
                "mesh has {} edges with inconsistent triangle orientation",
                boundary.orientation_mismatch_edges
            ));
        }
        return MeshDocument {
            format: format.to_string(),
            dimension: 2,
            nodes: raw.nodes.len(),
            elements: elem_count,
            triangles: elem_count,
            tetrahedra: 0,
            boundary,
            volume: None,
            orientation_fixes: 0,
            warnings,
        };
    }

    let mut volume = 0.0f64;
    let mut orientation_fixes = 0usize;
    let mut face_counts: HashMap<(usize, usize, usize), (usize, [usize; 3])> = HashMap::new();
    for tet in &raw.tetrahedra {
        let p = [
            raw.nodes[tet[0]],
            raw.nodes[tet[1]],
            raw.nodes[tet[2]],
            raw.nodes[tet[3]],
        ];
        let mut ids = *tet;
        let mut vol = tetra_signed_volume(p[0], p[1], p[2], p[3]);
        if vol < 0.0 {
            orientation_fixes += 1;
            ids.swap(1, 2);
            vol = -vol;
        }
        volume += vol;
        let [a, b, c, d] = ids;
        for face in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
            let mut key = face;
            key.sort_unstable();
            let entry = face_counts
                .entry((key[0], key[1], key[2]))
                .or_insert((0, face));
            entry.0 += 1;
        }
    }
    let boundary_tris: Vec<[Point3; 3]> = face_counts
        .values()
        .filter(|(count, _)| *count == 1)
        .map(|(_, face)| [raw.nodes[face[0]], raw.nodes[face[1]], raw.nodes[face[2]]])
        .collect();
    let boundary = analyze_triangles(&boundary_tris);
    let mut warnings = Vec::new();
    if !boundary.watertight {
        warnings.push(format!(
            "tetrahedral mesh boundary is not watertight: {} boundary edges, {} non-manifold edges, {} orientation mismatches",
            boundary.boundary_edges, boundary.non_manifold_edges, boundary.orientation_mismatch_edges
        ));
    } else if !boundary.outward {
        warnings.push("tetrahedral mesh boundary is inverted (negative volume)".to_string());
    }
    if orientation_fixes > 0 {
        warnings.push(format!(
            "{orientation_fixes} tetrahedra had negative orientation and were reoriented for boundary extraction"
        ));
    }
    MeshDocument {
        format: format.to_string(),
        dimension: 3,
        nodes: raw.nodes.len(),
        elements: raw.tetrahedra.len(),
        triangles: 0,
        tetrahedra: raw.tetrahedra.len(),
        boundary,
        volume: Some(volume),
        orientation_fixes,
        warnings,
    }
}

/// Parse and analyze a supported external mesh by format name ("msh" or "su2").
pub fn analyze_external_mesh(format: &str, text: &str) -> Result<MeshDocument, String> {
    let raw = match format.to_ascii_lowercase().as_str() {
        "msh" | "gmsh" => parse_msh_ascii(text)?,
        "su2" => parse_su2(text)?,
        other => return Err(format!("unsupported mesh format '{other}'; use msh or su2")),
    };
    Ok(analyze_raw(&format.to_ascii_lowercase(), &raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MSH_2D: &str = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n$Elements\n2\n1 2 2 1 0 1 2 3\n2 2 2 1 0 1 3 4\n$EndElements\n";

    const SU2_2D: &str = "NDIME= 2\nNELEM= 2\n5 0 1 2\n5 0 2 3\nNPOIN= 4\n0 0 0\n1 0 1\n1 1 2\n0 1 3\nNMARK= 1\nMARKER_TAG= wall\nMARKER_ELEMS= 1\n3 0 1\n";

    // Unit cube decomposed into 6 tetrahedra along the 0-6 diagonal.
    const MSH_3D: &str = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n8\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n$EndNodes\n$Elements\n6\n1 4 2 0 1 1 2 3 7\n2 4 2 0 1 1 3 4 7\n3 4 2 0 1 1 4 8 7\n4 4 2 0 1 1 8 5 7\n5 4 2 0 1 1 5 6 7\n6 4 2 0 1 1 6 2 7\n$EndElements\n";

    const SU2_3D: &str = "NDIME= 3\nNELEM= 6\n10 0 1 2 6\n10 0 2 3 6\n10 0 3 7 6\n10 0 7 4 6\n10 0 4 5 6\n10 0 5 1 6\nNPOIN= 8\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n";

    #[test]
    fn gmsh_2d_square_triangles() {
        let m = analyze_external_mesh("msh", MSH_2D).unwrap();
        assert_eq!(m.dimension, 2);
        assert_eq!(m.triangles, 2);
        assert_eq!(m.nodes, 4);
        assert_eq!(m.boundary.boundary_edges, 4);
        assert_eq!(m.boundary.degenerate_triangles, 0);
        assert_eq!(m.boundary.orientation_mismatch_edges, 0);
        assert!(m.valid(), "{m:?}");
        assert!((m.boundary.surface_area - 1.0).abs() < 1e-9);
    }

    #[test]
    fn su2_2d_square_matches_gmsh_metrics() {
        let m = analyze_external_mesh("su2", SU2_2D).unwrap();
        assert_eq!(m.dimension, 2);
        assert_eq!(m.triangles, 2);
        assert!(m.valid());
        assert!((m.boundary.surface_area - 1.0).abs() < 1e-9);
    }

    #[test]
    fn gmsh_3d_cube_tetrahedra_have_closed_outward_boundary() {
        let m = analyze_external_mesh("msh", MSH_3D).unwrap();
        assert_eq!(m.dimension, 3);
        assert_eq!(m.tetrahedra, 6);
        assert_eq!(m.nodes, 8);
        assert!(m.boundary.watertight, "{m:?}");
        assert!(m.boundary.outward, "{m:?}");
        assert!(m.valid(), "{m:?}");
        assert!((m.volume.unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(m.boundary.boundary_edges, 0);
    }

    #[test]
    fn su2_3d_cube_matches() {
        let m = analyze_external_mesh("su2", SU2_3D).unwrap();
        assert_eq!(m.dimension, 3);
        assert_eq!(m.tetrahedra, 6);
        assert!(m.boundary.watertight, "{m:?}");
        assert!(m.boundary.outward, "{m:?}");
        assert!(m.valid());
        assert!((m.volume.unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_binary_msh_and_unknown_format() {
        let err =
            analyze_external_mesh("msh", "$MeshFormat\n2.2 1 8\n$EndMeshFormat\n").unwrap_err();
        assert!(err.contains("binary"));
        assert!(analyze_external_mesh("cgns", "x").is_err());
    }
}
