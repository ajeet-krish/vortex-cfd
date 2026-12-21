use std::collections::{BTreeMap, HashMap, HashSet};

use vortex_geom::{parse_msh_ascii, parse_su2, RawMesh};
use vortex_ir::{BoundaryCondition, BoundaryKind, Point2};

#[derive(Debug, Clone)]
pub struct Cell2D {
    pub nodes: Vec<usize>,
    pub centroid: [f64; 2],
    pub area: f64,
    pub faces: Vec<usize>,
    pub d_wall: f64,
}

#[derive(Debug, Clone)]
pub struct Face2D {
    pub nodes: [usize; 2],
    pub owner: usize,
    pub neighbor: Option<usize>,
    pub patch_id: Option<usize>,
    pub centroid: [f64; 2],
    pub normal: [f64; 2],
    pub length: f64,
    pub interp_weight: f64,
    pub d_pn: f64,
    pub d_ortho: f64,
    pub e_non_ortho: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct PatchInfo {
    pub name: String,
    pub faces: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct UnstructuredMesh2D {
    pub nodes: Vec<[f64; 2]>,
    pub cells: Vec<Cell2D>,
    pub faces: Vec<Face2D>,
    pub patches: Vec<PatchInfo>,
    pub patch_by_name: HashMap<String, usize>,
    pub bounds_min: [f64; 2],
    pub bounds_max: [f64; 2],
}

impl UnstructuredMesh2D {
    pub fn from_msh_ascii(text: &str) -> Result<Self, String> {
        let raw = parse_msh_ascii(text)?;
        Self::from_raw(&raw)
    }

    pub fn from_su2(text: &str) -> Result<Self, String> {
        let raw = parse_su2(text)?;
        Self::from_raw(&raw)
    }

    pub fn from_raw(raw: &RawMesh) -> Result<Self, String> {
        if raw.dimension != 2 {
            return Err(format!(
                "vortex-rans currently requires a 2D mesh, got {}D",
                raw.dimension
            ));
        }
        if raw.nodes.is_empty() {
            return Err("mesh has no nodes".to_string());
        }
        let nodes: Vec<[f64; 2]> = raw.nodes.iter().map(|p| [p.x, p.y]).collect();
        let mut bounds_min = [f64::INFINITY; 2];
        let mut bounds_max = [f64::NEG_INFINITY; 2];
        for p in &nodes {
            bounds_min[0] = bounds_min[0].min(p[0]);
            bounds_min[1] = bounds_min[1].min(p[1]);
            bounds_max[0] = bounds_max[0].max(p[0]);
            bounds_max[1] = bounds_max[1].max(p[1]);
        }

        let mut cells: Vec<Cell2D> = Vec::with_capacity(raw.triangles.len() + raw.quads.len());
        for tri in &raw.triangles {
            let mut poly = vec![tri[0], tri[1], tri[2]];
            let (area, centroid) = polygon_area_centroid(&nodes, &mut poly)?;
            cells.push(Cell2D {
                nodes: poly,
                centroid,
                area,
                faces: Vec::with_capacity(3),
                d_wall: 1.0,
            });
        }
        for quad in &raw.quads {
            let mut poly = vec![quad[0], quad[1], quad[2], quad[3]];
            let (area, centroid) = polygon_area_centroid(&nodes, &mut poly)?;
            cells.push(Cell2D {
                nodes: poly,
                centroid,
                area,
                faces: Vec::with_capacity(4),
                d_wall: 1.0,
            });
        }
        if cells.is_empty() {
            return Err("mesh has no 2D triangle or quad cells".to_string());
        }

        // Map undirected boundary edge -> patch name (fail closed if missing/unnamed).
        let mut boundary_patch_map: HashMap<(usize, usize), String> = HashMap::new();
        for edge in &raw.boundary_edges {
            let key = ordered_edge(edge.nodes[0], edge.nodes[1]);
            let Some(name) = edge
                .patch_name
                .as_ref()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            else {
                return Err(format!(
                    "boundary edge ({}, {}) has physical tag {} with no PhysicalName; fail closed",
                    edge.nodes[0], edge.nodes[1], edge.physical_tag
                ));
            };
            boundary_patch_map.insert(key, name.to_string());
        }

        // Build interior and boundary faces.
        // Directed edge (a, b) -> (cell_idx, face_idx_placeholder)
        let mut half_edges: HashMap<(usize, usize), usize> = HashMap::new();
        let mut faces: Vec<Face2D> = Vec::new();
        let mut patch_by_name: HashMap<String, usize> = HashMap::new();
        let mut patches: Vec<PatchInfo> = Vec::new();

        for (cell_idx, cell) in cells.iter().enumerate() {
            let n = cell.nodes.len();
            for k in 0..n {
                let u = cell.nodes[k];
                let v = cell.nodes[(k + 1) % n];
                if let Some(&face_idx) = half_edges.get(&(v, u)) {
                    // Shared interior face: owner already created it.
                    let face = &mut faces[face_idx];
                    if face.neighbor.is_some() {
                        return Err(format!("non-manifold interior edge ({u}, {v})"));
                    }
                    face.neighbor = Some(cell_idx);
                    let owner_c = cells[face.owner].centroid;
                    let neigh_c = cell.centroid;
                    let dx = neigh_c[0] - owner_c[0];
                    let dy = neigh_c[1] - owner_c[1];
                    let d_pn = (dx * dx + dy * dy).sqrt().max(1e-14);
                    let d_ortho = (dx * face.normal[0] + dy * face.normal[1]).max(1e-14);
                    // Linear interpolation weight w: phi_f = w * phi_P + (1 - w) * phi_N
                    let df_p = ((face.centroid[0] - owner_c[0]).powi(2)
                        + (face.centroid[1] - owner_c[1]).powi(2))
                    .sqrt();
                    let df_n = ((neigh_c[0] - face.centroid[0]).powi(2)
                        + (neigh_c[1] - face.centroid[1]).powi(2))
                    .sqrt();
                    let denom = (df_p + df_n).max(1e-14);
                    face.interp_weight = (df_n / denom).clamp(0.05, 0.95);
                    face.d_pn = d_pn;
                    face.d_ortho = d_ortho;
                    face.e_non_ortho = [
                        dx / d_pn - face.normal[0] * (d_ortho / d_pn),
                        dy / d_pn - face.normal[1] * (d_ortho / d_pn),
                    ];
                } else {
                    let pa = nodes[u];
                    let pb = nodes[v];
                    let ex = pb[0] - pa[0];
                    let ey = pb[1] - pa[1];
                    let length = (ex * ex + ey * ey).sqrt();
                    if length <= 1e-15 {
                        return Err(format!("degenerate zero-length edge ({u}, {v})"));
                    }
                    // Outward normal for CCW polygon: (ey, -ex) / length
                    let normal = [ey / length, -ex / length];
                    let centroid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                    let dx = centroid[0] - cell.centroid[0];
                    let dy = centroid[1] - cell.centroid[1];
                    let d_pn = (dx * dx + dy * dy).sqrt().max(1e-14);
                    let d_ortho = (dx * normal[0] + dy * normal[1]).abs().max(1e-14);
                    let face_idx = faces.len();
                    faces.push(Face2D {
                        nodes: [u, v],
                        owner: cell_idx,
                        neighbor: None,
                        patch_id: None,
                        centroid,
                        normal,
                        length,
                        interp_weight: 1.0,
                        d_pn,
                        d_ortho,
                        e_non_ortho: [0.0, 0.0],
                    });
                    half_edges.insert((u, v), face_idx);
                }
            }
        }

        // Attach face indices to cells and resolve boundary patch names (fail closed).
        for (face_idx, face) in faces.iter_mut().enumerate() {
            cells[face.owner].faces.push(face_idx);
            if let Some(neigh) = face.neighbor {
                cells[neigh].faces.push(face_idx);
            } else {
                let key = ordered_edge(face.nodes[0], face.nodes[1]);
                let Some(patch_name) = boundary_patch_map.get(&key) else {
                    return Err(format!(
                        "unmapped boundary edge ({}, {}) near ({:.4}, {:.4}); every boundary edge must belong to a named physical group",
                        face.nodes[0], face.nodes[1], face.centroid[0], face.centroid[1]
                    ));
                };
                let pid = if let Some(&id) = patch_by_name.get(patch_name) {
                    id
                } else {
                    let id = patches.len();
                    patch_by_name.insert(patch_name.clone(), id);
                    patches.push(PatchInfo {
                        name: patch_name.clone(),
                        faces: Vec::new(),
                    });
                    id
                };
                face.patch_id = Some(pid);
                patches[pid].faces.push(face_idx);
            }
        }

        Ok(Self {
            nodes,
            cells,
            faces,
            patches,
            patch_by_name,
            bounds_min,
            bounds_max,
        })
    }

    /// Validate that every mesh patch is mapped to a unique BoundaryCondition and
    /// every BoundaryCondition targets an existing mesh patch. Also computes
    /// cell wall distances to NoSlipWall / MovingWall patches.
    pub fn bind_and_compute_wall_distances(
        &mut self,
        bcs: &[BoundaryCondition],
    ) -> Result<Vec<BoundaryKind>, String> {
        let mut bound: Vec<Option<BoundaryKind>> = vec![None; self.patches.len()];
        for bc in bcs {
            let Some(&pid) = self.patch_by_name.get(&bc.target_patch) else {
                let known: Vec<&str> = self.patches.iter().map(|p| p.name.as_str()).collect();
                return Err(format!(
                    "boundary condition '{}' targets unknown patch '{}' (mesh patches: {:?})",
                    bc.id, bc.target_patch, known
                ));
            };
            if bound[pid].is_some() {
                return Err(format!(
                    "duplicate boundary condition targeting patch '{}'",
                    bc.target_patch
                ));
            }
            bound[pid] = Some(bc.kind.clone());
        }

        let mut unmapped = Vec::new();
        let mut resolved = Vec::with_capacity(self.patches.len());
        for (pid, maybe_kind) in bound.into_iter().enumerate() {
            match maybe_kind {
                Some(kind) => resolved.push(kind),
                None => unmapped.push(self.patches[pid].name.clone()),
            }
        }
        if !unmapped.is_empty() {
            return Err(format!(
                "mesh patches have no boundary conditions: {:?}",
                unmapped
            ));
        }

        let mut wall_centers: Vec<[f64; 2]> = Vec::new();
        for (pid, kind) in resolved.iter().enumerate() {
            if matches!(
                kind,
                BoundaryKind::NoSlipWall | BoundaryKind::MovingWall { .. }
            ) {
                for &fid in &self.patches[pid].faces {
                    wall_centers.push(self.faces[fid].centroid);
                }
            }
        }

        if wall_centers.is_empty() {
            let domain_scale = (self.bounds_max[0] - self.bounds_min[0])
                .max(self.bounds_max[1] - self.bounds_min[1])
                .max(1.0);
            for cell in &mut self.cells {
                cell.d_wall = domain_scale;
            }
        } else {
            for cell in &mut self.cells {
                let mut d2_min = f64::INFINITY;
                for wc in &wall_centers {
                    let dx = cell.centroid[0] - wc[0];
                    let dy = cell.centroid[1] - wc[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 < d2_min {
                        d2_min = d2;
                    }
                }
                cell.d_wall = d2_min.sqrt().max(1e-10);
            }
        }

        Ok(resolved)
    }

    pub fn patch_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.patches.iter().map(|p| p.name.clone()).collect();
        names.sort();
        names
    }
}

fn ordered_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn polygon_area_centroid(
    nodes: &[[f64; 2]],
    poly: &mut [usize],
) -> Result<(f64, [f64; 2]), String> {
    let n = poly.len();
    let mut signed_area2 = 0.0f64;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    for i in 0..n {
        let p0 = nodes[poly[i]];
        let p1 = nodes[poly[(i + 1) % n]];
        let cross = p0[0] * p1[1] - p1[0] * p0[1];
        signed_area2 += cross;
        cx += (p0[0] + p1[0]) * cross;
        cy += (p0[1] + p1[1]) * cross;
    }
    if signed_area2.abs() <= 1e-18 {
        return Err("degenerate zero-area cell in mesh".to_string());
    }
    if signed_area2 < 0.0 {
        poly.reverse();
        signed_area2 = -signed_area2;
        cx = -cx;
        cy = -cy;
    }
    let area = 0.5 * signed_area2;
    let inv = 1.0 / (3.0 * signed_area2);
    Ok((area, [cx * inv, cy * inv]))
}

fn write_msh_v2(
    nodes: &[[f64; 2]],
    quads: &[[usize; 4]],
    patch_names: &[&str],
    boundary_lines: &[(usize, usize, usize)], // (patch_idx_1based, n0_1based, n1_1based)
) -> String {
    let mut s = String::with_capacity(nodes.len() * 32 + quads.len() * 32);
    s.push_str("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");
    s.push_str(&format!("$PhysicalNames\n{}\n", patch_names.len() + 1));
    for (idx, name) in patch_names.iter().enumerate() {
        s.push_str(&format!("1 {} \"{}\"\n", idx + 1, name));
    }
    let fluid_tag = patch_names.len() + 1;
    s.push_str(&format!("2 {fluid_tag} \"fluid\"\n"));
    s.push_str("$EndPhysicalNames\n");

    s.push_str(&format!("$Nodes\n{}\n", nodes.len()));
    for (i, p) in nodes.iter().enumerate() {
        s.push_str(&format!("{} {:.12e} {:.12e} 0\n", i + 1, p[0], p[1]));
    }
    s.push_str("$EndNodes\n");

    let total_elems = boundary_lines.len() + quads.len();
    s.push_str(&format!("$Elements\n{total_elems}\n"));
    let mut eid = 1usize;
    for &(ptag, a, b) in boundary_lines {
        s.push_str(&format!("{eid} 1 2 {ptag} {ptag} {a} {b}\n"));
        eid += 1;
    }
    for q in quads {
        s.push_str(&format!(
            "{eid} 3 2 {fluid_tag} {fluid_tag} {} {} {} {}\n",
            q[0] + 1,
            q[1] + 1,
            q[2] + 1,
            q[3] + 1
        ));
        eid += 1;
    }
    s.push_str("$EndElements\n");
    s
}

/// Generate a stretched 2D flat-plate quad mesh in Gmsh MSH v2.2 ASCII.
/// Patches: `inlet`, `outlet`, `bottom_wall`, `top_farfield`.
pub fn generate_flat_plate_msh(
    nx: usize,
    ny: usize,
    length: f64,
    height: f64,
    stretch_y: f64,
) -> String {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut xs = Vec::with_capacity(nx + 1);
    for i in 0..=nx {
        let xi = i as f64 / nx as f64;
        // Mild clustering near leading edge x=0
        let x = length * (0.5 * xi + 0.5 * xi * xi);
        xs.push(x);
    }
    let mut ys = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        let eta = j as f64 / ny as f64;
        let y = if stretch_y > 1.01 {
            height * (stretch_y.powf(j as f64) - 1.0) / (stretch_y.powf(ny as f64) - 1.0)
        } else {
            height * eta
        };
        ys.push(y);
    }
    let idx = |i: usize, j: usize| -> usize { j * (nx + 1) + i };
    for &y in &ys {
        for &x in &xs {
            nodes.push([x, y]);
        }
    }
    let mut quads = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            quads.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    let mut lines = Vec::new();
    // 1: inlet, 2: outlet, 3: bottom_wall, 4: top_farfield
    for j in 0..ny {
        lines.push((1, idx(0, j) + 1, idx(0, j + 1) + 1));
        lines.push((2, idx(nx, j) + 1, idx(nx, j + 1) + 1));
    }
    for i in 0..nx {
        lines.push((3, idx(i, 0) + 1, idx(i + 1, 0) + 1));
        lines.push((4, idx(i, ny) + 1, idx(i + 1, ny) + 1));
    }
    write_msh_v2(
        &nodes,
        &quads,
        &["inlet", "outlet", "bottom_wall", "top_farfield"],
        &lines,
    )
}

/// Generate a 2D channel quad mesh in Gmsh MSH v2.2 ASCII with symmetric wall clustering.
/// Patches: `inlet`, `outlet`, `bottom_wall`, `top_wall`.
pub fn generate_channel_msh(
    nx: usize,
    ny: usize,
    length: f64,
    height: f64,
    stretch_y: f64,
) -> String {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut ys = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        let eta = j as f64 / ny as f64;
        let y = if stretch_y > 0.1 {
            let beta = stretch_y;
            0.5 * height * (1.0 + (beta * (2.0 * eta - 1.0)).tanh() / beta.tanh())
        } else {
            height * eta
        };
        ys.push(y);
    }
    let idx = |i: usize, j: usize| -> usize { j * (nx + 1) + i };
    for &y in &ys {
        for i in 0..=nx {
            let x = length * (i as f64 / nx as f64);
            nodes.push([x, y]);
        }
    }
    let mut quads = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            quads.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    let mut lines = Vec::new();
    for j in 0..ny {
        lines.push((1, idx(0, j) + 1, idx(0, j + 1) + 1));
        lines.push((2, idx(nx, j) + 1, idx(nx, j + 1) + 1));
    }
    for i in 0..nx {
        lines.push((3, idx(i, 0) + 1, idx(i + 1, 0) + 1));
        lines.push((4, idx(i, ny) + 1, idx(i + 1, ny) + 1));
    }
    write_msh_v2(
        &nodes,
        &quads,
        &["inlet", "outlet", "bottom_wall", "top_wall"],
        &lines,
    )
}

/// Generate a conformal 2D backward-facing step quad mesh in Gmsh MSH v2.2 ASCII.
/// Step corner is at (x=0, y=step_h); total outlet height is `expansion_ratio * step_h`.
/// Patches: `inlet`, `outlet`, `bottom_wall`, `step_wall`, `top_wall`.
#[allow(clippy::too_many_arguments)]
pub fn generate_bfs_msh(
    step_h: f64,
    expansion_ratio: f64,
    upstream_len: f64,
    downstream_len: f64,
    nx_up: usize,
    nx_down: usize,
    ny_in: usize,
    ny_step: usize,
) -> String {
    let h_out = expansion_ratio * step_h;
    let h_in = h_out - step_h;
    let mut nodes: Vec<[f64; 2]> = Vec::new();
    let mut node_map: HashMap<(usize, usize), usize> = HashMap::new();

    let nx_tot = nx_up + nx_down;
    let ny_tot = ny_step + ny_in;

    let mut xs = Vec::with_capacity(nx_tot + 1);
    for i in 0..=nx_up {
        let xi = i as f64 / nx_up as f64;
        xs.push(-upstream_len * (1.0 - xi));
    }
    for i in 1..=nx_down {
        let xi = i as f64 / nx_down as f64;
        // Cluster slightly near x=0
        xs.push(downstream_len * (0.45 * xi + 0.55 * xi * xi));
    }
    let mut ys = Vec::with_capacity(ny_tot + 1);
    for j in 0..=ny_step {
        let eta = j as f64 / ny_step as f64;
        ys.push(step_h * eta);
    }
    for j in 1..=ny_in {
        let eta = j as f64 / ny_in as f64;
        ys.push(step_h + h_in * eta);
    }

    let mut get_or_insert = |i: usize, j: usize| -> usize {
        if let Some(&id) = node_map.get(&(i, j)) {
            id
        } else {
            let id = nodes.len();
            nodes.push([xs[i], ys[j]]);
            node_map.insert((i, j), id);
            id
        }
    };

    let mut quads = Vec::new();
    // Upstream channel: i in 0..nx_up, j in ny_step..ny_tot
    for j in ny_step..ny_tot {
        for i in 0..nx_up {
            let a = get_or_insert(i, j);
            let b = get_or_insert(i + 1, j);
            let c = get_or_insert(i + 1, j + 1);
            let d = get_or_insert(i, j + 1);
            quads.push([a, b, c, d]);
        }
    }
    // Downstream channel: i in nx_up..nx_tot, j in 0..ny_tot
    for j in 0..ny_tot {
        for i in nx_up..nx_tot {
            let a = get_or_insert(i, j);
            let b = get_or_insert(i + 1, j);
            let c = get_or_insert(i + 1, j + 1);
            let d = get_or_insert(i, j + 1);
            quads.push([a, b, c, d]);
        }
    }

    // 1: inlet, 2: outlet, 3: bottom_wall, 4: step_wall, 5: top_wall
    let mut lines = Vec::new();
    for j in ny_step..ny_tot {
        lines.push((1, node_map[&(0, j)] + 1, node_map[&(0, j + 1)] + 1));
    }
    for j in 0..ny_tot {
        lines.push((
            2,
            node_map[&(nx_tot, j)] + 1,
            node_map[&(nx_tot, j + 1)] + 1,
        ));
    }
    for i in nx_up..nx_tot {
        lines.push((3, node_map[&(i, 0)] + 1, node_map[&(i + 1, 0)] + 1));
    }
    for i in 0..nx_up {
        lines.push((
            4,
            node_map[&(i, ny_step)] + 1,
            node_map[&(i + 1, ny_step)] + 1,
        ));
    }
    for j in 0..ny_step {
        lines.push((4, node_map[&(nx_up, j)] + 1, node_map[&(nx_up, j + 1)] + 1));
    }
    for i in 0..nx_tot {
        lines.push((
            5,
            node_map[&(i, ny_tot)] + 1,
            node_map[&(i + 1, ny_tot)] + 1,
        ));
    }

    write_msh_v2(
        &nodes,
        &quads,
        &["inlet", "outlet", "bottom_wall", "step_wall", "top_wall"],
        &lines,
    )
}

/// Generate a body-fitted O-grid quad mesh around a NACA 0012 airfoil in Gmsh MSH v2.2 ASCII.
/// Patches: `airfoil`, `farfield`.
pub fn generate_naca0012_msh(
    chord: f64,
    farfield_radius: f64,
    n_airfoil: usize,
    n_radial: usize,
    first_layer_h: f64,
) -> String {
    let n_theta = n_airfoil.max(16);
    // Compute NACA 0012 surface points around the loop: theta from 0 (TE) -> pi (LE) -> 2*pi (TE)
    let mut surf_pts: Vec<[f64; 2]> = Vec::with_capacity(n_theta);
    let mut surf_normals: Vec<[f64; 2]> = Vec::with_capacity(n_theta);
    for i in 0..n_theta {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_theta as f64);
        let xc = 0.5 * (1.0 + theta.cos()); // 1 at TE (0), 0 at LE (pi), 1 at TE (2pi)
        let yt = 5.0
            * 0.12
            * chord
            * (0.2969 * xc.sqrt() - 0.1260 * xc - 0.3516 * xc * xc + 0.2843 * xc.powi(3)
                - 0.1036 * xc.powi(4));
        let sign = if theta <= std::f64::consts::PI {
            1.0
        } else {
            -1.0
        };
        surf_pts.push([xc * chord, sign * yt]);
    }
    for i in 0..n_theta {
        let prev = surf_pts[(i + n_theta - 1) % n_theta];
        let next = surf_pts[(i + 1) % n_theta];
        let tx = next[0] - prev[0];
        let ty = next[1] - prev[1];
        let len = (tx * tx + ty * ty).sqrt().max(1e-12);
        // Outward normal for CCW loop (theta goes TE->upper->LE->lower->TE):
        // on upper surface tangent is (-1, 0), so outward normal (0, +1) is (ty, -tx)
        surf_normals.push([ty / len, -tx / len]);
    }

    // Geometric radial stretching ratio r: first_layer_h * (r^n_radial - 1) / (r - 1) = farfield_radius
    let mut ratio = 1.15f64;
    for _ in 0..40 {
        let f =
            first_layer_h * (ratio.powi(n_radial as i32) - 1.0) / (ratio - 1.0) - farfield_radius;
        let df = first_layer_h
            * ((n_radial as f64) * ratio.powi(n_radial as i32 - 1) * (ratio - 1.0)
                - (ratio.powi(n_radial as i32) - 1.0))
            / ((ratio - 1.0) * (ratio - 1.0));
        if df.abs() > 1e-12 {
            ratio = (ratio - f / df).clamp(1.01, 2.0);
        }
    }

    let center = [0.5 * chord, 0.0];
    let mut nodes = Vec::with_capacity(n_theta * (n_radial + 1));
    for j in 0..=n_radial {
        let s_frac = if j == 0 {
            0.0
        } else {
            (ratio.powi(j as i32) - 1.0) / (ratio.powi(n_radial as i32) - 1.0)
        };
        let r_dist = farfield_radius * s_frac;
        let blend = s_frac.powf(0.6);
        for i in 0..n_theta {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_theta as f64);
            let outer = [
                center[0] + farfield_radius * theta.cos(),
                center[1] + farfield_radius * theta.sin(),
            ];
            let near = [
                surf_pts[i][0] + r_dist * surf_normals[i][0],
                surf_pts[i][1] + r_dist * surf_normals[i][1],
            ];
            let p = [
                (1.0 - blend) * near[0] + blend * outer[0],
                (1.0 - blend) * near[1] + blend * outer[1],
            ];
            nodes.push(p);
        }
    }

    let idx = |i: usize, j: usize| -> usize { j * n_theta + (i % n_theta) };
    let mut quads = Vec::with_capacity(n_theta * n_radial);
    for j in 0..n_radial {
        for i in 0..n_theta {
            quads.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    let mut lines = Vec::with_capacity(2 * n_theta);
    // 1: airfoil, 2: farfield
    for i in 0..n_theta {
        lines.push((1, idx(i, 0) + 1, idx(i + 1, 0) + 1));
        lines.push((2, idx(i, n_radial) + 1, idx(i + 1, n_radial) + 1));
    }

    write_msh_v2(&nodes, &quads, &["airfoil", "farfield"], &lines)
}

#[allow(dead_code)]
fn _keep_point2_import(_p: Point2) {}
#[allow(dead_code)]
fn _keep_collections_import(_s: HashSet<usize>, _b: BTreeMap<usize, usize>) {}
