//! Grid Convergence Index (ASME V&V 20 style) for three grid levels.
//!
//! Inputs are the primary metric and cell counts of three completed runs on
//! successively refined grids. The calculation reports the effective mesh
//! ratio, observed order of accuracy, Richardson extrapolation and the
//! fine-grid GCI with safety factor 1.25, or refuses to invent a number when
//! the data are oscillatory or within roundoff.

use serde::{Deserialize, Serialize};

pub const GCI_SAFETY_FACTOR: f64 = 1.25;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciLevel {
    pub run_id: String,
    pub case_id: String,
    pub grid: [u32; 3],
    pub cells: u64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciResult {
    pub case_id: String,
    pub metric: String,
    pub levels: [GciLevel; 3],
    pub refinement_ratios: [f64; 2],
    pub effective_ratio: f64,
    pub convergence: String,
    pub status: String,
    pub observed_order: Option<f64>,
    pub richardson_extrapolated: Option<f64>,
    pub gci_fine_percent: Option<f64>,
    pub safety_factor: f64,
    pub interpretation: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GciError {
    CaseMismatch,
    GridOrder,
    NonFinite,
}

impl std::fmt::Display for GciError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GciError::CaseMismatch => write!(
                f,
                "the three runs must belong to the same case id and dimension"
            ),
            GciError::GridOrder => write!(
                f,
                "cell counts must increase strictly from coarse to medium to fine"
            ),
            GciError::NonFinite => write!(f, "metric values must be finite"),
        }
    }
}

pub fn compute_gci(
    metric: &str,
    coarse: GciLevel,
    medium: GciLevel,
    fine: GciLevel,
) -> Result<GciResult, GciError> {
    if coarse.case_id != medium.case_id || medium.case_id != fine.case_id {
        return Err(GciError::CaseMismatch);
    }
    if !(coarse.cells < medium.cells && medium.cells < fine.cells) {
        return Err(GciError::GridOrder);
    }
    if !(coarse.value.is_finite() && medium.value.is_finite() && fine.value.is_finite()) {
        return Err(GciError::NonFinite);
    }
    let grid = coarse.grid;
    let is_3d = grid[2] > 1;
    let d = if is_3d { 3.0 } else { 2.0 };
    let r21 = (medium.cells as f64 / coarse.cells as f64).powf(1.0 / d);
    let r32 = (fine.cells as f64 / medium.cells as f64).powf(1.0 / d);
    let r = (r21 * r32).sqrt();
    let f1 = coarse.value;
    let f2 = medium.value;
    let f3 = fine.value;
    let e21 = f2 - f1;
    let e32 = f3 - f2;
    let scale = f1.abs().max(f2.abs()).max(f3.abs()).max(1e-12);
    let roundoff = 1e-12 * scale;

    let mut result = GciResult {
        case_id: coarse.case_id.clone(),
        metric: metric.to_string(),
        levels: [coarse, medium, fine],
        refinement_ratios: [r21, r32],
        effective_ratio: r,
        convergence: "indeterminate".to_string(),
        status: "indeterminate".to_string(),
        observed_order: None,
        richardson_extrapolated: None,
        gci_fine_percent: None,
        safety_factor: GCI_SAFETY_FACTOR,
        interpretation: String::new(),
    };

    if e32.abs() <= roundoff {
        result.interpretation =
            "medium and fine values agree within roundoff; add a finer level or use a metric with more dynamic range".to_string();
        return Ok(result);
    }
    if e21 * e32 > 0.0 {
        let ratio = (e21 / e32).abs();
        if ratio <= 0.0 || r <= 1.0 {
            result.interpretation = "refinement ratio or error ratio is not positive".to_string();
            return Ok(result);
        }
        let p = ratio.ln() / r.ln();
        let denom = r.powf(p) - 1.0;
        if !p.is_finite() || p <= 0.0 || !denom.is_finite() || denom.abs() < 1e-12 {
            result.interpretation =
                "observed order or extrapolation denominator is not usable".to_string();
            return Ok(result);
        }
        let f_ext = f3 + e32 / denom;
        let gci_percent = GCI_SAFETY_FACTOR * e32.abs() / (f3.abs().max(1e-30) * denom) * 100.0;
        result.convergence = "monotonic".to_string();
        result.status = "monotonic_convergence".to_string();
        result.observed_order = Some(p);
        result.richardson_extrapolated = Some(f_ext);
        result.gci_fine_percent = Some(gci_percent);
        result.interpretation = format!(
            "monotonic convergence with observed order {:.3}; Richardson extrapolated {:.6}; fine-grid GCI {:.3}% (safety factor {:.2})",
            p, f_ext, gci_percent, GCI_SAFETY_FACTOR
        );
        return Ok(result);
    }

    if e21.abs() <= roundoff || e32.abs() <= roundoff {
        result.convergence = "indeterminate".to_string();
        result.status = "indeterminate".to_string();
        result.interpretation =
            "one consecutive difference is within roundoff; add a finer grid or another metric"
                .to_string();
        return Ok(result);
    }

    result.convergence = "oscillatory".to_string();
    result.status = "oscillatory".to_string();
    let fine_change_percent = e32.abs() / f3.abs().max(1e-30) * 100.0;
    result.interpretation = format!(
        "oscillatory changes between levels (last change {:.3}% of the fine value); GCI is not defined, refine further or report the spread",
        fine_change_percent
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(run: &str, nx: u32, ny: u32, nz: u32, value: f64) -> GciLevel {
        GciLevel {
            run_id: run.to_string(),
            case_id: "cavity".to_string(),
            grid: [nx, ny, nz],
            cells: u64::from(nx) * u64::from(ny) * u64::from(nz).max(1),
            value,
        }
    }

    #[test]
    fn second_order_monotonic_sequence() {
        // r = 2 in 2D means 4x cells. f = 1 + 0.04 h^2 with h = 2, 1, 0.5.
        let coarse = level("c", 16, 16, 1, 1.16);
        let medium = level("m", 32, 32, 1, 1.04);
        let fine = level("f", 64, 64, 1, 1.01);
        let r = compute_gci("cd", coarse, medium, fine).unwrap();
        assert_eq!(r.convergence, "monotonic");
        assert!((r.effective_ratio - 2.0).abs() < 1e-9);
        assert!((r.observed_order.unwrap() - 2.0).abs() < 1e-9);
        assert!((r.richardson_extrapolated.unwrap() - 1.0).abs() < 1e-9);
        let expected_gci = 1.25 * 0.03 / (1.01 * 3.0) * 100.0;
        assert!((r.gci_fine_percent.unwrap() - expected_gci).abs() < 1e-9);
    }

    #[test]
    fn oscillatory_sequence_is_not_given_a_gci() {
        let r = compute_gci(
            "cd",
            level("c", 16, 16, 1, 1.0),
            level("m", 32, 32, 1, 1.1),
            level("f", 64, 64, 1, 1.05),
        )
        .unwrap();
        assert_eq!(r.convergence, "oscillatory");
        assert!(r.gci_fine_percent.is_none());
        assert!(r.observed_order.is_none());
    }

    #[test]
    fn roundoff_agreement_is_indeterminate() {
        let r = compute_gci(
            "cd",
            level("c", 16, 16, 1, 1.0),
            level("m", 32, 32, 1, 1.2),
            level("f", 64, 64, 1, 1.2),
        )
        .unwrap();
        assert_eq!(r.status, "indeterminate");
        assert!(r.gci_fine_percent.is_none());
    }

    #[test]
    fn rejects_wrong_grid_order_and_mixed_cases() {
        let c = level("c", 32, 32, 1, 1.0);
        let m = level("m", 16, 16, 1, 1.1);
        let f = level("f", 64, 64, 1, 1.05);
        assert_eq!(compute_gci("cd", c, m, f).unwrap_err(), GciError::GridOrder);
        let mut different = level("f", 64, 64, 1, 1.05);
        different.case_id = "other".to_string();
        assert_eq!(
            compute_gci(
                "cd",
                level("c", 16, 16, 1, 1.0),
                level("m", 32, 32, 1, 1.1),
                different
            )
            .unwrap_err(),
            GciError::CaseMismatch
        );
    }
}
