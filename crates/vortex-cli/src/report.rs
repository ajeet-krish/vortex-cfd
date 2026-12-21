//! Deterministic Markdown and self-contained HTML report rendering.

use std::fs;
use std::path::{Path, PathBuf};

use vortex_ir::grid::format_bytes;

use crate::contract::{
    atomic_write, compact_json, json_output, CliError, ResultDocument, EXIT_OK,
};
use crate::{find_run_dir, png_plot, read_result_file};

pub fn render_report(doc: &ResultDocument) -> String {
    let mut out = String::new();
    out.push_str("# vortex-cfd run report\n\n");
    out.push_str(&format!("- Run: {}\n", doc.summary.job_id));
    out.push_str(&format!("- Case: {}\n", doc.summary.case_id));
    out.push_str(&format!(
        "- Execution: {} (status {}, exit {})\n",
        doc.execution_outcome, doc.summary.status, doc.summary.exit_code
    ));
    out.push_str(&format!("- Backend: {}\n", doc.summary.backend));
    out.push_str(&format!(
        "- Verification verdict: {}\n",
        doc.verification.verdict
    ));
    out.push_str(&format!(
        "- Steps: {} / {}\n",
        doc.summary.steps_completed, doc.summary.steps_requested
    ));
    out.push_str(&format!(
        "- Residual: {:.6}, Cd: {:.6}, Cl: {:.6}\n",
        doc.summary.residual, doc.summary.cd, doc.summary.cl
    ));
    out.push_str(&format!(
        "- Elapsed: {} ms ({:.1} steps/s), peak RSS: {}\n\n",
        doc.summary.elapsed_ms,
        doc.summary.steps_per_sec,
        doc.peak_rss_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unknown".to_string())
    ));
    out.push_str("## Verification checks\n\n");
    out.push_str("| code | name | value | threshold | passed | detail |\n");
    out.push_str("| :--- | :--- | ---: | ---: | :--- | :--- |\n");
    for c in &doc.verification.checks {
        out.push_str(&format!(
            "| {} | {} | {:.6} | {:.6} | {} | {} |\n",
            c.code, c.name, c.value, c.threshold, c.passed, c.detail
        ));
    }
    out.push_str(&format!("\nCriterion: {}\n\n", doc.verification.criterion));
    if let Some(c) = &doc.confidence {
        out.push_str("## Confidence\n\n");
        out.push_str(&format!("- Verdict: {}\n", c.verdict));
        out.push_str(&format!(
            "- Limiting checks: {}\n",
            if c.limiting_checks.is_empty() {
                "none".to_string()
            } else {
                c.limiting_checks.join(", ")
            }
        ));
        out.push_str(&format!(
            "- Unresolved warnings: {}\n",
            if c.unresolved_warnings.is_empty() {
                "none".to_string()
            } else {
                c.unresolved_warnings.join(", ")
            }
        ));
        out.push_str(&format!("- Grid convergence: {}\n", c.grid_convergence));
        out.push_str(&format!("- Benchmark status: {}\n", c.benchmark_status));
        out.push_str(&format!("- Envelope status: {}\n", c.envelope_status));
        out.push_str(&format!("- Model limits: {}\n", c.model_limits));
        out.push_str(&format!(
            "- Recorded overrides: {}\n\n",
            if c.recorded_overrides.is_empty() {
                "none".to_string()
            } else {
                c.recorded_overrides.join(", ")
            }
        ));
    }
    out.push_str("## Diagnostics\n\n");
    if doc.diagnostics.is_empty() {
        out.push_str("None.\n\n");
    } else {
        for d in &doc.diagnostics {
            out.push_str(&format!("- {} ({}) {}\n", d.code, d.severity, d.message));
            for a in &d.suggested_actions {
                out.push_str(&format!("  - {}: {}\n", a.action, a.rationale));
            }
        }
        out.push('\n');
    }
    if let Some(c) = &doc.conventions {
        out.push_str("## Conventions\n\n");
        out.push_str(&format!(
            "- Dimension: {}, units: {}\n",
            c.dimension, c.units
        ));
        out.push_str(&format!("- Model: {}\n", c.model));
        out.push_str(&format!(
            "- Grid: {}x{}x{}, Reynolds: {}, u_ref_lattice: {:.6}\n",
            c.grid[0], c.grid[1], c.grid[2], c.reynolds, c.u_ref_lattice
        ));
        out.push_str(&format!("- Cd: {}\n", c.cd_definition));
        out.push_str(&format!("- Cl: {}\n", c.cl_definition));
        out.push_str(&format!("- Force sign: {}\n", c.force_sign));
        for note in &c.notes {
            out.push_str(&format!("- {}\n", note));
        }
        out.push('\n');
    }
    out.push_str("## Envelope\n\n");
    out.push_str(&format!(
        "- Analysis: {}, status: {}\n",
        doc.envelope.analysis, doc.envelope.status
    ));
    out.push_str(&format!("- Limits: {}\n", doc.envelope.limits));
    out.push_str(&format!("- Reason: {}\n", doc.envelope.reason));
    out.push_str(&format!(
        "- Override allowed: {}, used: {}\n\n",
        doc.envelope.override_allowed, doc.envelope.override_used
    ));
    out.push_str("## Deliverables\n\n");
    if doc.deliverables.is_empty() {
        out.push_str("None recorded.\n\n");
    } else {
        out.push_str("| name | status | reason | artifact |\n");
        out.push_str("| :--- | :--- | :--- | :--- |\n");
        for d in &doc.deliverables {
            out.push_str(&format!(
                "| {} | {} | {} | {} |\n",
                d.name,
                d.status,
                d.reason,
                d.artifact.clone().unwrap_or_default()
            ));
        }
        out.push('\n');
    }
    if let Some(p) = &doc.provenance {
        out.push_str("## Provenance\n\n");
        out.push_str(&format!("- CLI version: {}\n", p.cli_version));
        out.push_str(&format!("- Schema version: {}\n", p.schema_version));
        out.push_str(&format!(
            "- Source revision: {}\n",
            p.source_revision
                .clone()
                .unwrap_or_else(|| "unknown".to_string())
        ));
        out.push_str(&format!("- Case hash: {}\n", p.case_hash));
        out.push_str(&format!("- Job hash: {}\n", p.job_hash));
        if let Some(a) = &p.approval {
            out.push_str(&format!(
                "- Approval: {} ({}), approved at {}\n",
                a.plan_hash, a.approval_method, a.approved_at_unix
            ));
        }
        out.push_str(&format!(
            "- Started: {}, finished: {}, elapsed: {} ms\n\n",
            p.started_unix, p.finished_unix, p.elapsed_ms
        ));
    }
    out.push_str("## Artifacts\n\n");
    for o in &doc.outputs {
        out.push_str(&format!("- {}\n", o));
    }
    out.push_str("\nGenerated deterministically from result.json by vortex report.\n");
    out
}

pub fn render_report_html(doc: &ResultDocument, run_dir: &Path) -> String {
    let mut html = String::new();
    html.push_str("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">");
    html.push_str(&format!(
        "<title>vortex-cfd Report: {}</title>",
        doc.summary.job_id
    ));
    html.push_str("<style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1b263b;line-height:1.5}h1,h2{color:#0d1b2a;border-bottom:1px solid #e0e6ed;padding-bottom:.3rem}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #d0d7de;padding:.45rem .65rem;text-align:left;font-size:.9rem}th{background:#f6f8fa}.pass{color:#1a7f37;font-weight:600}.fail{color:#cf222e;font-weight:600}img{max-width:100%;border:1px solid #d0d7de;border-radius:4px;margin:.5rem 0}</style></head><body>");
    html.push_str(&format!(
        "<h1>Simulation Report: {}</h1>",
        doc.summary.job_id
    ));
    html.push_str(&format!(
        "<p><strong>Case:</strong> {} | <strong>Backend:</strong> {} | <strong>Status:</strong> {} (exit {}) | <strong>Verdict:</strong> {}</p>",
        doc.summary.case_id, doc.summary.backend, doc.summary.status, doc.summary.exit_code, doc.verification.verdict
    ));
    html.push_str("<h2>Verification Checks</h2><table><tr><th>Code</th><th>Result</th><th>Value</th><th>Threshold</th><th>Detail</th></tr>");
    for c in &doc.verification.checks {
        let cls = if c.passed { "pass" } else { "fail" };
        let lbl = if c.passed { "PASS" } else { "FAIL" };
        html.push_str(&format!(
            "<tr><td>{}</td><td class=\"{cls}\">{lbl}</td><td>{:.4e}</td><td>{:.4e}</td><td>{}</td></tr>",
            c.code, c.value, c.threshold, c.detail
        ));
    }
    html.push_str("</table>");
    if !doc.acceptance_results.is_empty() {
        html.push_str("<h2>Acceptance Criteria</h2><table><tr><th>Metric</th><th>Op</th><th>Status</th><th>Actual</th><th>Margin</th><th>Detail</th></tr>");
        for a in &doc.acceptance_results {
            let cls = if a.status == "pass" { "pass" } else { "fail" };
            html.push_str(&format!(
                "<tr><td>{}</td><td>{}</td><td class=\"{cls}\">{}</td><td>{:?}</td><td>{:?}</td><td>{}</td></tr>",
                a.metric, a.op, a.status, a.actual, a.margin, a.detail
            ));
        }
        html.push_str("</table>");
    }
    if let Some(rd) = &doc.rans_diagnostics {
        html.push_str("<h2>RANS Diagnostics</h2><pre>");
        html.push_str(&serde_json::to_string_pretty(rd).unwrap_or_default());
        html.push_str("</pre>");
    }
    html.push_str("<h2>Plots</h2>");
    for plot in &doc.plots {
        if plot.status == "ok" && plot.path.ends_with(".png") {
            if let Ok(bytes) = fs::read(run_dir.join(&plot.path)) {
                let b64 = png_plot::base64_encode(&bytes);
                html.push_str(&format!(
                    "<h3>{}</h3><img src=\"data:image/png;base64,{}\" alt=\"{}\">",
                    plot.name, b64, plot.name
                ));
            }
        }
    }
    let wall_png_path = run_dir.join("plots/wall_profile.png");
    if wall_png_path.exists() {
        if let Ok(bytes) = fs::read(&wall_png_path) {
            let b64 = png_plot::base64_encode(&bytes);
            html.push_str(&format!(
                "<h3>wall_profile</h3><img src=\"data:image/png;base64,{}\" alt=\"wall_profile\">",
                b64
            ));
        }
    }
    html.push_str("</body></html>\n");
    html
}

pub fn cmd_report(target: &str, out: Option<PathBuf>, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let dir = find_run_dir(target)?;
    let result_path = dir.join("result.json");
    if !result_path.exists() {
        return Err(CliError::invalid_with(
            "result_not_found",
            format!("no finished result.json in {}", dir.display()),
            Some("target"),
            Some("wait for the run to finish with vortex show, then run report".to_string()),
        ));
    }
    let doc = read_result_file(&result_path)?;
    let markdown = render_report(&doc);
    let html = render_report_html(&doc, &dir);
    let default_path = dir.join("report.md");
    atomic_write(&default_path, markdown.as_bytes())?;
    let default_html_path = dir.join("report.html");
    atomic_write(&default_html_path, html.as_bytes())?;
    let report_path = match out {
        Some(path) => {
            let target_path = if path.is_dir() {
                let _ = atomic_write(&path.join("report.html"), html.as_bytes());
                path.join("report.md")
            } else {
                if let Some(parent) = path.parent() {
                    let _ = atomic_write(&parent.join("report.html"), html.as_bytes());
                }
                path
            };
            atomic_write(&target_path, markdown.as_bytes())?;
            target_path
        }
        None => default_path,
    };
    let payload = serde_json::json!({
        "schema_version": "2",
        "run_id": doc.summary.job_id,
        "report_path": report_path.display().to_string(),
        "report_html_path": default_html_path.display().to_string(),
        "bytes": markdown.len(),
        "html_bytes": html.len(),
        "verification_verdict": doc.verification.verdict,
        "execution_outcome": doc.execution_outcome,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "report {} ({} bytes) verdict {}",
            report_path.display(),
            markdown.len(),
            doc.verification.verdict
        );
    }
    Ok(EXIT_OK)
}
