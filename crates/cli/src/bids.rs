//! BIDS dataset mode (reference binary): drive [`gradlint_core::bids_batch`],
//! stream the per-run verdicts and summary path, and return the coverage-aware exit code.

use std::path::Path;

use gradlint_core::bids_batch;
use gradlint_core::pipeline::AuditOptions;

/// Audit every DWI under a BIDS root, printing each verdict as it lands.
pub fn run(
    root: &Path,
    options: AuditOptions,
    step: Option<f64>,
    tsv: bool,
) -> Result<i32, String> {
    let outcome = bids_batch::run_with_tsv(root, options, step, tsv)?;
    for item in &outcome.items {
        println!("{}: {}", item.name, item.status.label());
    }
    println!("summary: {}", outcome.summary_path.display());
    if outcome.exit_code == 1 {
        eprintln!("error: no evaluable DWI runs");
    } else if outcome.summary["complete"] == false {
        eprintln!("warning: incomplete BIDS coverage");
    }
    Ok(outcome.exit_code)
}
