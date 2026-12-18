//! `gradlint` command-line interface: scheme QC, flip detection, and repair.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};

use gradlint_core::flip::{CandidateScore, Decision, FlipResult};
use gradlint_core::io::output::{Destinations, Plan};
use gradlint_core::io::provenance::InputFile;
use gradlint_core::io::source::Source;
use gradlint_core::pipeline::{self, AuditOptions, RecomputeRequest};
use gradlint_core::report::{self, BvalRecoverySummary, RepairInfo, Report, Status};
use gradlint_core::{DetectTimings, GradientTable, ReadTimings, ShellConfig, VolumeInfo};

mod bids;
mod style;

/// Version string shown by `--version`
#[cfg(feature = "libdeflate")]
const LONG_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (libdeflate)");
#[cfg(not(feature = "libdeflate"))]
const LONG_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Parser)]
#[command(
    name = "gradlint",
    version = LONG_VERSION,
    about = "Gradient-scheme QC and b-vector repair for diffusion MRI"
)]
struct Cli {
    /// Number of worker threads (default: Rayon environment/automatic policy).
    #[arg(long = "nthreads", global = true, value_name = "N")]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect the gradient scheme (shells + angular QC); no image required.
    Inspect(InspectArgs),
    /// Audit a DWI: scheme QC plus b-vector flip detection.
    Audit(AuditArgs),
    /// Recover amplitude-encoded b-values into a corrected bval + unit bvec.
    RecomputeBval(RecomputeArgs),
}

#[derive(Args)]
struct GradientInput {
    /// FSL bvec file (3xN or Nx3).
    #[arg(long, value_name = "FILE")]
    bvec: Option<PathBuf>,
    /// FSL bval file.
    #[arg(long, value_name = "FILE")]
    bval: Option<PathBuf>,
    /// MRtrix .b gradient table (world coordinates), instead of bvec/bval.
    #[arg(long, value_name = "FILE")]
    grad: Option<PathBuf>,
}

#[derive(Args)]
struct SchemeOpts {
    /// Relative b-value tolerance for shell clustering.
    #[arg(long, default_value_t = 0.05, allow_negative_numbers = true)]
    tolerance: f64,
    /// b-values at or below this are treated as b0.
    #[arg(
        long = "b0-threshold",
        default_value_t = 50.0,
        allow_negative_numbers = true
    )]
    b0_threshold: f64,
    /// Working-shell b-value for flip detection (auto-selected if omitted).
    #[arg(long, value_name = "B", allow_negative_numbers = true)]
    shell: Option<f64>,
    /// Coherence step length in voxels (default scales ~4 mm with voxel size).
    #[arg(long, value_name = "VOXELS", allow_negative_numbers = true)]
    step: Option<f64>,
    /// Relative margin required for a FLAG decision (0.02 = 2%).
    #[arg(
        long = "margin-threshold",
        default_value_t = 0.02,
        allow_negative_numbers = true
    )]
    margin_threshold: f64,
    /// Promote severe scheme-quality issues (conditioning, direction count, b0
    /// drift) to WARN; scheme notes are emitted regardless.
    #[arg(long)]
    strict: bool,
    /// Unit-norm tolerance for amplitude-encoded bvec detection.
    #[arg(
        long = "norm-tolerance",
        default_value_t = 0.05,
        allow_negative_numbers = true
    )]
    norm_tolerance: f64,
}

#[derive(Args)]
struct InspectArgs {
    #[command(flatten)]
    input: GradientInput,
    #[command(flatten)]
    opts: SchemeOpts,
    /// Write report.json
    #[arg(long, value_name = "FILE")]
    report: Option<PathBuf>,
}

#[derive(Args)]
struct AuditArgs {
    #[command(flatten)]
    input: GradientInput,
    /// DWI NIfTI; required for flip detection (omit for scheme-only QC).
    #[arg(long, value_name = "FILE")]
    dwi: Option<PathBuf>,
    /// White-matter / brain mask NIfTI.
    #[arg(long, value_name = "FILE")]
    mask: Option<PathBuf>,
    #[command(flatten)]
    opts: SchemeOpts,
    /// Write report.json here.
    #[arg(long, value_name = "FILE")]
    report: Option<PathBuf>,
    /// BIDS dataset root: discover and audit every DWI, writing derivatives.
    #[arg(long, value_name = "DIR")]
    bids: Option<PathBuf>,
    /// Also write dataset_summary.tsv.
    #[arg(long, requires = "bids")]
    tsv: bool,
    /// Print a stage-timing breakdown (decompress/convert/fit/coherence).
    #[arg(long)]
    profile: bool,
    #[command(flatten)]
    write: RepairOptions,
}

#[derive(Args)]
struct RepairOptions {
    /// Corrected bvec output; required for audit repair or dry run.
    #[arg(long = "out-bvec", value_name = "FILE")]
    out_bvec: Option<PathBuf>,
    /// Corrected bval output.
    #[arg(long = "out-bval", value_name = "FILE")]
    out_bval: Option<PathBuf>,
    /// Also write a corrected MRtrix .b table here.
    #[arg(long = "out-grad", value_name = "FILE")]
    out_grad: Option<PathBuf>,
    /// Write a provenance log here.
    #[arg(long, value_name = "FILE")]
    provenance: Option<PathBuf>,
    /// Compute the repair but write nothing.
    #[arg(long = "dry-run")]
    dry_run: bool,
    /// Allow overwriting the requested output files (keeps .bak backups).
    #[arg(long)]
    force: bool,
    /// Authorize writing after verifying volume-to-gradient pairing; otherwise
    /// corrections are withheld with WARN and exit 3.
    #[arg(long = "apply-repair")]
    apply_repair: bool,
    /// Also accept a WARN candidate (requires --apply-repair; verdict stays WARN).
    #[arg(long = "force-repair")]
    force_repair: bool,
}

impl RepairOptions {
    fn request(&self) -> pipeline::RepairRequest {
        pipeline::RepairRequest {
            bvec: self.out_bvec.clone(),
            bval: self.out_bval.clone(),
            mrtrix: self.out_grad.clone(),
            provenance: self.provenance.clone(),
            apply_repair: self.apply_repair,
            force_repair: self.force_repair,
            dry_run: self.dry_run,
            in_place: self.force,
        }
    }
}

#[derive(Args)]
struct RecomputeArgs {
    #[command(flatten)]
    input: GradientInput,
    /// DWI NIfTI header used for cross-format frame conversion (header-only; payload is not read).
    #[arg(long, value_name = "FILE")]
    dwi: Option<PathBuf>,
    /// b-values at or below this are treated as b0.
    #[arg(
        long = "b0-threshold",
        default_value_t = 50.0,
        allow_negative_numbers = true
    )]
    b0_threshold: f64,
    /// Corrected bvec output (default: alongside the input with a .recovered tag).
    #[arg(long = "out-bvec", value_name = "FILE")]
    out_bvec: Option<PathBuf>,
    /// Corrected bval output.
    #[arg(long = "out-bval", value_name = "FILE")]
    out_bval: Option<PathBuf>,
    /// Corrected MRtrix .b output (requires --dwi when converting from FSL inputs).
    #[arg(long = "out-grad", value_name = "FILE")]
    out_grad: Option<PathBuf>,
    /// Write a provenance log here.
    #[arg(long, value_name = "FILE")]
    provenance: Option<PathBuf>,
    /// Compute the recovery but write nothing.
    #[arg(long = "dry-run")]
    dry_run: bool,
    /// Overwrite the input files (a .bak backup is kept).
    #[arg(long)]
    force: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<i32, String> {
    let cli = Cli::parse();
    let execution = gradlint_core::Execution::new(cli.threads).map_err(|e| e.to_string())?;
    execution.run(|| match cli.command {
        Command::Inspect(args) => run_inspect(args),
        Command::Audit(args) => run_audit(args),
        Command::RecomputeBval(args) => run_recompute(args),
    })
}

fn run_inspect(args: InspectArgs) -> Result<i32, String> {
    let source = args.input.source()?;
    let (table, inputs) = source.read().map_err(|e| e.to_string())?;
    let report =
        pipeline::inspect(&table, inputs, options(&args.opts)).map_err(|e| e.to_string())?;
    finish(&report, args.report.as_deref())
}

impl AuditArgs {
    fn destinations(&self) -> Destinations {
        Destinations {
            dwi: self.dwi.clone(),
            mask: self.mask.clone(),
            report: self.report.clone(),
            ..Destinations::default()
        }
    }
}

fn run_audit(args: AuditArgs) -> Result<i32, String> {
    let request = args.write.request();
    request
        .validate(args.dwi.is_some(), args.bids.is_some(), args.profile)
        .map_err(|e| e.to_string())?;
    if let Some(root) = &args.bids {
        if args.profile {
            return Err("--profile is not supported with --bids".to_string());
        }
        if args.input.bvec.is_some()
            || args.input.bval.is_some()
            || args.input.grad.is_some()
            || args.dwi.is_some()
            || args.mask.is_some()
            || args.report.is_some()
        {
            return Err("--bids conflicts with single-run inputs and --report".into());
        }
        return bids::run(root, options(&args.opts), args.opts.step, args.tsv);
    }
    if args.mask.is_some() && args.dwi.is_none() {
        return Err("--mask requires --dwi".into());
    }
    if args.profile && args.dwi.is_none() {
        return Err("--profile requires --dwi".into());
    }
    let source = args.input.source()?;
    let (table, inputs) = source.read().map_err(|e| e.to_string())?;
    let mut opts = options(&args.opts);
    opts.validate_inputs(&table, &inputs)
        .map_err(|e| e.to_string())?;
    eprintln!("gradient table: {} volumes", table.len());
    if args.profile {
        let dwi = args.dwi.as_deref().ok_or("--profile requires --dwi")?;
        return run_audit_profiled(dwi, &table, &args, inputs, opts, source);
    }
    let mut destinations = args.destinations();
    let mut spec = None;
    let (data, info) = match args.dwi.as_deref() {
        Some(path) => {
            let (volume, info) = read_dwi_with_progress(path, &table, opts)?;
            destinations.apply_geometry(&mut opts, &info, source.frame(), args.opts.step);
            spec = request.resolve(gradlint_core::FrameMaps::resolve(source.frame(), &info));
            (Some(volume), Some(info))
        }
        None => (None, None),
    };
    let mask = pipeline::read_optional_mask(args.mask.as_deref(), info.as_ref(), &mut opts)
        .map_err(|e| e.to_string())?;
    let heartbeat = data.as_ref().map(|_| {
        announce_mask(args.mask.as_deref());
        Heartbeat::start("detecting flip: one DTI fit + ranking all 48 conventions")
    });
    let outcome = pipeline::audit_requested_to(
        &table,
        data.as_ref().map(|d| d as &dyn gradlint_core::volume::Dwi),
        mask.as_deref(),
        inputs,
        opts,
        spec.as_ref(),
        &destinations,
    )
    .map_err(|e| e.to_string())?;
    if let Some(hb) = heartbeat {
        hb.done();
    }
    for backup in &outcome.backups {
        println!("backed up {}", backup.display());
    }
    let report = outcome.report;
    print_summary(&report);
    if let Some(path) = &args.report {
        println!("report: {}", path.display());
    }
    Ok(report.exit_code())
}

/// One instrumented audit: read with a decode/convert split, then audit with a
/// fit/coherence split, and print the per-stage breakdown.
fn run_audit_profiled(
    dwi: &Path,
    table: &GradientTable,
    args: &AuditArgs,
    inputs: Vec<InputFile>,
    mut opts: AuditOptions,
    source: Source<'_>,
) -> Result<i32, String> {
    let total = Instant::now();
    eprintln!("DWI: {}", dwi.display());
    let hb = Heartbeat::start("reading DWI volume (instrumented read)");
    let (data, info, read) = pipeline::read_dwi(dwi, table, opts).map_err(|e| e.to_string())?;
    hb.done();
    eprintln!("  {}", describe_volume(&info));
    let mut destinations = args.destinations();
    destinations.apply_geometry(&mut opts, &info, source.frame(), args.opts.step);
    announce_mask(args.mask.as_deref());
    let mask = pipeline::read_optional_mask(args.mask.as_deref(), Some(&info), &mut opts)
        .map_err(|e| e.to_string())?;
    let hb = Heartbeat::start("detecting flip: one DTI fit + ranking all 48 conventions");
    let (mut report, detect) = pipeline::audit_timed(table, &data, mask.as_deref(), inputs, opts)
        .map_err(|e| e.to_string())?;
    hb.done();
    let total = total.elapsed();

    if args.report.is_some() {
        report.image = destinations.image.take();
        destinations
            .emit(&report, Plan::new(&report.inputs))
            .map_err(|e| e.to_string())?;
    }
    print_summary(&report);
    print_profile(&read, &detect, total);
    if let Some(path) = args.report.as_deref() {
        println!("report: {}", path.display());
    }
    Ok(report.exit_code())
}

fn run_recompute(args: RecomputeArgs) -> Result<i32, String> {
    let source = args.input.source()?;
    let dry_run = args.dry_run;
    let shell = ShellConfig {
        b0_threshold: args.b0_threshold,
        tolerance: 0.05,
    };
    let request = RecomputeRequest {
        out_bvec: args.out_bvec,
        out_bval: args.out_bval,
        out_grad: args.out_grad,
        dwi: args.dwi,
        provenance: args.provenance,
        dry_run,
        in_place: args.force,
    };
    let out = pipeline::recompute_from_source(source, shell, request).map_err(|e| e.to_string())?;
    for backup in &out.backups {
        println!("backed up {}", backup.display());
    }
    print_recovery(&out.summary, dry_run);
    Ok(0)
}

fn print_recovery(summary: &BvalRecoverySummary, dry_run: bool) {
    let tag = if dry_run {
        " (dry-run, nothing written)"
    } else {
        ""
    };
    println!(
        "recompute-bval{tag}: b_nominal={:.0}, max |g|={:.4}",
        summary.b_nominal, summary.max_norm
    );
    let fmt = |shells: &[gradlint_core::report::ShellCount]| {
        shells
            .iter()
            .map(|s| format!("b{:.0}×{}", s.nominal_b, s.count))
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!("  shells before: {}", fmt(&summary.before));
    println!("  shells after:  {}", fmt(&summary.after));
    println!(
        "  recovered non-b0 b-values: {:.0}–{:.0}",
        summary.b_min, summary.b_max
    );
    println!("  newly classified b0: {}", summary.new_b0_count);
    for note in &summary.notes {
        println!("  note: {note}");
    }
    for path in &summary.outputs {
        println!("  wrote: {path}");
    }
}

fn finish(report: &Report, report_path: Option<&Path>) -> Result<i32, String> {
    if let Some(path) = report_path {
        report::write(path, report).map_err(|e| e.to_string())?;
    }
    print_summary(report);
    if let Some(path) = report_path {
        println!("report: {}", path.display());
    }
    Ok(report.exit_code())
}

fn options(opts: &SchemeOpts) -> AuditOptions {
    let mut audit = AuditOptions::default();
    audit.flip.shell.tolerance = opts.tolerance;
    audit.flip.shell.b0_threshold = opts.b0_threshold;
    if let Some(step) = opts.step {
        audit.flip.coherence.step = step;
    }
    audit.flip.margin_threshold = opts.margin_threshold;
    audit.working_shell = opts.shell;
    audit.strict = opts.strict;
    audit.norm_tolerance = opts.norm_tolerance;
    audit
}

impl GradientInput {
    fn source(&self) -> Result<Source<'_>, String> {
        Source::resolve(
            self.bvec.as_deref(),
            self.bval.as_deref(),
            self.grad.as_deref(),
        )
        .map_err(|e| e.to_string())
    }
}

/// Stderr "still working" heartbeat for a long stage, so the terminal is never
/// silent.
struct Heartbeat {
    start: Instant,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Heartbeat {
    fn start(label: &str) -> Self {
        eprintln!("{label} ...");
        let start = Instant::now();
        let done = Arc::new(AtomicBool::new(false));
        let color = style::stderr_color();
        let handle = std::io::stderr().is_terminal().then(|| {
            let flag = Arc::clone(&done);
            thread::spawn(move || {
                let frames = ['|', '/', '-', '\\'];
                let mut i = 0usize;
                while !flag.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(250));
                    eprint!(
                        "\r  {} {:.0}s elapsed ",
                        style::paint(&frames[i % 4].to_string(), style::BEST, color),
                        start.elapsed().as_secs_f64()
                    );
                    let _ = std::io::stderr().flush();
                    i += 1;
                }
            })
        });
        Self {
            start,
            done,
            handle,
        }
    }

    fn done(mut self) {
        self.stop();
        let msg = format!("  done in {:.1}s", self.start.elapsed().as_secs_f64());
        eprintln!("{}", style::paint(&msg, style::DIM, style::stderr_color()));
    }

    fn stop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
            eprint!("\r\x1b[K");
            let _ = std::io::stderr().flush();
        }
    }
}

impl Drop for Heartbeat {
    fn drop(&mut self) {
        self.stop();
    }
}

/// One-line geometry summary of a loaded DWI for the progress log.
fn describe_volume(info: &VolumeInfo) -> String {
    let s = &info.shape;
    if s.len() < 3 {
        return format!("invalid DWI shape {s:?}");
    }
    let v = info.voxel_sizes;
    format!(
        "{}×{}×{} grid, {} volumes, {:.2}×{:.2}×{:.2} mm, {:?}",
        s[0],
        s[1],
        s[2],
        info.num_volumes,
        v[0],
        v[1],
        v[2],
        info.handedness()
    )
}

/// Read a DWI with a live heartbeat, then log its geometry.
fn read_dwi_with_progress(
    path: &Path,
    table: &GradientTable,
    opts: AuditOptions,
) -> Result<(gradlint_core::volume::LoadedDwi, VolumeInfo), String> {
    eprintln!("DWI: {}", path.display());
    let hb = Heartbeat::start("reading DWI volume (gzip decompress is the bottleneck)");
    let (volume, info, _) = pipeline::read_dwi(path, table, opts).map_err(|e| e.to_string())?;
    hb.done();
    eprintln!("  {}", describe_volume(&info));
    Ok((volume, info))
}

/// Log where the white-matter mask comes from before flip detection.
fn announce_mask(path: Option<&Path>) {
    match path {
        Some(p) => eprintln!("mask: {}", p.display()),
        None => eprintln!("mask: none supplied — deriving an FA-threshold white-matter proxy"),
    }
}

fn print_summary(report: &Report) {
    let code = match report.status {
        Status::Pass => style::PASS,
        Status::Warn => style::WARN,
        Status::Flag => style::FLAG,
    };
    let status = style::paint(report.status.label(), code, style::stdout_color());
    println!("status: {status}");
    if let Some(shells) = &report.shells {
        let dwi: usize = shells
            .shells
            .iter()
            .filter(|s| !s.is_b0)
            .map(|s| s.count)
            .sum();
        println!(
            "scheme: {} shells, {} b0 + {} DWI volumes",
            shells.shells.len(),
            shells.b0.count,
            dwi
        );
    }
    if let Some(flip) = &report.flip {
        print_flip(
            flip,
            report
                .repair
                .as_ref()
                .is_some_and(|r| !r.outputs.is_empty()),
        );
    } else {
        println!("Scheme only. Gradient orientation was not tested.");
    }
    if let Some(repair) = &report.repair {
        print_repair(repair);
    }
    if let Some(checks) = &report.checks {
        let labels: Vec<_> = checks
            .entries()
            .into_iter()
            .map(|(name, result)| format!("{name}={result}"))
            .collect();
        println!("checks: {}", labels.join(", "));
    }
    for note in &report.notes {
        println!("note: {note}");
    }
}

/// Print the candidate ranking, PASS/WARN/FLAG verdict, and `flag` markers for
/// conventions that beat the current table. `repair_followed` suppresses the repair hint when a repair block follows.
fn print_flip(flip: &FlipResult, repair_followed: bool) {
    println!();
    println!(
        "gradient orientation check: {} candidate conventions, working shell b={:.0}, {} mask voxels",
        flip.ranking.len(),
        flip.working_b,
        flip.n_wm_voxels
    );
    println!(
        "{} usable fits, {} samples for the top candidate, repair threshold {}%",
        flip.evidence.n_usable,
        flip.best.n_samples,
        report::format_percent(
            flip.margin_threshold
                .unwrap_or(gradlint_core::FlipConfig::default().margin_threshold)
        )
    );
    println!("ranked by fiber coherence (current table is +x+y+z)");
    println!("  rank  coherence  vs current  convention  flag");
    for (i, c) in flip.ranking.iter().enumerate() {
        let row = format!(
            "  {:>4}  {:>9.6}  {:>+9.2}%  {:<10}  {}",
            i + 1,
            c.coherence,
            relative_to_current(c.coherence, flip.identity_coherence) * 100.0,
            c.label,
            candidate_flag(i, c, flip)
        );
        println!("{}", row.trim_end());
    }
    print_decision(flip, repair_followed);
}

/// One line summarising the verdict, plus the repair recipe on FLAG.
fn print_decision(flip: &FlipResult, repair_followed: bool) {
    let color = style::stdout_color();
    println!();
    match flip.decision {
        Decision::Pass => println!(
            "decision: {} — no evidence of a signed axis permutation error among tested conventions ({}); {:.2}% ahead of the next convention ({}).",
            style::paint("PASS", style::PASS, color),
            flip.best.label,
            flip.relative_margin * 100.0,
            flip.runner_up.label
        ),
        Decision::Warn if flip.evidence.inconclusive => {
            println!(
                "decision: {} — inconclusive orientation, repair disabled.",
                style::paint("WARN", style::WARN, color)
            );
        }
        Decision::Warn => {
            println!(
                "decision: {} — best convention {} leads the runner-up ({}) by only {:.2}%; too close to call.",
                style::paint("WARN", style::WARN, color),
                flip.best.label,
                flip.runner_up.label,
                flip.relative_margin * 100.0
            );
            if repair_followed {
                println!("  force-repair applied despite the thin margin (--force-repair); verify the result.");
            } else {
                println!("  correction withheld. Review the image and gradient pairing.");
            }
        }
        Decision::Flag => {
            println!(
                "decision: {} — gradient table looks wrong: {} beats the current table by {:.2}%.",
                style::paint("FLAG", style::FLAG, color),
                flip.best.label,
                relative_to_current(flip.best.coherence, flip.identity_coherence) * 100.0
            );
            if let Some(label) = &flip.recommended_label {
                println!("  recommended repair: {} (label {})", axis_remap(label), label);
                if !repair_followed {
                    if flip.evidence.handedness_conflict {
                        println!("  repair disabled (sform and qform disagree on handedness).");
                    } else if flip.evidence.amplitude_blocked {
                        println!("  repair withheld (non-unit gradient norms; resolve b-values before applying orientation repairs).");
                    } else {
                        println!("  verify volume-to-gradient pairing, then run `gradlint audit ... --apply-repair` to write corrected gradients.");
                    }
                }
            }
        }
    }
}

/// The correction block: what was changed and where.
fn print_repair(repair: &RepairInfo) {
    let color = style::stdout_color();
    println!();
    if repair.outputs.is_empty() {
        println!(
            "{}: {} (label {})",
            style::paint("repair (dry-run, nothing written)", style::DIM, color),
            axis_remap(&repair.label),
            repair.label
        );
    } else {
        println!(
            "{}: {} (label {})",
            style::paint("repair applied", style::BEST, color),
            axis_remap(&repair.label),
            repair.label
        );
        println!("  wrote: {}", repair.outputs.join(", "));
    }
}

/// Per-candidate marker: `best`, the current convention, or the WARN/FLAG tag
/// of any convention that outranks the current table.
fn candidate_flag(index: usize, c: &CandidateScore, flip: &FlipResult) -> String {
    let color = style::stdout_color();
    let mut tags: Vec<String> = Vec::new();
    let is_best = index == 0;
    if is_best {
        tags.push(style::paint("best", style::BEST, color));
    }
    if is_identity_convention(c) {
        tags.push(style::paint("current table", style::DIM, color));
    } else if beats_current(c, flip) {
        let code = match flip.decision {
            Decision::Flag => style::FLAG,
            Decision::Warn => style::WARN,
            Decision::Pass => style::DIM,
        };
        tags.push(style::paint(severity_word(flip.decision), code, color));
        if is_best && flip.decision == Decision::Flag {
            tags.push(style::paint("repair", style::BEST, color));
        }
    }
    tags.join(" · ")
}

/// `true` when a candidate scores above the current (identity) convention.
fn beats_current(c: &CandidateScore, flip: &FlipResult) -> bool {
    !is_identity_convention(c) && c.coherence > flip.identity_coherence * (1.0 + 1e-6)
}

fn severity_word(decision: Decision) -> &'static str {
    match decision {
        Decision::Flag => "FLAG",
        Decision::Warn => "WARN",
        Decision::Pass => "",
    }
}

/// Relative coherence gain of a candidate over the current (identity) convention.
fn relative_to_current(coherence: f64, identity_coherence: f64) -> f64 {
    if identity_coherence > 0.0 {
        (coherence - identity_coherence) / identity_coherence
    } else {
        0.0
    }
}

/// Identity or its antipode (`-x-y-z`): both are the current diffusion convention.
fn is_identity_convention(c: &CandidateScore) -> bool {
    const ID: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    c.is_identity || (0..3).all(|i| (0..3).all(|j| c.matrix[i][j] == -ID[i][j]))
}

/// Spell a convention label (`-x+z+y`) as the per-axis remap `x=-x, y=+z, z=+y`.
fn axis_remap(label: &str) -> String {
    let chars: Vec<char> = label.chars().collect();
    let dst = ['x', 'y', 'z'];
    (0..3)
        .map(|k| format!("{}={}{}", dst[k], chars[2 * k], chars[2 * k + 1]))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_profile(read: &ReadTimings, detect: &DetectTimings, total: Duration) {
    let decompress = read.decompress.as_secs_f64();
    let convert = read.convert.as_secs_f64();
    let fit = detect.fit.as_secs_f64();
    let coherence = detect.coherence.as_secs_f64();
    let total = total.as_secs_f64();
    let other = (total - decompress - convert - fit - coherence).max(0.0);
    println!(
        "threads: {}",
        gradlint_core::execution::current_num_threads()
    );
    println!("profile (seconds):");
    println!("  decompress {decompress:8.3}");
    println!("  convert    {convert:8.3}");
    println!("  fit        {fit:8.3}");
    println!("  coherence  {coherence:8.3}");
    println!("  other      {other:8.3}");
    println!("  total      {total:8.3}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_command_is_removed() {
        assert!(Cli::try_parse_from(["gradlint", "repair"]).is_err());
    }

    fn score(label: &str, matrix: [[f64; 3]; 3], coherence: f64) -> CandidateScore {
        CandidateScore {
            label: label.to_string(),
            matrix,
            is_identity: matrix == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            coherence,
            n_samples: 100,
        }
    }

    #[test]
    fn axis_remap_spells_the_label() {
        assert_eq!(axis_remap("+x+y+z"), "x=+x, y=+y, z=+z");
        assert_eq!(axis_remap("-x+z+y"), "x=-x, y=+z, z=+y");
    }

    #[test]
    fn identity_and_its_antipode_are_the_current_convention() {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let neg = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let flip_x = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(is_identity_convention(&score("+x+y+z", id, 0.8)));
        assert!(is_identity_convention(&score("-x-y-z", neg, 0.8)));
        assert!(!is_identity_convention(&score("-x+y+z", flip_x, 0.8)));
    }

    #[test]
    fn flag_marks_a_flip_winner_as_flag_and_repair() {
        let flip_x = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let flip = FlipResult {
            working_b: 1000.0,
            n_wm_voxels: 10,
            evidence: Default::default(),
            mask_mean_fa: 0.4,
            ranking: vec![score("-x+y+z", flip_x, 0.9), score("+x+y+z", id, 0.6)],
            best: score("-x+y+z", flip_x, 0.9),
            runner_up: score("+x+y+z", id, 0.6),
            identity_coherence: 0.6,
            margin: 0.3,
            relative_margin: 0.33,
            margin_threshold: None,
            decision: Decision::Flag,
            recommended_transform: Some(flip_x),
            recommended_label: Some("-x+y+z".to_string()),
        };
        assert_eq!(
            candidate_flag(0, &flip.ranking[0], &flip),
            "best · FLAG · repair"
        );
        assert_eq!(candidate_flag(1, &flip.ranking[1], &flip), "current table");
    }
}
