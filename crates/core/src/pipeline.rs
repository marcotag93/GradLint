//! End-to-end QC pipelines that assemble metrics into a canonical [`Report`].

use std::path::PathBuf;

use crate::volume::{Dwi, LoadedDwi, ReadTimings};

use crate::angular::{analyze, AngularConfig};
use crate::consistency::check_volume_count;
use crate::error::{Error, Result};
use crate::flip::{
    detect_flip, detect_flip_on_shell, detect_flip_on_shell_timed,
    detect_flip_on_shell_timed_with_glyphs, detect_flip_on_shell_with_glyphs, detect_flip_timed,
    detect_flip_timed_with_glyphs, detect_flip_with_glyphs, Decision, DetectTimings, FlipConfig,
    FlipResult, GlyphData,
};
use crate::frame::{default_step, voxel_frame_map, FrameMaps, GradientFrame};
use crate::gradient::GradientTable;
use crate::io::output::{Destinations, Plan, Policy};
use crate::io::provenance::{FrameProvenance, ImageContext, ImageFile, InputFile, Provenance};
use crate::io::source::{RecoveryRoute, Source};
use crate::io::{fsl, mrtrix};
use crate::repair::{apply_transform, Repair};
use crate::report::{BvalRecoverySummary, RepairInfo, Report, SchemeTable, ShellCount, Status};
use crate::report::{Check, WriteOutcome};
use crate::scheme_qc;
use crate::shell::{b0_drift, detect_shells, summarize, B0Drift, Shell, ShellConfig};
use crate::volume::mean_for_volumes;
use crate::volume::VolumeInfo;

/// Coherence-mask mean FA below this is treated as whole-brain-like: the
/// flip-detection margin shrinks, so the report advises supplying a WM mask.
/// Sits between a measured whole-brain mask (~0.26) and the FA proxy (~0.39).
const LOW_MASK_FA: f64 = 0.30;

/// Tuning shared across the QC pipelines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuditOptions {
    pub angular: AngularConfig,
    pub flip: FlipConfig,
    /// Explicit working-shell b-value for flip detection; auto-selected if `None`.
    pub working_shell: Option<f64>,
    /// Promote severe scheme-quality issues to WARN (notes are always emitted).
    pub strict: bool,
    /// Unit-norm tolerance for the amplitude-encoding check.
    pub norm_tolerance: f64,
    pub mask_volumes: usize,
    pub geometry_checked: bool,
    pub handedness_conflict: bool,
}

impl AuditOptions {
    pub(crate) fn validate(self) -> Result<()> {
        self.flip.validate()?;
        if !self.norm_tolerance.is_finite() || self.norm_tolerance < 0.0 {
            return Err(Error::InvalidParameter(
                "norm-tolerance must be finite and non-negative".into(),
            ));
        }
        if self
            .working_shell
            .is_some_and(|b| !b.is_finite() || b <= self.flip.shell.b0_threshold)
        {
            return Err(Error::InvalidParameter(
                "shell must be finite and above b0-threshold".into(),
            ));
        }
        Ok(())
    }

    pub fn validate_inputs(self, table: &GradientTable, inputs: &[InputFile]) -> Result<()> {
        self.validate()?;
        validate_table(table, inputs, self.flip.shell.b0_threshold)
    }
}

fn validate_table(table: &GradientTable, inputs: &[InputFile], threshold: f64) -> Result<()> {
    let vectors = inputs
        .first()
        .map_or("gradient table", |file| file.path.as_str());
    let values = inputs.get(1).map_or(vectors, |file| file.path.as_str());
    table.validate(vectors, values, Some(threshold))
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            angular: AngularConfig::default(),
            flip: FlipConfig::default(),
            working_shell: None,
            strict: false,
            mask_volumes: 0,
            geometry_checked: false,
            handedness_conflict: false,
            norm_tolerance: scheme_qc::DEFAULT_NORM_TOLERANCE,
        }
    }
}

/// Resolve the flip-detection frame map and coherence step from image geometry.
pub fn apply_geometry(
    options: &mut AuditOptions,
    info: &VolumeInfo,
    frame: GradientFrame,
    step: Option<f64>,
) {
    options.geometry_checked = true;
    options.handedness_conflict = info.handedness_conflict;
    options.flip.frame_map = voxel_frame_map(frame, info);
    options.flip.step_axes = None;
    options.flip.coherence.step = step.unwrap_or_else(|| default_step(info));
}

pub fn validate_step_mm(step: Option<f64>, step_mm: Option<f64>) -> Result<()> {
    if let Some(mm) = step_mm {
        if step.is_some() || !mm.is_finite() || mm <= 0.0 {
            return Err(Error::InvalidParameter(
                "step_mm must be finite, positive and mutually exclusive with step".into(),
            ));
        }
    }
    Ok(())
}

impl Destinations {
    pub fn detection_geometry(
        &mut self,
        options: &mut AuditOptions,
        info: &VolumeInfo,
        frame: GradientFrame,
        step: Option<f64>,
        step_mm: Option<f64>,
    ) -> Result<()> {
        validate_step_mm(step, step_mm)?;
        let step_axes = match step_mm {
            Some(mm) => {
                let steps = info.voxel_sizes.map(|size| mm / size);
                for value in steps {
                    crate::coherence::CoherenceConfig { step: value }.validate()?;
                }
                Some((mm, steps))
            }
            None => None,
        };
        self.apply_geometry(options, info, frame, step);
        if let Some((mm, steps)) = step_axes {
            options.flip.step_axes = Some(steps);
            if let Some(image) = &mut self.image {
                image.step_voxels = None;
                image.step_mm = Some(mm);
            }
        }
        Ok(())
    }

    pub fn apply_geometry(
        &mut self,
        options: &mut AuditOptions,
        info: &VolumeInfo,
        frame: GradientFrame,
        step: Option<f64>,
    ) {
        apply_geometry(options, info, frame, step);
        self.image = self
            .dwi
            .as_deref()
            .map(|path| image_context(path, self.mask.as_deref(), info, frame, options));
    }
}

pub(crate) fn image_context(
    dwi: &std::path::Path,
    mask: Option<&std::path::Path>,
    info: &VolumeInfo,
    frame: GradientFrame,
    options: &AuditOptions,
) -> ImageContext {
    use crate::volume::AffineSource;
    ImageContext {
        dwi: ImageFile::new(dwi),
        mask: mask.map(ImageFile::new),
        mask_source: if mask.is_some() {
            "supplied"
        } else {
            "fa_proxy"
        }
        .into(),
        input_format: input_format(frame).into(),
        affine_source: match info.source {
            AffineSource::Sform => "sform",
            AffineSource::Qform => "qform",
        }
        .into(),
        affine_determinant_sign: info.spatial_determinant().signum(),
        affine: info.affine,
        shape: info.shape.clone(),
        voxel_sizes: info.voxel_sizes,
        spatial_unit: "mm".into(),
        step_voxels: Some(options.flip.coherence.step),
        step_mm: None,
        margin_threshold: options.flip.margin_threshold,
        fa_threshold: mask.is_none().then_some(options.flip.fit.fa_threshold),
    }
}

/// Scheme-only QC: shells + angular metrics, no image required.
pub fn inspect(
    table: &GradientTable,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    options.validate_inputs(table, &inputs)?;
    scheme_qc::apply(scheme_report(table, inputs, options)?, options.strict)
}

/// Assemble the scheme metrics without applying scheme-quality gating; the
/// public entry points add the [`scheme_qc`] pass once, at the end.
fn scheme_report(
    table: &GradientTable,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    Ok(Report::new(SchemeTable::from_table(table))
        .with_inputs(inputs)
        .with_shells(summarize(&table.bvals, options.flip.shell))
        .with_angular(analyze(table, options.flip.shell, options.angular)?)
        .with_norm_stats(table.norm_stats(options.flip.shell.b0_threshold, options.norm_tolerance)))
}

pub fn read_optional_mask(
    path: Option<impl AsRef<std::path::Path>>,
    info: Option<&VolumeInfo>,
    options: &mut AuditOptions,
) -> Result<Option<Vec<bool>>> {
    options.mask_volumes = 0;
    let Some(path) = path else {
        return Ok(None);
    };
    let Some(info) = info else {
        return Err(Error::InvalidParameter("--mask requires --dwi".into()));
    };
    let mask = crate::volume::read_grid_mask(path.as_ref(), info)?;
    options.mask_volumes = mask.volumes;
    Ok(Some(mask.values))
}

fn image_notes(mut report: Report, options: AuditOptions) -> Report {
    if options.flip.step_axes.is_some() {
        report = report.with_note("Experimental physical stepping. Margins and decisions are not clinically validated for this metric.");
    }
    if options.handedness_conflict {
        report = report.with_note("sform and qform disagree on handedness: using sform for analysis only, repair disabled");
    }
    if options.mask_volumes > 1 {
        report = report.with_note(format!(
            "4-D mask: using volume 0 of {}",
            options.mask_volumes
        ));
    }
    if let Some(flip) = &mut report.flip {
        flip.evidence.handedness_conflict = options.handedness_conflict;
        if let Some(checks) = &mut report.checks {
            checks.volume_count = Check::Executed(Status::Pass);
            checks.nifti_geometry = if options.handedness_conflict {
                Check::Inconclusive
            } else if options.geometry_checked {
                Check::Executed(Status::Pass)
            } else {
                Check::Unsupported
            };
            checks.discrete_48 = if flip.evidence.inconclusive {
                Check::Inconclusive
            } else {
                Check::Executed(flip.decision)
            };
        }
        if flip.evidence.n_nonfinite > 0 {
            report.notes.push(format!(
                "Excluded {} voxels with non-finite signals or fits from DTI. Drift uses voxels finite across all b0 volumes.",
                flip.evidence.n_nonfinite
            ));
        }
        if flip.evidence.inconclusive {
            report.notes.push(
                "Inconclusive orientation: zero coherence or tied conventions. Repair disabled."
                    .into(),
            );
        }
    }
    note_low_mask_fa(report)
}

/// Full audit: scheme QC plus flip detection and b0 drift when an image is given.
pub fn audit(
    table: &GradientTable,
    data: Option<&ndarray::ArrayD<f32>>,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    audit_image(table, data.map(|d| d as &dyn Dwi), mask, inputs, options)
}

pub(crate) fn audit_image(
    table: &GradientTable,
    data: Option<&dyn Dwi>,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    Ok(withhold_correction(audit_report(
        table, data, mask, inputs, options,
    )?))
}

pub fn audit_with_glyphs(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<(Report, GlyphData)> {
    let (report, glyphs) = audit_report_with_glyphs(table, data, mask, inputs, options)?;
    Ok((withhold_correction(report), glyphs))
}

fn withhold_correction(mut report: Report) -> Report {
    let Some(flip) = &report.flip else {
        return report;
    };
    let reason = if flip.evidence.handedness_conflict {
        WriteOutcome::HandednessConflict
    } else if flip.evidence.amplitude_blocked {
        WriteOutcome::AmplitudeBlocked
    } else if flip.evidence.inconclusive {
        WriteOutcome::InsufficientEvidence
    } else if flip.decision == Decision::Pass {
        WriteOutcome::NotNeeded
    } else {
        WriteOutcome::ConsentRequired
    };
    if let Some(checks) = &mut report.checks {
        checks.repair_write = Check::Executed(reason);
    }
    if flip.decision == Decision::Pass {
        return report;
    }
    if flip.evidence.inconclusive || flip.evidence.handedness_conflict {
        report.with_status(Status::Warn)
    } else if flip.evidence.amplitude_blocked {
        report.with_status(Status::Warn).with_note(
            "repair withheld: non-unit gradient norms must be resolved before \
             applying an orientation repair.",
        )
    } else {
        report.with_status(Status::Warn).with_note(
            "repair withheld: --apply-repair is required to authorize writing; \
             verify volume-to-gradient pairing before applying a global correction.",
        )
    }
}

fn audit_report(
    table: &GradientTable,
    data: Option<&dyn Dwi>,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    options.validate_inputs(table, &inputs)?;
    let mut report = scheme_report(table, inputs, options)?;
    if let Some(data) = data {
        check_dwi_inputs(table, data, mask)?;
        crate::signal::assess(&mut report, data, mask);
        report = report.with_b0_drift(compute_drift(data, table, mask, options.flip.shell)?);
        report = image_notes(
            report.with_flip(run_flip(data, table, mask, options)?),
            options,
        );
    }
    scheme_qc::apply(report, options.strict)
}

fn audit_report_with_glyphs(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<(Report, GlyphData)> {
    options.validate_inputs(table, &inputs)?;
    check_dwi_inputs(table, data, mask)?;
    let mut report = scheme_report(table, inputs, options)?;
    crate::signal::assess(&mut report, data, mask);
    report = report.with_b0_drift(compute_drift(data, table, mask, options.flip.shell)?);
    let (flip, glyphs) = run_flip_with_glyphs(data, table, mask, options)?;
    report = image_notes(report.with_flip(flip), options);
    Ok((scheme_qc::apply(report, options.strict)?, glyphs))
}

/// [`audit`] over an image, returning the flip-stage timing split alongside it.
///
/// One instrumented run: the report is identical to [`audit`]; the extra
/// [`DetectTimings`] separates the single DTI fit from the 48-candidate
/// coherence ranking. Pair with [`crate::volume::read_volume_with_info_timed`]
/// for the read-side decode/convert split.
pub fn audit_timed(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<(Report, DetectTimings)> {
    options.validate_inputs(table, &inputs)?;
    check_dwi_inputs(table, data, mask)?;
    let mut report = scheme_report(table, inputs, options)?;
    crate::signal::assess(&mut report, data, mask);
    report = report.with_b0_drift(compute_drift(data, table, mask, options.flip.shell)?);
    let (flip, timings) = run_flip_timed(data, table, mask, options)?;
    report = image_notes(report.with_flip(flip), options);
    Ok((
        withhold_correction(scheme_qc::apply(report, options.strict)?),
        timings,
    ))
}

pub fn audit_timed_with_glyphs(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<(Report, DetectTimings, GlyphData)> {
    options.validate_inputs(table, &inputs)?;
    check_dwi_inputs(table, data, mask)?;
    let mut report = scheme_report(table, inputs, options)?;
    crate::signal::assess(&mut report, data, mask);
    report = report.with_b0_drift(compute_drift(data, table, mask, options.flip.shell)?);
    let (flip, timings, glyphs) = run_flip_timed_with_glyphs(data, table, mask, options)?;
    report = image_notes(report.with_flip(flip), options);
    Ok((
        withhold_correction(scheme_qc::apply(report, options.strict)?),
        timings,
        glyphs,
    ))
}

/// Flip detection only (requires an image): a lean scheme + flip report.
pub fn detect(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<Report> {
    options.validate_inputs(table, &inputs)?;
    check_dwi_inputs(table, data, mask)?;
    Ok(image_notes(
        Report::new(SchemeTable::from_table(table))
            .with_inputs(inputs)
            .with_flip(run_flip(data, table, mask, options)?),
        options,
    ))
}

pub fn detect_with_glyphs(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
) -> Result<(Report, GlyphData)> {
    options.validate_inputs(table, &inputs)?;
    check_dwi_inputs(table, data, mask)?;
    let (flip, glyphs) = run_flip_with_glyphs(data, table, mask, options)?;
    let report = Report::new(SchemeTable::from_table(table))
        .with_inputs(inputs)
        .with_flip(flip);
    Ok((image_notes(report, options), glyphs))
}

#[derive(Debug, Default)]
pub struct RepairRequest {
    pub bvec: Option<PathBuf>,
    pub bval: Option<PathBuf>,
    pub mrtrix: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
    pub apply_repair: bool,
    pub force_repair: bool,
    pub dry_run: bool,
    pub in_place: bool,
}

impl RepairRequest {
    pub fn validate(&self, has_dwi: bool, bids: bool, profile: bool) -> Result<()> {
        let outputs = self.bvec.is_some()
            || self.bval.is_some()
            || self.mrtrix.is_some()
            || self.provenance.is_some();
        let action = self.apply_repair || self.dry_run;
        let any = action || outputs || self.force_repair || self.in_place;
        let reason = if bids && any {
            Some("repair options are not supported with --bids")
        } else if profile && any {
            Some("repair options are not supported with --profile")
        } else if action && !has_dwi {
            Some("--apply-repair and --dry-run require --dwi")
        } else if action && (self.bvec.is_none() || self.bval.is_none()) {
            Some("--apply-repair and --dry-run require --out-bvec and --out-bval")
        } else if outputs && !action {
            Some("output paths require --apply-repair or --dry-run")
        } else {
            None
        };
        match reason {
            Some(reason) => Err(Error::InvalidRepairRequest(reason.to_string())),
            None => Ok(()),
        }
    }

    pub fn resolve(&self, frame: FrameMaps) -> Option<RepairSpec> {
        if !self.apply_repair && !self.dry_run {
            return None;
        }
        Some(RepairSpec {
            bvec: self.bvec.clone()?,
            bval: self.bval.clone()?,
            mrtrix: self.mrtrix.clone(),
            provenance: self.provenance.clone(),
            dry_run: self.dry_run,
            in_place: self.in_place,
            force_repair: self.force_repair,
            apply_repair: self.apply_repair,
            frame: Some(frame),
        })
    }
}

/// Where a repair writes its corrected tables and provenance.
#[derive(Debug, Clone)]
pub struct RepairSpec {
    pub bvec: PathBuf,
    pub bval: PathBuf,
    pub mrtrix: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
    pub dry_run: bool,
    pub in_place: bool,
    /// Apply the best-candidate remap on a WARN decision too, overriding the
    /// conservative withhold. Never affects PASS or the detection logic.
    pub force_repair: bool,
    /// Explicit consent to write; also required when force_repair is set.
    pub apply_repair: bool,
    /// Affine-derived maps that re-express the corrected table into each output
    /// format's stored frame. `None` writes the input-frame table verbatim to
    /// every format (correct only when output format = input format).
    pub frame: Option<FrameMaps>,
}

/// Result of a repair run: the report plus the corrected table and any backups.
#[derive(Debug, Clone)]
pub struct RepairOutput {
    pub report: Report,
    pub repaired: Option<GradientTable>,
    pub backups: Vec<PathBuf>,
}

/// Audit, then write a flagged repair only with explicit write consent.
///
/// A repair is built only on `Decision::Flag` (WARN/PASS never auto-repair),
/// unless `spec.force_repair` is set, which also applies the best-candidate
/// remap on a WARN decision (PASS and the detection logic are never affected).
/// `apply_repair` authorizes writing. Dry runs need no write consent and exit WARN.
pub fn audit_requested(
    table: &GradientTable,
    data: Option<&ndarray::ArrayD<f32>>,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
    spec: Option<&RepairSpec>,
) -> Result<RepairOutput> {
    audit_requested_to(
        table,
        data.map(|d| d as &dyn Dwi),
        mask,
        inputs,
        options,
        spec,
        &Destinations::default(),
    )
}

pub fn audit_requested_to(
    table: &GradientTable,
    data: Option<&dyn Dwi>,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
    spec: Option<&RepairSpec>,
    destinations: &Destinations,
) -> Result<RepairOutput> {
    reject_experimental_repair(options, spec)?;
    let report = audit_report(table, data, mask, inputs, options)?;
    finish_audit(table, report, options, spec, destinations)
}

pub fn audit_requested_with_glyphs(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
    spec: Option<&RepairSpec>,
) -> Result<(RepairOutput, GlyphData)> {
    audit_requested_with_glyphs_to(
        table,
        data,
        mask,
        inputs,
        options,
        spec,
        &Destinations::default(),
    )
}

pub fn audit_requested_with_glyphs_to(
    table: &GradientTable,
    data: &dyn Dwi,
    mask: Option<&[bool]>,
    inputs: Vec<InputFile>,
    options: AuditOptions,
    spec: Option<&RepairSpec>,
    destinations: &Destinations,
) -> Result<(RepairOutput, GlyphData)> {
    reject_experimental_repair(options, spec)?;
    let (report, glyphs) = audit_report_with_glyphs(table, data, mask, inputs, options)?;
    let output = finish_audit(table, report, options, spec, destinations)?;
    Ok((output, glyphs))
}

fn reject_experimental_repair(options: AuditOptions, spec: Option<&RepairSpec>) -> Result<()> {
    if spec.is_some() && options.flip.step_axes.is_some() {
        return Err(Error::InvalidRepairRequest(
            "repair disabled for experimental physical stepping".into(),
        ));
    }
    Ok(())
}

fn finish_audit(
    table: &GradientTable,
    report: Report,
    options: AuditOptions,
    spec: Option<&RepairSpec>,
    destinations: &Destinations,
) -> Result<RepairOutput> {
    let mut report = report;
    report.image = destinations.image.clone();
    let mut plan = Plan::new(&report.inputs);
    let mut output = match spec {
        Some(spec) => repair_from_report(table, report, &mut plan, options, spec)?,
        None => RepairOutput::passthrough(withhold_correction(report)),
    };
    output.backups = destinations.emit(&output.report, plan)?;
    Ok(output)
}

fn repair_from_report(
    table: &GradientTable,
    mut report: Report,
    plan: &mut Plan,
    options: AuditOptions,
    spec: &RepairSpec,
) -> Result<RepairOutput> {
    if options.flip.step_axes.is_some() {
        return Err(Error::InvalidRepairRequest(
            "repair disabled for experimental physical stepping".into(),
        ));
    }
    if spec.frame.is_some_and(|f| f.divergent) {
        report = note_divergent_frames(report);
    }
    let handedness_conflict =
        options.handedness_conflict || spec.frame.is_some_and(|f| f.handedness_conflict);
    if handedness_conflict {
        if !spec.dry_run && spec.apply_repair {
            return Err(Error::InvalidRepairRequest(
                "sform and qform disagree on handedness: repair disabled".into(),
            ));
        }
        let mut report = withhold_correction(report);
        report.record_write(WriteOutcome::HandednessConflict);
        return Ok(RepairOutput::passthrough(report));
    }
    let Some(flip) = report.flip.clone() else {
        return Ok(RepairOutput::passthrough(report));
    };
    if flip.evidence.amplitude_blocked {
        return Ok(RepairOutput::passthrough(withhold_correction(report)));
    }
    if !spec.apply_repair && !spec.dry_run && flip.decision != Decision::Pass {
        return Ok(RepairOutput::passthrough(withhold_correction(report)));
    }
    let force_warn = spec.force_repair && flip.decision == Decision::Warn;
    let repair = if force_warn {
        Repair::force_from_best(table, &flip)
    } else {
        Repair::from_flip(table, &flip)
    };
    let Some(rep) = repair else {
        report.record_write(if flip.evidence.inconclusive {
            WriteOutcome::InsufficientEvidence
        } else if flip.decision == Decision::Pass {
            WriteOutcome::NotNeeded
        } else if force_warn {
            WriteOutcome::Identity
        } else {
            WriteOutcome::ForceRequired
        });
        return Ok(RepairOutput::passthrough(report));
    };

    if spec.dry_run {
        report.record_write(WriteOutcome::DryRun);
        let info = RepairInfo {
            matrix: rep.matrix,
            label: rep.label.clone(),
            outputs: Vec::new(),
        };
        return Ok(RepairOutput {
            report: report.with_status(Status::Warn).with_repair(info),
            repaired: Some(rep.table),
            backups: Vec::new(),
        });
    }

    report.notes.push(
        "repair authorized explicitly with --apply-repair; GradLint does not verify \
         volume-to-gradient pairing."
            .to_string(),
    );
    if flip.decision == Decision::Warn {
        report.notes.push(format!(
            "repair force-applied on a WARN decision (--force-repair); margin \
             {:.2}% is below the {}% auto-repair threshold — verify the result.",
            flip.relative_margin * 100.0,
            crate::report::format_percent(options.flip.margin_threshold)
        ));
    }
    let outputs = plan.gradients(
        &spec.bvec,
        &spec.bval,
        spec.mrtrix.as_deref(),
        spec.in_place,
        &rep.table,
        spec.frame.as_ref(),
    );

    let info = RepairInfo {
        matrix: rep.matrix,
        label: rep.label.clone(),
        outputs: outputs.clone(),
    };
    report.record_write(if force_warn {
        WriteOutcome::Forced
    } else {
        WriteOutcome::Applied
    });
    let report = report.with_repair(info);
    if let Some(path) = &spec.provenance {
        let prov = repair_provenance(&report, &flip, report.inputs.clone(), outputs, spec);
        plan.add(path, serde_json::to_vec_pretty(&prov)?, Policy::Refresh);
    }
    Ok(RepairOutput {
        report,
        repaired: Some(rep.table),
        backups: Vec::new(),
    })
}

impl RepairOutput {
    fn passthrough(report: Report) -> Self {
        Self {
            report,
            repaired: None,
            backups: Vec::new(),
        }
    }
}

/// Request parameters for `recompute-bval` shared by both front-ends.
#[derive(Debug, Default)]
pub struct RecomputeRequest {
    pub out_bvec: Option<PathBuf>,
    pub out_bval: Option<PathBuf>,
    pub out_grad: Option<PathBuf>,
    pub dwi: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
    pub dry_run: bool,
    pub in_place: bool,
}

/// Where an opt-in `recompute-bval` run writes its recovered tables.
#[derive(Debug, Clone)]
pub struct RecomputeSpec {
    pub route: RecoveryRoute,
    pub provenance: Option<PathBuf>,
    pub dry_run: bool,
    pub in_place: bool,
    pub frame: Option<FrameMaps>,
    pub dwi: Option<PathBuf>,
}

/// Resolve frame maps for `recompute-bval` from a NIfTI header alone (no DWI
/// payload read and no flip detection).
pub fn resolve_recompute_frame(
    dwi: Option<&std::path::Path>,
    frame: GradientFrame,
    table: &GradientTable,
    route: &RecoveryRoute,
) -> Result<Option<FrameMaps>> {
    let Some(path) = dwi else {
        if route.crosses_frame() {
            return Err(Error::InvalidRepairRequest(
                "recompute-bval cannot convert frames without image geometry; \
                 pass --dwi for header-based conversion"
                    .into(),
            ));
        }
        return Ok(None);
    };
    let info = crate::volume::read_header(path)?;
    if info.shape.len() < 3 || info.shape.len() > 4 || info.shape.contains(&0) {
        return Err(Error::InvalidParameter(format!(
            "recompute-bval --dwi must be a non-empty 3-D or 4-D image, got shape {:?}",
            info.shape
        )));
    }
    if info.shape.len() == 4 && info.num_volumes > 1 {
        check_volume_count(table, Some(info.num_volumes))?;
    }
    let maps = FrameMaps::resolve(frame, &info);
    if route.crosses_frame() && maps.handedness_conflict {
        return Err(Error::InvalidRepairRequest(
            "sform and qform disagree on handedness: cross-format conversion disabled".into(),
        ));
    }
    Ok(Some(maps))
}

/// Validate options, read gradients, resolve optional header-only geometry, and
/// run `recompute-bval` through one shared core entry point.
pub fn recompute_from_source(
    source: Source<'_>,
    shell: ShellConfig,
    request: RecomputeRequest,
) -> Result<RecomputeOutput> {
    let route = source.recovery_route(
        request.out_bvec,
        request.out_bval,
        request.out_grad,
        request.dwi.is_some(),
        request.in_place,
    )?;
    shell.validate()?;
    let (table, inputs) = source.read()?;
    validate_table(&table, &inputs, shell.b0_threshold)?;
    let frame = resolve_recompute_frame(request.dwi.as_deref(), source.frame(), &table, &route)?;
    let spec = RecomputeSpec {
        route,
        provenance: request.provenance,
        dry_run: request.dry_run,
        in_place: request.in_place,
        frame,
        dwi: request.dwi,
    };
    recompute_bval(&table, inputs, shell, &spec)
}

/// Result of a `recompute-bval` run: the summary plus the recovered table.
#[derive(Debug, Clone)]
pub struct RecomputeOutput {
    pub summary: BvalRecoverySummary,
    pub table: GradientTable,
    pub backups: Vec<PathBuf>,
}

/// Recover amplitude-encoded b-values into a corrected bval + unit bvec.
///
/// Opt-in only — never reached from `audit`, which keeps the trust-bval
/// contract. Computes `b_i = b_nominal·(|g_i|/max)²`, writes the corrected
/// tables (honoring `dry_run`/`in_place` and header-derived `FrameMaps` for
/// cross-format emission) and an optional provenance log, and returns a
/// before/after shell summary.
pub fn recompute_bval(
    table: &GradientTable,
    inputs: Vec<InputFile>,
    shell: ShellConfig,
    spec: &RecomputeSpec,
) -> Result<RecomputeOutput> {
    shell.validate()?;
    validate_table(table, &inputs, shell.b0_threshold)?;
    let expected_frame = match spec.route {
        RecoveryRoute::FslToFsl(..) | RecoveryRoute::FslToWorld { .. } => GradientFrame::Fsl,
        RecoveryRoute::WorldToWorld(_) | RecoveryRoute::WorldToFsl { .. } => GradientFrame::World,
    };
    if let Some(frame) = spec.frame {
        if frame.input() != expected_frame {
            return Err(Error::InvalidRepairRequest(
                "recompute-bval frame map does not match input gradient format".into(),
            ));
        }
        if spec.route.crosses_frame() && frame.handedness_conflict {
            return Err(Error::InvalidRepairRequest(
                "sform and qform disagree on handedness: cross-format conversion disabled".into(),
            ));
        }
    } else if spec.route.crosses_frame() {
        return Err(Error::InvalidRepairRequest(
            "recompute-bval cannot convert frames without image geometry".into(),
        ));
    }
    let shells = detect_shells(&table.bvals, shell);
    let mut notes = Vec::new();
    if shells.iter().filter(|s| !s.is_b0).count() > 1 {
        let message = "ambiguous multishell input: recompute-bval requires one nominal DWI shell; only --dry-run is allowed";
        if !spec.dry_run {
            return Err(Error::InvalidRepairRequest(message.into()));
        }
        notes.push(message.into());
    }
    let (recovered, b_nominal, max_norm) = table.recover_bvals(shell.b0_threshold)?;
    let stats = table.norm_stats(shell.b0_threshold, scheme_qc::DEFAULT_NORM_TOLERANCE);
    let evidence = if stats.non_unit_count == 0 {
        "Directions are near unit length; norms provide little evidence for amplitude encoding."
    } else if stats.non_unit_fraction > scheme_qc::AMPLITUDE_ENCODING_FRACTION
        && max_norm - stats.norm_min > 1e-3 * max_norm
    {
        "Variable non-unit norms are consistent with amplitude encoding but do not prove it."
    } else {
        "Non-unit norms alone do not establish amplitude encoding."
    };
    notes.push(evidence.into());
    notes.push("Recovery assumes the maximum norm represents the nominal b-value.".into());
    if spec.route.crosses_frame() && spec.frame.is_some_and(|f| f.divergent) {
        notes.push(DIVERGENT_FRAMES_NOTE.into());
    }
    let new_b0_count = table
        .bvals
        .iter()
        .zip(&recovered.bvals)
        .filter(|&(&b, &r)| b > shell.b0_threshold && r <= shell.b0_threshold)
        .count();
    let (b_min, b_max) = nonb0_range(&recovered.bvals, shell.b0_threshold);
    let mut summary = BvalRecoverySummary {
        b_nominal,
        max_norm,
        b_min,
        b_max,
        before: shell_counts(shells),
        after: shell_counts(detect_shells(&recovered.bvals, shell)),
        new_b0_count,
        notes,
        outputs: Vec::new(),
    };
    if spec.dry_run {
        return Ok(RecomputeOutput {
            summary,
            table: recovered,
            backups: Vec::new(),
        });
    }

    let mut plan = Plan::new(&inputs);
    if let Some(dwi) = &spec.dwi {
        plan.protect([dwi.clone()]);
    }
    let (outputs, emitted_fsl, emitted_mrtrix) = match &spec.route {
        RecoveryRoute::FslToFsl(bvec, bval) => (
            plan.gradients(bvec, bval, None, spec.in_place, &recovered, None),
            true,
            false,
        ),
        RecoveryRoute::WorldToWorld(path) => {
            let policy = if spec.in_place {
                Policy::Backup(Some(0))
            } else {
                Policy::Create
            };
            plan.add(path, mrtrix::encode(&recovered), policy);
            (vec![path_str(path)], false, true)
        }
        RecoveryRoute::FslToWorld { fsl, world } => {
            let frame = spec.frame.as_ref();
            match fsl {
                Some((bvec, bval)) => (
                    plan.gradients(bvec, bval, Some(world), spec.in_place, &recovered, frame),
                    true,
                    true,
                ),
                None => {
                    let bytes = mrtrix::encode(&emit_table(&recovered, frame, FrameMaps::to_world));
                    plan.add(world, bytes, Policy::Create);
                    (vec![path_str(world)], false, true)
                }
            }
        }
        RecoveryRoute::WorldToFsl {
            fsl: (bvec, bval),
            world,
        } => (
            plan.gradients(
                bvec,
                bval,
                world.as_deref(),
                spec.in_place,
                &recovered,
                spec.frame.as_ref(),
            ),
            true,
            world.is_some(),
        ),
    };
    summary.outputs = outputs;
    if let Some(path) = &spec.provenance {
        let mut prov = Provenance::new(inputs).with_outputs(summary.outputs.clone());
        prov.notes.push(format!(
            "recompute-bval: b_nominal={b_nominal}, max |g|={max_norm}, newly classified b0={new_b0_count}."
        ));
        prov.notes.extend(summary.notes.iter().cloned());
        if let Some(frame) = &spec.frame {
            prov = prov.with_frame(frame_provenance_for(frame, emitted_fsl, emitted_mrtrix));
        }
        plan.add(path, serde_json::to_vec_pretty(&prov)?, Policy::Refresh);
    }
    let backups = plan.commit()?;
    Ok(RecomputeOutput {
        summary,
        table: recovered,
        backups,
    })
}

fn shell_counts(shells: Vec<Shell>) -> Vec<ShellCount> {
    shells
        .into_iter()
        .map(|s| ShellCount {
            nominal_b: s.nominal_b,
            count: s.count,
        })
        .collect()
}

fn nonb0_range(bvals: &[f64], b0_threshold: f64) -> (f64, f64) {
    let nz: Vec<f64> = bvals
        .iter()
        .copied()
        .filter(|&b| b > b0_threshold)
        .collect();
    if nz.is_empty() {
        (0.0, 0.0)
    } else {
        (
            nz.iter().copied().fold(f64::INFINITY, f64::min),
            nz.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}

fn run_flip(
    data: &dyn Dwi,
    table: &GradientTable,
    mask: Option<&[bool]>,
    options: AuditOptions,
) -> Result<FlipResult> {
    match options.working_shell {
        Some(target) => {
            let shell = pick_shell(table, options.flip.shell, target)?;
            detect_flip_on_shell(data, table, mask, &shell, options.flip)
        }
        None => detect_flip(data, table, mask, options.flip),
    }
}

fn run_flip_timed(
    data: &dyn Dwi,
    table: &GradientTable,
    mask: Option<&[bool]>,
    options: AuditOptions,
) -> Result<(FlipResult, DetectTimings)> {
    match options.working_shell {
        Some(target) => {
            let shell = pick_shell(table, options.flip.shell, target)?;
            detect_flip_on_shell_timed(data, table, mask, &shell, options.flip)
        }
        None => detect_flip_timed(data, table, mask, options.flip),
    }
}

fn run_flip_with_glyphs(
    data: &dyn Dwi,
    table: &GradientTable,
    mask: Option<&[bool]>,
    options: AuditOptions,
) -> Result<(FlipResult, GlyphData)> {
    match options.working_shell {
        Some(target) => {
            let shell = pick_shell(table, options.flip.shell, target)?;
            detect_flip_on_shell_with_glyphs(data, table, mask, &shell, options.flip)
        }
        None => detect_flip_with_glyphs(data, table, mask, options.flip),
    }
}

fn run_flip_timed_with_glyphs(
    data: &dyn Dwi,
    table: &GradientTable,
    mask: Option<&[bool]>,
    options: AuditOptions,
) -> Result<(FlipResult, DetectTimings, GlyphData)> {
    match options.working_shell {
        Some(target) => {
            let shell = pick_shell(table, options.flip.shell, target)?;
            detect_flip_on_shell_timed_with_glyphs(data, table, mask, &shell, options.flip)
        }
        None => detect_flip_timed_with_glyphs(data, table, mask, options.flip),
    }
}

pub fn read_dwi(
    path: impl AsRef<std::path::Path>,
    table: &GradientTable,
    options: AuditOptions,
) -> Result<(LoadedDwi, VolumeInfo, ReadTimings)> {
    load_dwi(path.as_ref(), table, options, true)
}

pub fn read_detection_dwi(
    path: impl AsRef<std::path::Path>,
    table: &GradientTable,
    options: AuditOptions,
) -> Result<(LoadedDwi, VolumeInfo, ReadTimings)> {
    load_dwi(path.as_ref(), table, options, false)
}

fn load_dwi(
    path: &std::path::Path,
    table: &GradientTable,
    options: AuditOptions,
    sample: bool,
) -> Result<(LoadedDwi, VolumeInfo, ReadTimings)> {
    options.validate()?;
    table.validate(
        "gradient table",
        "gradient table",
        Some(options.flip.shell.b0_threshold),
    )?;
    crate::volume::read_selected(path, table, sample, || {
        let config = options.flip.shell;
        let shell = match options.working_shell {
            Some(target) => pick_shell(table, config, target)?,
            None => crate::flip::select_working_shell(table, config).ok_or(Error::NoUsableShell)?,
        };
        let mut indices = table.b0_indices(config.b0_threshold);
        indices.extend(shell.indices);
        Ok(indices)
    })
}

fn pick_shell(table: &GradientTable, config: ShellConfig, target_b: f64) -> Result<Shell> {
    detect_shells(&table.bvals, config)
        .into_iter()
        .filter(|s| !s.is_b0)
        .min_by(|a, b| {
            (a.nominal_b - target_b)
                .abs()
                .total_cmp(&(b.nominal_b - target_b).abs())
        })
        .ok_or(Error::NoUsableShell)
}

fn compute_drift(
    data: &dyn Dwi,
    table: &GradientTable,
    mask: Option<&[bool]>,
    shell: ShellConfig,
) -> Result<B0Drift> {
    let indices = table.b0_indices(shell.b0_threshold);
    let signal = mean_for_volumes(data.array(), &data.slots(&indices)?, mask)?;
    Ok(b0_drift(&indices, &signal))
}

/// Guard the gradient↔volume and mask↔grid invariants at the IO boundary.
///
/// A typed error here replaces the out-of-bounds panic (or, for an oversized
/// mask, the silently misaligned coherence index) that an unchecked mismatch
/// would otherwise trigger inside the per-voxel fit and the b0-drift mean.
fn check_dwi_inputs(table: &GradientTable, data: &dyn Dwi, mask: Option<&[bool]>) -> Result<()> {
    crate::volume::dwi_shape(data.array(), mask)?;
    check_volume_count(table, Some(data.source_count()))
}

fn repair_provenance(
    report: &Report,
    flip: &FlipResult,
    inputs: Vec<InputFile>,
    outputs: Vec<String>,
    spec: &RepairSpec,
) -> Provenance {
    let mut prov = Provenance::new(inputs);
    if let (Some(shells), Some(angular)) = (report.shells.clone(), report.angular.clone()) {
        prov = prov.with_metrics(shells, angular);
    }
    prov = prov.with_flip(flip).with_outputs(outputs);
    if let Some(repair) = &report.repair {
        prov.applied_transform = Some(repair.matrix);
        prov.applied_label = Some(repair.label.clone());
    }
    prov.image = report.image.clone();
    prov.notes = report.notes.clone();
    if let Some(frame) = &spec.frame {
        prov = prov.with_frame(frame_provenance(frame, spec.mrtrix.is_some()));
    }
    prov
}

/// Re-express the corrected (input-frame) table into a target stored frame.
/// Verbatim (no conversion) when no frame maps are available.
fn emit_table(
    table: &GradientTable,
    frame: Option<&FrameMaps>,
    map: impl Fn(&FrameMaps) -> [[f64; 3]; 3],
) -> GradientTable {
    match frame {
        Some(frame) => apply_transform(table, &map(frame)),
        None => table.clone(),
    }
}

fn input_format(frame: GradientFrame) -> &'static str {
    match frame {
        GradientFrame::Fsl => "fsl",
        GradientFrame::World => "mrtrix",
    }
}

fn frame_provenance(frame: &FrameMaps, emitted_mrtrix: bool) -> FrameProvenance {
    frame_provenance_for(frame, true, emitted_mrtrix)
}

fn frame_provenance_for(
    frame: &FrameMaps,
    emitted_fsl: bool,
    emitted_mrtrix: bool,
) -> FrameProvenance {
    FrameProvenance {
        input_format: input_format(frame.input()).into(),
        affine_determinant_sign: frame.determinant_sign,
        rotation: frame.rotation(),
        fsl_voxel_map: frame.fsl_voxel_map(),
        world_voxel_map: frame.world_voxel_map(),
        frames_divergent: frame.divergent,
        emitted_fsl,
        emitted_mrtrix,
    }
}

const DIVERGENT_FRAMES_NOTE: &str =
    "FSL and world frames diverge for this image (positive affine determinant with a \
     multi-axis rotation); confirm the gradient is in the frame you intend before \
     consuming a cross-format output";

/// Advisory when the image's FSL and world frames diverge: a cross-format
/// hand-off can silently corrupt the table. The verdict is unchanged.
fn note_divergent_frames(report: Report) -> Report {
    report.with_note(DIVERGENT_FRAMES_NOTE.to_string())
}

/// Append an advisory note when the coherence mask looks whole-brain (low mean
/// FA), which weakens flip-detection sensitivity. The verdict is unchanged.
fn note_low_mask_fa(report: Report) -> Report {
    match &report.flip {
        Some(flip) if flip.mask_mean_fa < LOW_MASK_FA => {
            let note = format!(
                "coherence mask mean FA {:.2} is low (looks whole-brain) — flip-detection \
                 sensitivity is reduced; supply a WM mask (FA-thresholded) for a wider margin",
                flip.mask_mean_fa
            );
            report.with_note(note)
        }
        _ => report,
    }
}

impl Plan {
    fn gradients(
        &mut self,
        bvec: &std::path::Path,
        bval: &std::path::Path,
        mrtrix: Option<&std::path::Path>,
        force: bool,
        table: &GradientTable,
        frame: Option<&FrameMaps>,
    ) -> Vec<String> {
        let policy = |index| {
            if force {
                Policy::Backup(index)
            } else {
                Policy::Create
            }
        };
        let (vec, val) = fsl::encode(&emit_table(table, frame, FrameMaps::to_fsl));
        let world = frame.is_some_and(|maps| matches!(maps.input(), GradientFrame::World));
        self.add(bvec, vec, policy((!world).then_some(0)));
        self.add(bval, val, policy((!world).then_some(1)));
        let mut outputs = vec![path_str(bvec), path_str(bval)];
        if let Some(path) = mrtrix {
            let bytes = mrtrix::encode(&emit_table(table, frame, FrameMaps::to_world));
            self.add(path, bytes, policy(world.then_some(0)));
            outputs.push(path_str(path));
        }
        outputs
    }
}

fn path_str(path: &std::path::Path) -> String {
    path.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate::all_candidates;
    use crate::coherence::CoherenceConfig;
    use crate::repair::apply_transform;
    use crate::report::Status;
    use nalgebra::{Matrix3, Vector3};
    use ndarray::{Array, ArrayD, IxDyn};
    use tempfile::tempdir;

    mod dwi {
        include!("../../../tests/dwi.rs");
    }

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    }

    fn scheme() -> GradientTable {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let t = 1.0 / 3.0_f64.sqrt();
        let directions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [s, s, 0.0],
            [s, 0.0, s],
            [0.0, s, s],
            [t, t, t],
        ];
        let mut bvals = vec![0.0];
        bvals.extend([1000.0; 7]);
        GradientTable::new(directions, bvals).unwrap()
    }

    fn tensor_for(an: [f64; 3]) -> Matrix3<f64> {
        let mut d = Matrix3::identity() * 0.3e-3;
        for r in 0..3 {
            for col in 0..3 {
                d[(r, col)] += (1.7e-3 - 0.3e-3) * an[r] * an[col];
            }
        }
        d
    }

    // Crossing-fiber phantom: multiple non-parallel tubes. The mix of
    // orientations breaks the per-fiber antipodal degeneracy, so the true
    // convention is uniquely identifiable.
    fn crossing(n: usize, axes: &[[f64; 3]], radius: f64, table: &GradientTable) -> ArrayD<f32> {
        let c = (n as f64 - 1.0) / 2.0;
        let units: Vec<[f64; 3]> = axes.iter().map(|a| unit(*a)).collect();
        let tensors: Vec<Matrix3<f64>> = units.iter().map(|&a| tensor_for(a)).collect();
        let nt = table.len();
        Array::from_shape_fn(IxDyn(&[n, n, n, nt]), |idx| {
            let p = [idx[0] as f64 - c, idx[1] as f64 - c, idx[2] as f64 - c];
            let g = table.directions[idx[3]];
            let gv = Vector3::new(g[0], g[1], g[2]);
            let b = table.bvals[idx[3]];
            let mut sum = 0.0;
            let mut count = 0;
            for (an, d) in units.iter().zip(&tensors) {
                let proj = p[0] * an[0] + p[1] * an[1] + p[2] * an[2];
                let perp = [
                    p[0] - proj * an[0],
                    p[1] - proj * an[1],
                    p[2] - proj * an[2],
                ];
                if (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt() <= radius {
                    sum += (-b * (gv.transpose() * d * gv)[(0, 0)]).exp();
                    count += 1;
                }
            }
            if count == 0 {
                0.0
            } else {
                (1000.0 * sum / count as f64) as f32
            }
        })
        .into_dyn()
    }

    fn phantom(table: &GradientTable) -> ArrayD<f32> {
        crossing(21, &[[3.0, 1.0, 2.0], [1.0, -2.0, 3.0]], 1.5, table)
    }

    fn flip_x(table: &GradientTable) -> GradientTable {
        let m = all_candidates()
            .into_iter()
            .find(|c| c.label == "-x+y+z")
            .unwrap()
            .matrix;
        apply_transform(table, &m)
    }

    fn options() -> AuditOptions {
        AuditOptions {
            flip: FlipConfig {
                coherence: CoherenceConfig { step: 2.0 },
                ..FlipConfig::default()
            },
            ..AuditOptions::default()
        }
    }

    fn flip_case() -> (GradientTable, GradientTable, ArrayD<f32>) {
        let truth = scheme();
        let data = phantom(&truth);
        (truth.clone(), flip_x(&truth), data)
    }

    fn same_table_or_global_antipode(a: &GradientTable, b: &GradientTable) -> bool {
        if a.directions == b.directions {
            return true;
        }
        a.directions.len() == b.directions.len()
            && a.directions.iter().zip(&b.directions).all(|(ga, gb)| {
                ga.iter()
                    .zip(gb)
                    .all(|(&va, &vb)| (va == 0.0 && vb == 0.0) || va == -vb)
            })
    }

    fn flip_with_mask_fa(fa: f64) -> FlipResult {
        use crate::flip::{CandidateScore, Decision};
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let best = CandidateScore {
            label: "+x+y+z".to_string(),
            matrix: id,
            is_identity: true,
            coherence: 0.9,
            n_samples: 10,
        };
        FlipResult {
            working_b: 1000.0,
            n_wm_voxels: 10,
            evidence: Default::default(),
            mask_mean_fa: fa,
            ranking: vec![best.clone()],
            best: best.clone(),
            runner_up: best,
            identity_coherence: 0.9,
            margin: 0.1,
            relative_margin: 0.1,
            margin_threshold: None,
            decision: Decision::Pass,
            recommended_transform: None,
            recommended_label: None,
        }
    }

    #[test]
    fn low_mask_fa_adds_advisory_note() {
        let low = note_low_mask_fa(
            Report::new(SchemeTable::from_table(&scheme())).with_flip(flip_with_mask_fa(0.25)),
        );
        assert!(low.notes.iter().any(|n| n.contains("WM mask")));

        let high = note_low_mask_fa(
            Report::new(SchemeTable::from_table(&scheme())).with_flip(flip_with_mask_fa(0.40)),
        );
        assert!(high.notes.is_empty());
    }

    #[test]
    fn inspect_reports_scheme_without_image() {
        let report = inspect(&scheme(), Vec::new(), AuditOptions::default()).unwrap();
        assert!(report.shells.is_some());
        assert!(report.angular.is_some());
        assert!(report.flip.is_none());
        assert_eq!(report.status, Status::Pass);
        assert_eq!(report.norm_stats.unwrap().non_unit_count, 0);
    }

    fn amplitude_scheme() -> GradientTable {
        // Constant nominal bval; norms encode the true weighting (|g| = √(b/3000)).
        let mut directions = vec![[0.0, 0.0, 0.0]];
        let mut bvals = vec![0.0];
        for (axis, ratio) in [
            (0, 1.0_f64),   // b 3000
            (1, 2.0 / 3.0), // b 2000
            (2, 1.0 / 3.0), // b 1000
            (0, 2.0 / 3.0),
            (1, 1.0 / 3.0),
            (2, 1.0),
        ] {
            let mut d = [0.0; 3];
            d[axis] = ratio.sqrt();
            directions.push(d);
            bvals.push(3000.0);
        }
        GradientTable::new(directions, bvals).unwrap()
    }

    #[test]
    fn inspect_warns_on_amplitude_encoded() {
        let report = inspect(&amplitude_scheme(), Vec::new(), AuditOptions::default()).unwrap();
        assert_eq!(report.status, Status::Warn);
        assert!(report.norm_stats.unwrap().non_unit_fraction > 0.5);
        assert!(report.notes.iter().any(|n| n.contains("amplitude-encoded")));
    }

    #[test]
    fn inspect_strict_hard_errors_on_amplitude_encoded() {
        let opts = AuditOptions {
            strict: true,
            ..AuditOptions::default()
        };
        let err = inspect(&amplitude_scheme(), Vec::new(), opts).unwrap_err();
        assert!(matches!(err, crate::error::Error::AmplitudeEncoded(_)));
    }

    #[test]
    fn recompute_bval_recovers_and_reaudits_clean() {
        let dir = tempdir().unwrap();
        let bvec = dir.path().join("rec.bvec");
        let bval = dir.path().join("rec.bval");
        let spec = RecomputeSpec {
            route: RecoveryRoute::FslToFsl(bvec.clone(), bval.clone()),
            provenance: None,
            dry_run: false,
            in_place: false,
            frame: None,
            dwi: None,
        };
        let out = recompute_bval(
            &amplitude_scheme(),
            Vec::new(),
            ShellConfig::default(),
            &spec,
        )
        .unwrap();
        let after: Vec<f64> = out.summary.after.iter().map(|s| s.nominal_b).collect();
        assert_eq!(after, vec![0.0, 1000.0, 2000.0, 3000.0]);

        let report = inspect(&out.table, Vec::new(), AuditOptions::default()).unwrap();
        assert_eq!(report.status, Status::Pass);
        assert_eq!(report.norm_stats.unwrap().non_unit_count, 0);
    }

    #[test]
    fn recompute_bval_uniform_scaled_rounding_is_not_variable_norms() {
        let table = GradientTable::new(
            vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.353553, 0.353553, 0.0],
                [0.0, 0.5, 0.0],
            ],
            vec![0.0, 1000.0, 1000.0, 1000.0],
        )
        .unwrap();
        let spec = RecomputeSpec {
            route: RecoveryRoute::FslToFsl(PathBuf::from("a.bvec"), PathBuf::from("a.bval")),
            provenance: None,
            dry_run: true,
            in_place: false,
            frame: None,
            dwi: None,
        };
        let out = recompute_bval(&table, Vec::new(), ShellConfig::default(), &spec).unwrap();
        assert!(out
            .summary
            .notes
            .iter()
            .any(|n| n.contains("Non-unit norms alone")));
        assert!(!out
            .summary
            .notes
            .iter()
            .any(|n| n.contains("Variable non-unit norms")));
    }

    #[test]
    fn audit_consistent_table_passes() {
        let table = scheme();
        let data = phantom(&table);
        let report = audit(&table, Some(&data), None, Vec::new(), options()).unwrap();
        assert_eq!(report.status, Status::Pass);
        assert!(report.b0_drift.is_some());
    }

    #[test]
    fn audit_rejects_volume_count_mismatch() {
        let table = scheme();
        let data = phantom(&table);
        let short = GradientTable::new(
            table.directions[..table.len() - 1].to_vec(),
            table.bvals[..table.len() - 1].to_vec(),
        )
        .unwrap();
        let err = audit(&short, Some(&data), None, Vec::new(), options()).unwrap_err();
        assert!(matches!(err, Error::VolumeCountMismatch { .. }));
    }

    #[test]
    fn audit_rejects_mismatched_mask() {
        let table = scheme();
        let data = phantom(&table);
        let mask = vec![true; 10];
        let err = audit(&table, Some(&data), Some(&mask), Vec::new(), options()).unwrap_err();
        assert!(matches!(err, Error::MaskShapeMismatch { .. }));
    }

    #[test]
    fn audit_without_image_skips_flip() {
        let report = audit(&scheme(), None, None, Vec::new(), options()).unwrap();
        assert!(report.flip.is_none());
        assert!(report.b0_drift.is_none());
    }

    #[test]
    fn repair_requires_explicit_write_consent() {
        let (_truth, corrupted, data) = flip_case();
        let dir = tempdir().unwrap();
        let spec = RepairSpec {
            bvec: dir.path().join("out.bvec"),
            bval: dir.path().join("out.bval"),
            mrtrix: Some(dir.path().join("out.b")),
            provenance: Some(dir.path().join("prov.json")),
            dry_run: false,
            in_place: true,
            force_repair: true,
            apply_repair: false,
            frame: None,
        };
        std::fs::write(&spec.bvec, "original").unwrap();
        let out = audit_requested(
            &corrupted,
            Some(&data),
            None,
            Vec::new(),
            options(),
            Some(&spec),
        )
        .unwrap();
        assert_eq!(out.report.status, Status::Warn);
        assert_eq!(out.report.flip.as_ref().unwrap().decision, Decision::Flag);
        assert_eq!(out.report.exit_code(), 3);
        assert!(out.report.repair.is_none());
        assert!(out.repaired.is_none());
        assert!(out.backups.is_empty());
        assert_eq!(std::fs::read_to_string(&spec.bvec).unwrap(), "original");
        assert!(!spec.bval.exists());
        assert!(!spec.mrtrix.as_ref().unwrap().exists());
        assert!(!spec.provenance.as_ref().unwrap().exists());
    }

    #[test]
    fn repair_dry_run_flags_without_writing() {
        let (_truth, corrupted, data) = flip_case();
        let dir = tempdir().unwrap();
        let spec = RepairSpec {
            bvec: dir.path().join("out.bvec"),
            bval: dir.path().join("out.bval"),
            mrtrix: None,
            provenance: None,
            dry_run: true,
            in_place: false,
            force_repair: false,
            apply_repair: true,
            frame: None,
        };
        let out = audit_requested(
            &corrupted,
            Some(&data),
            None,
            Vec::new(),
            options(),
            Some(&spec),
        )
        .unwrap();
        assert_eq!(out.report.status, Status::Warn);
        assert_eq!(out.report.exit_code(), 3);
        assert!(out.report.repair.is_some());
        assert!(out.repaired.is_some());
        assert!(!spec.bvec.exists());
    }

    #[test]
    fn repair_writes_corrected_table() {
        let (truth, corrupted, data) = flip_case();
        let dir = tempdir().unwrap();
        let spec = RepairSpec {
            bvec: dir.path().join("out.bvec"),
            bval: dir.path().join("out.bval"),
            mrtrix: Some(dir.path().join("out.b")),
            provenance: Some(dir.path().join("prov.json")),
            dry_run: false,
            in_place: false,
            force_repair: false,
            apply_repair: true,
            frame: None,
        };
        let out = audit_requested(
            &corrupted,
            Some(&data),
            None,
            Vec::new(),
            options(),
            Some(&spec),
        )
        .unwrap();
        assert!(spec.bvec.exists() && spec.bval.exists());
        assert!(spec.mrtrix.unwrap().exists());
        assert!(spec.provenance.unwrap().exists());
        let info = out.report.repair.unwrap();
        assert_eq!(info.outputs.len(), 3);
        let repaired = out.repaired.unwrap();
        assert!(same_table_or_global_antipode(&repaired, &truth));
    }

    fn transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut t = [[0.0; 3]; 3];
        for (i, row) in m.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                t[j][i] = v;
            }
        }
        t
    }

    fn same_convention(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> bool {
        let neg = (0..3).all(|i| (0..3).all(|j| a[i][j] == -b[i][j]));
        a == b || neg
    }

    // Frame handedness drives the correction: with the affine's voxel-frame map
    // applied, a correct table PASSes and a genuine flip recovers the right
    // convention on both radiological (F = I) and neurological (F = x-flip)
    // storage. The acquisition's true voxel-frame gradient is `F·g`; the stored
    // table is `C0·g`, so the best candidate must recover `C0⁻¹`.
    #[test]
    fn frame_correction_handles_both_handedness() {
        let truth = scheme();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let xflip = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let swap_xy = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

        // (frame map F, corruption C0, expected identity best).
        let cases = [
            (id, id, true),        // radiological, correct
            (xflip, id, true),     // neurological, correct
            (id, swap_xy, false),  // radiological, corrupted
            (xflip, xflip, false), // neurological, corrupted
        ];
        for (f, c0, expect_identity) in cases {
            let data = phantom(&apply_transform(&truth, &f));
            let stored = apply_transform(&truth, &c0);
            let config = FlipConfig {
                coherence: CoherenceConfig { step: 2.0 },
                frame_map: f,
                ..FlipConfig::default()
            };
            let result = detect_flip(&data, &stored, None, config).unwrap();
            assert!(
                same_convention(&result.best.matrix, &transpose(&c0)),
                "best={} did not recover the convention",
                result.best.label
            );
            assert_eq!(
                same_convention(&result.best.matrix, &id),
                expect_identity,
                "best={}",
                result.best.label
            );
        }
    }

    fn affine(diag: [f64; 3]) -> VolumeInfo {
        VolumeInfo {
            shape: vec![2, 2, 2, 1],
            voxel_sizes: [diag[0].abs(), diag[1].abs(), diag[2].abs()],
            affine: [
                [diag[0], 0.0, 0.0, 0.0],
                [0.0, diag[1], 0.0, 0.0],
                [0.0, 0.0, diag[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            num_volumes: 1,
            source: crate::volume::AffineSource::Sform,
            handedness_conflict: false,
        }
    }

    // Cross-format emit re-expresses the corrected table; same-format is verbatim.
    #[test]
    fn emit_table_converts_between_frames() {
        let neuro = affine([2.0, 2.0, 2.0]); // det > 0: FSL bvec is x-flipped from world
        let table = scheme();
        let xflip = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        let from_fsl = FrameMaps::resolve(GradientFrame::Fsl, &neuro);
        assert_eq!(
            emit_table(&table, Some(&from_fsl), FrameMaps::to_fsl).directions,
            table.directions
        );
        assert_eq!(
            emit_table(&table, Some(&from_fsl), FrameMaps::to_world).directions,
            apply_transform(&table, &xflip).directions
        );

        let from_world = FrameMaps::resolve(GradientFrame::World, &neuro);
        assert_eq!(
            emit_table(&table, Some(&from_world), FrameMaps::to_world).directions,
            table.directions
        );
        assert_eq!(
            emit_table(&table, Some(&from_world), FrameMaps::to_fsl).directions,
            apply_transform(&table, &xflip).directions
        );

        // No frame maps: verbatim (legacy same-format behaviour).
        assert_eq!(
            emit_table(&table, None, FrameMaps::to_world).directions,
            table.directions
        );
    }

    #[test]
    fn repair_notes_divergent_frames() {
        let (_truth, corrupted, data) = flip_case();
        let dir = tempdir().unwrap();
        let spec = RepairSpec {
            bvec: dir.path().join("o.bvec"),
            bval: dir.path().join("o.bval"),
            mrtrix: None,
            provenance: None,
            dry_run: true,
            in_place: false,
            force_repair: false,
            apply_repair: true,
            frame: Some(FrameMaps::resolve(
                GradientFrame::Fsl,
                &affine([-2.0, -2.0, 2.0]), // divergent: det > 0, two negated axes
            )),
        };
        let out = audit_requested(
            &corrupted,
            Some(&data),
            None,
            Vec::new(),
            options(),
            Some(&spec),
        )
        .unwrap();
        assert!(out.report.notes.iter().any(|n| n.contains("diverge")));
    }
}
