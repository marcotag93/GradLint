//! Python bindings for gradlint.
//!
//! Each entry point runs a core pipeline and returns the canonical `report.json`
//! as a string; the Python layer parses it into typed dataclasses.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use gradlint_core::io::output::{Destinations, Plan};
use gradlint_core::io::source::Source;
use gradlint_core::pipeline::{self, AuditOptions, RecomputeRequest};
use gradlint_core::{bids_batch, GlyphData, Report, ShellConfig, VolumeInfo};

#[pyfunction]
fn version() -> &'static str {
    gradlint_core::version()
}

#[pyfunction]
fn build_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    if cfg!(feature = "libdeflate") {
        features.push("libdeflate");
    }
    features
}

#[pyfunction]
#[pyo3(signature = (bvec=None, bval=None, grad=None, tolerance=0.05, b0_threshold=50.0, shell=None, strict=false, norm_tolerance=0.05, threads=None, report_path=None, figures=None))]
#[allow(clippy::too_many_arguments)]
fn inspect(
    py: Python<'_>,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    report_path: Option<String>,
    figures: Option<String>,
) -> PyResult<String> {
    py.allow_threads(move || -> gradlint_core::Result<_> {
        let execution = gradlint_core::Execution::new(threads)?;
        let source = source(&bvec, &bval, &grad)?;
        let destinations = destinations(None, None, report_path, figures);
        let (table, inputs) = source.read()?;
        let report = execution.run(|| {
            pipeline::inspect(
                &table,
                inputs,
                options(
                    tolerance,
                    b0_threshold,
                    shell,
                    None,
                    0.02,
                    strict,
                    norm_tolerance,
                ),
            )
        })?;
        emit(report, destinations)
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (bvec=None, bval=None, grad=None, dwi=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, strict=false, norm_tolerance=0.05, threads=None, apply_repair=false, force_repair=false, dry_run=false, in_place=false, out_bvec=None, out_bval=None, out_grad=None, provenance=None, report_path=None, figures=None))]
#[allow(clippy::too_many_arguments)]
fn audit(
    py: Python<'_>,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    dwi: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    apply_repair: bool,
    force_repair: bool,
    dry_run: bool,
    in_place: bool,
    out_bvec: Option<String>,
    out_bval: Option<String>,
    out_grad: Option<String>,
    provenance: Option<String>,
    report_path: Option<String>,
    figures: Option<String>,
) -> PyResult<String> {
    py.allow_threads(move || -> gradlint_core::Result<_> {
        let request = pipeline::RepairRequest {
            bvec: out_bvec.map(Into::into),
            bval: out_bval.map(Into::into),
            mrtrix: out_grad.map(Into::into),
            provenance: provenance.map(Into::into),
            apply_repair,
            force_repair,
            dry_run,
            in_place,
        };
        request.validate(dwi.is_some(), false, false)?;
        let execution = gradlint_core::Execution::new(threads)?;
        let source = source(&bvec, &bval, &grad)?;
        let mut destinations = destinations(dwi.as_deref(), mask.as_deref(), report_path, figures);
        let (table, inputs) = source.read()?;
        let mut opts = options(
            tolerance,
            b0_threshold,
            shell,
            step,
            margin_threshold,
            strict,
            norm_tolerance,
        );
        opts.validate_inputs(&table, &inputs)?;
        let mut spec = None;
        let (data, info) = match dwi.as_deref() {
            Some(path) => {
                let (volume, info, _) = pipeline::read_dwi(path, &table, opts)?;
                destinations.apply_geometry(&mut opts, &info, source.frame(), step);
                spec = request.resolve(gradlint_core::FrameMaps::resolve(source.frame(), &info));
                (Some(volume), Some(info))
            }
            None => (None, None),
        };
        let mask = pipeline::read_optional_mask(mask.as_deref(), info.as_ref(), &mut opts)?;
        let report = execution.run(|| {
            pipeline::audit_requested_to(
                &table,
                data.as_ref().map(|d| d as &dyn gradlint_core::volume::Dwi),
                mask.as_deref(),
                inputs,
                opts,
                spec.as_ref(),
                &destinations,
            )
        })?;
        to_json(&report.report)
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (dwi, bvec=None, bval=None, grad=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, strict=false, norm_tolerance=0.05, threads=None, apply_repair=false, force_repair=false, dry_run=false, in_place=false, out_bvec=None, out_bval=None, out_grad=None, provenance=None, report_path=None, figures=None))]
#[allow(clippy::too_many_arguments)]
fn audit_with_glyphs(
    py: Python<'_>,
    dwi: String,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    apply_repair: bool,
    force_repair: bool,
    dry_run: bool,
    in_place: bool,
    out_bvec: Option<String>,
    out_bval: Option<String>,
    out_grad: Option<String>,
    provenance: Option<String>,
    report_path: Option<String>,
    figures: Option<String>,
) -> PyResult<(String, Py<PyDict>)> {
    let (json, glyphs, info) = py
        .allow_threads(move || -> gradlint_core::Result<_> {
            let request = pipeline::RepairRequest {
                bvec: out_bvec.map(Into::into),
                bval: out_bval.map(Into::into),
                mrtrix: out_grad.map(Into::into),
                provenance: provenance.map(Into::into),
                apply_repair,
                force_repair,
                dry_run,
                in_place,
            };
            request.validate(true, false, false)?;
            let execution = gradlint_core::Execution::new(threads)?;
            let source = source(&bvec, &bval, &grad)?;
            let mut destinations = destinations(Some(&dwi), mask.as_deref(), report_path, figures);
            let (table, inputs) = source.read()?;
            let mut opts = options(
                tolerance,
                b0_threshold,
                shell,
                step,
                margin_threshold,
                strict,
                norm_tolerance,
            );
            opts.validate_inputs(&table, &inputs)?;
            let (data, info, _) = pipeline::read_dwi(&dwi, &table, opts)?;
            destinations.apply_geometry(&mut opts, &info, source.frame(), step);
            let spec = request.resolve(gradlint_core::FrameMaps::resolve(source.frame(), &info));
            let mask = pipeline::read_optional_mask(mask.as_deref(), Some(&info), &mut opts)?;
            let (report, glyphs) = execution.run(|| {
                pipeline::audit_requested_with_glyphs_to(
                    &table,
                    &data,
                    mask.as_deref(),
                    inputs,
                    opts,
                    spec.as_ref(),
                    &destinations,
                )
            })?;
            Ok((to_json(&report.report)?, glyphs, info))
        })
        .map_err(err)?;
    Ok((json, glyph_payload(py, &glyphs, &info)?))
}

/// One instrumented audit: returns the report JSON plus a per-stage wall-clock
/// split (`decompress`/`convert`/`fit`/`coherence`/`other`/`total`, seconds).
/// The report is byte-identical to `audit`; only the timing instrumentation is
/// added, so this drives the Python CLI's `--profile`.
#[pyfunction]
#[pyo3(signature = (dwi, bvec=None, bval=None, grad=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, strict=false, norm_tolerance=0.05, threads=None, report_path=None, figures=None))]
#[allow(clippy::too_many_arguments)]
fn audit_profiled(
    py: Python<'_>,
    dwi: String,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    report_path: Option<String>,
    figures: Option<String>,
) -> PyResult<(String, HashMap<String, f64>)> {
    py.allow_threads(move || -> gradlint_core::Result<_> {
        let execution = gradlint_core::Execution::new(threads)?;
        let source = source(&bvec, &bval, &grad)?;
        let mut destinations = destinations(Some(&dwi), mask.as_deref(), report_path, figures);
        let (table, inputs) = source.read()?;
        let mut opts = options(
            tolerance,
            b0_threshold,
            shell,
            step,
            margin_threshold,
            strict,
            norm_tolerance,
        );
        opts.validate_inputs(&table, &inputs)?;
        let total = Instant::now();
        let (data, info, read) = pipeline::read_dwi(&dwi, &table, opts)?;
        destinations.apply_geometry(&mut opts, &info, source.frame(), step);
        let mask = pipeline::read_optional_mask(mask.as_deref(), Some(&info), &mut opts)?;
        let (report, detect) = execution
            .run(|| pipeline::audit_timed(&table, &data, mask.as_deref(), inputs, opts))?;
        let total = total.elapsed().as_secs_f64();
        let decompress = read.decompress.as_secs_f64();
        let convert = read.convert.as_secs_f64();
        let fit = detect.fit.as_secs_f64();
        let coherence = detect.coherence.as_secs_f64();
        let other = (total - decompress - convert - fit - coherence).max(0.0);
        let profile = HashMap::from([
            ("threads".to_string(), execution.num_threads() as f64),
            ("decompress".to_string(), decompress),
            ("convert".to_string(), convert),
            ("fit".to_string(), fit),
            ("coherence".to_string(), coherence),
            ("other".to_string(), other),
            ("total".to_string(), total),
        ]);
        Ok((emit(report, destinations)?, profile))
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (dwi, bvec=None, bval=None, grad=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, strict=false, norm_tolerance=0.05, threads=None, report_path=None, figures=None))]
#[allow(clippy::too_many_arguments)]
fn audit_profiled_with_glyphs(
    py: Python<'_>,
    dwi: String,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    report_path: Option<String>,
    figures: Option<String>,
) -> PyResult<(String, HashMap<String, f64>, Py<PyDict>)> {
    let (json, profile, glyphs, info) = py
        .allow_threads(move || -> gradlint_core::Result<_> {
            let execution = gradlint_core::Execution::new(threads)?;
            let source = source(&bvec, &bval, &grad)?;
            let mut destinations = destinations(Some(&dwi), mask.as_deref(), report_path, figures);
            let (table, inputs) = source.read()?;
            let mut opts = options(
                tolerance,
                b0_threshold,
                shell,
                step,
                margin_threshold,
                strict,
                norm_tolerance,
            );
            opts.validate_inputs(&table, &inputs)?;
            let total = Instant::now();
            let (data, info, read) = pipeline::read_dwi(&dwi, &table, opts)?;
            destinations.apply_geometry(&mut opts, &info, source.frame(), step);
            let mask = pipeline::read_optional_mask(mask.as_deref(), Some(&info), &mut opts)?;
            let (report, detect, glyphs) = execution.run(|| {
                pipeline::audit_timed_with_glyphs(&table, &data, mask.as_deref(), inputs, opts)
            })?;
            let total = total.elapsed().as_secs_f64();
            let decompress = read.decompress.as_secs_f64();
            let convert = read.convert.as_secs_f64();
            let fit = detect.fit.as_secs_f64();
            let coherence = detect.coherence.as_secs_f64();
            let other = (total - decompress - convert - fit - coherence).max(0.0);
            let profile = HashMap::from([
                ("threads".to_string(), execution.num_threads() as f64),
                ("decompress".to_string(), decompress),
                ("convert".to_string(), convert),
                ("fit".to_string(), fit),
                ("coherence".to_string(), coherence),
                ("other".to_string(), other),
                ("total".to_string(), total),
            ]);
            Ok((emit(report, destinations)?, profile, glyphs, info))
        })
        .map_err(err)?;
    Ok((json, profile, glyph_payload(py, &glyphs, &info)?))
}

/// Audit every DWI under a BIDS root (shared `bids_batch` core path). Writes the
/// per-run and dataset reports under `<root>/derivatives/gradlint/` and returns a
/// small JSON summary (`status`, `exit_code`, `summary_path`, `results`) for the
/// caller to print. Coverage and graded status both affect the exit code.
#[pyfunction]
#[pyo3(signature = (root, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, strict=false, norm_tolerance=0.05, threads=None, tsv=false))]
#[allow(clippy::too_many_arguments)]
fn audit_bids(
    py: Python<'_>,
    root: String,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
    threads: Option<usize>,
    tsv: bool,
) -> PyResult<String> {
    py.allow_threads(move || -> Result<_, String> {
        let execution = gradlint_core::Execution::new(threads).map_err(message)?;
        let opts = options(
            tolerance,
            b0_threshold,
            shell,
            None,
            margin_threshold,
            strict,
            norm_tolerance,
        );
        let outcome = execution
            .run(|| bids_batch::run_with_tsv(Path::new(&root), opts, step, tsv))
            .map_err(message)?;
        let mut summary = outcome.summary;
        summary["summary_path"] = serde_json::json!(outcome.summary_path);
        serde_json::to_string(&summary).map_err(message)
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (dwi, bvec=None, bval=None, grad=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, threads=None, report_path=None, figures=None, step_mm=None))]
#[allow(clippy::too_many_arguments)]
fn detect_flip(
    py: Python<'_>,
    dwi: String,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    threads: Option<usize>,
    report_path: Option<String>,
    figures: Option<String>,
    step_mm: Option<f64>,
) -> PyResult<String> {
    py.allow_threads(move || -> gradlint_core::Result<_> {
        let execution = gradlint_core::Execution::new(threads)?;
        let source = source(&bvec, &bval, &grad)?;
        let mut destinations = destinations(Some(&dwi), mask.as_deref(), report_path, figures);
        let (table, inputs) = source.read()?;
        let mut opts = options(
            tolerance,
            b0_threshold,
            shell,
            step,
            margin_threshold,
            false,
            0.05,
        );
        opts.validate_inputs(&table, &inputs)?;
        pipeline::validate_step_mm(step, step_mm)?;
        let (data, info, _) = pipeline::read_detection_dwi(&dwi, &table, opts)?;
        destinations.detection_geometry(&mut opts, &info, source.frame(), step, step_mm)?;
        let mask = pipeline::read_optional_mask(mask.as_deref(), Some(&info), &mut opts)?;
        let report =
            execution.run(|| pipeline::detect(&table, &data, mask.as_deref(), inputs, opts))?;
        emit(report, destinations)
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (dwi, bvec=None, bval=None, grad=None, mask=None, tolerance=0.05, b0_threshold=50.0, shell=None, step=None, margin_threshold=0.02, threads=None, report_path=None, figures=None, step_mm=None))]
#[allow(clippy::too_many_arguments)]
fn detect_flip_with_glyphs(
    py: Python<'_>,
    dwi: String,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    mask: Option<String>,
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    threads: Option<usize>,
    report_path: Option<String>,
    figures: Option<String>,
    step_mm: Option<f64>,
) -> PyResult<(String, Py<PyDict>)> {
    let (json, glyphs, info) = py
        .allow_threads(move || -> gradlint_core::Result<_> {
            let execution = gradlint_core::Execution::new(threads)?;
            let source = source(&bvec, &bval, &grad)?;
            let mut destinations = destinations(Some(&dwi), mask.as_deref(), report_path, figures);
            let (table, inputs) = source.read()?;
            let mut opts = options(
                tolerance,
                b0_threshold,
                shell,
                step,
                margin_threshold,
                false,
                0.05,
            );
            opts.validate_inputs(&table, &inputs)?;
            pipeline::validate_step_mm(step, step_mm)?;
            let (data, info, _) = pipeline::read_detection_dwi(&dwi, &table, opts)?;
            destinations.detection_geometry(&mut opts, &info, source.frame(), step, step_mm)?;
            let mask = pipeline::read_optional_mask(mask.as_deref(), Some(&info), &mut opts)?;
            let (report, glyphs) = execution.run(|| {
                pipeline::detect_with_glyphs(&table, &data, mask.as_deref(), inputs, opts)
            })?;
            Ok((emit(report, destinations)?, glyphs, info))
        })
        .map_err(err)?;
    Ok((json, glyph_payload(py, &glyphs, &info)?))
}

/// Opt-in b-value recovery from amplitude-encoded bvecs. Never reached from
/// `audit`; returns a JSON before/after summary.
#[pyfunction]
#[pyo3(signature = (out_bvec=None, out_bval=None, bvec=None, bval=None, grad=None, out_grad=None, provenance=None, b0_threshold=50.0, dry_run=false, in_place=false, threads=None, dwi=None))]
#[allow(clippy::too_many_arguments)]
fn recompute_bval(
    py: Python<'_>,
    out_bvec: Option<String>,
    out_bval: Option<String>,
    bvec: Option<String>,
    bval: Option<String>,
    grad: Option<String>,
    out_grad: Option<String>,
    provenance: Option<String>,
    b0_threshold: f64,
    dry_run: bool,
    in_place: bool,
    threads: Option<usize>,
    dwi: Option<String>,
) -> PyResult<String> {
    py.allow_threads(move || -> gradlint_core::Result<_> {
        let execution = gradlint_core::Execution::new(threads)?;
        let source = source(&bvec, &bval, &grad)?;
        let shell = ShellConfig {
            b0_threshold,
            tolerance: 0.05,
        };
        let request = RecomputeRequest {
            out_bvec: out_bvec.map(Into::into),
            out_bval: out_bval.map(Into::into),
            out_grad: out_grad.map(Into::into),
            dwi: dwi.map(Into::into),
            provenance: provenance.map(Into::into),
            dry_run,
            in_place,
        };
        let out = execution.run(|| pipeline::recompute_from_source(source, shell, request))?;
        serde_json::to_string(&out.summary).map_err(Into::into)
    })
    .map_err(err)
}

fn source<'a>(
    bvec: &'a Option<String>,
    bval: &'a Option<String>,
    grad: &'a Option<String>,
) -> gradlint_core::Result<Source<'a>> {
    Source::resolve(
        bvec.as_deref().map(Path::new),
        bval.as_deref().map(Path::new),
        grad.as_deref().map(Path::new),
    )
}

fn options(
    tolerance: f64,
    b0_threshold: f64,
    shell: Option<f64>,
    step: Option<f64>,
    margin_threshold: f64,
    strict: bool,
    norm_tolerance: f64,
) -> AuditOptions {
    let mut options = AuditOptions::default();
    options.flip.shell.tolerance = tolerance;
    options.flip.shell.b0_threshold = b0_threshold;
    if let Some(step) = step {
        options.flip.coherence.step = step;
    }
    options.flip.margin_threshold = margin_threshold;
    options.working_shell = shell;
    options.strict = strict;
    options.norm_tolerance = norm_tolerance;
    options
}

fn glyph_payload(py: Python<'_>, glyphs: &GlyphData, info: &VolumeInfo) -> PyResult<Py<PyDict>> {
    let payload = PyDict::new(py);
    payload.set_item("shape", glyphs.field.shape)?;
    payload.set_item("affine", info.affine)?;
    payload.set_item("voxel_sizes", info.voxel_sizes)?;
    payload.set_item("frame_map", glyphs.frame_map)?;
    payload.set_item("v1", f32_bytes(py, glyphs.field.v1.as_flattened())?)?;
    payload.set_item("fa", f32_bytes(py, &glyphs.field.fa)?)?;
    payload.set_item("s0", f32_bytes(py, &glyphs.field.s0)?)?;
    let mask = PyBytes::new_with(py, glyphs.mask.len(), |bytes| {
        for (byte, &keep) in bytes.iter_mut().zip(&glyphs.mask) {
            *byte = u8::from(keep);
        }
        Ok(())
    })?;
    payload.set_item("mask", mask)?;
    Ok(payload.unbind())
}

fn f32_bytes<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, values.len() * size_of::<f32>(), |bytes| {
        for (chunk, &value) in bytes
            .as_chunks_mut::<{ size_of::<f32>() }>()
            .0
            .iter_mut()
            .zip(values)
        {
            *chunk = (value as f32).to_ne_bytes();
        }
        Ok(())
    })
}

fn destinations(
    dwi: Option<&str>,
    mask: Option<&str>,
    report: Option<String>,
    figures: Option<String>,
) -> Destinations {
    Destinations {
        dwi: dwi.map(Into::into),
        mask: mask.map(Into::into),
        report: report.map(Into::into),
        figures: figures.map(Into::into),
        compact: true,
        image: None,
    }
}

fn emit(mut report: Report, mut destinations: Destinations) -> gradlint_core::Result<String> {
    report.image = destinations.image.take();
    destinations.emit(&report, Plan::new(&report.inputs))?;
    to_json(&report)
}

fn to_json(report: &Report) -> gradlint_core::Result<String> {
    serde_json::to_string(report).map_err(Into::into)
}

fn message(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn err<E: std::fmt::Display>(error: E) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pymodule]
fn _gradlint(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(build_features, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(audit, m)?)?;
    m.add_function(wrap_pyfunction!(audit_with_glyphs, m)?)?;
    m.add_function(wrap_pyfunction!(audit_profiled, m)?)?;
    m.add_function(wrap_pyfunction!(audit_profiled_with_glyphs, m)?)?;
    m.add_function(wrap_pyfunction!(audit_bids, m)?)?;
    m.add_function(wrap_pyfunction!(detect_flip, m)?)?;
    m.add_function(wrap_pyfunction!(detect_flip_with_glyphs, m)?)?;
    m.add_function(wrap_pyfunction!(recompute_bval, m)?)?;
    Ok(())
}
