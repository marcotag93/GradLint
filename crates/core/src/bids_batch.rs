//! BIDS dataset mode: discover DWIs, audit each, and write derivatives.
//!
//! Lives in core so the Python binding and the Rust binary share one path.
//! Writes per-run `report.json` files plus a dataset summary and returns a
//! [`BatchOutcome`]; printing is left to the caller.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::frame::GradientFrame;
use crate::io::output::{Plan, Policy};
use crate::io::provenance::InputFile;
use crate::io::{bids, source::Source};
use crate::pipeline::{self, AuditOptions};
use crate::report::Status;
use crate::VolumeInfo;

/// A discovered BIDS diffusion run with its FSL sidecars.
pub struct DwiEntry {
    pub dwi: PathBuf,
    pub bvec: PathBuf,
    pub bval: PathBuf,
    /// Candidate sibling masks in the DWI directory, sorted; the grid-matching
    /// one is selected at audit time (others, e.g. a T1w-space mask, are skipped).
    pub masks: Vec<PathBuf>,
    /// Most local applicable JSON file.
    pub sidecar: Option<PathBuf>,
    pub sidecars: Vec<PathBuf>,
}

/// One graded run in a batch: its short name, DWI path, and verdict.
pub struct BatchItem {
    pub name: String,
    pub dwi: PathBuf,
    pub status: Status,
}

/// Result of auditing a whole BIDS root.
pub struct BatchOutcome {
    pub worst: Option<Status>,
    pub exit_code: i32,
    pub summary: serde_json::Value,
    /// Path of the written `dataset_summary.json`.
    pub summary_path: PathBuf,
    /// Per-run verdicts, in discovery order.
    pub items: Vec<BatchItem>,
}

/// Audit every DWI under a BIDS root, writing per-run and dataset reports.
///
/// Returns the per-run verdicts and the worst status; it does not print, so the
/// caller chooses how to report progress.
pub fn run(root: &Path, options: AuditOptions, step: Option<f64>) -> Result<BatchOutcome, String> {
    run_with_tsv(root, options, step, false)
}

pub fn run_with_tsv(
    root: &Path,
    options: AuditOptions,
    step: Option<f64>,
    tsv: bool,
) -> Result<BatchOutcome, String> {
    let mut options = options;
    if let Some(step) = step {
        options.flip.coherence.step = step;
    }
    options.validate().map_err(|e| e.to_string())?;
    let run_id = crate::report::now_rfc3339();
    let inventory = inventory(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let skipped = inventory.skipped;
    let mut failed = inventory.failed;
    let deriv = root.join("derivatives").join("gradlint");
    let mut plan = Plan::default();

    let mut items = Vec::new();
    let mut results = Vec::new();
    let mut worst = Status::Pass;
    let mut protected: std::collections::BTreeSet<_> = inventory.paths.into_iter().collect();
    let mut reports = Vec::new();
    let mut metadata = HashMap::new();
    let mut orientations = HashMap::new();
    for (name, entry) in inventory.entries {
        let relative = relative_path(root, &entry.dwi);
        protected.extend([entry.bvec.clone(), entry.bval.clone()]);
        protected.extend(entry.masks.iter().chain(&entry.sidecars).cloned());
        let mut report = match audit_entry(&entry, options, step) {
            Ok(report) => report,
            Err(reason) => {
                failed.push(serde_json::json!({"path": relative, "reason": reason}));
                continue;
            }
        };
        let status = report.status;
        let mut sidecar = bids::BidsSidecar::default();
        for path in &entry.sidecars {
            let fields = metadata
                .entry(path.clone())
                .or_insert_with(|| bids::read(path).map_err(|e| e.to_string()));
            match fields {
                Ok(fields) => {
                    if fields.phase_encoding_direction.is_some() {
                        sidecar
                            .phase_encoding_direction
                            .clone_from(&fields.phase_encoding_direction);
                    }
                    sidecar.total_readout_time =
                        fields.total_readout_time.or(sidecar.total_readout_time);
                    sidecar.multiband_acceleration_factor = fields
                        .multiband_acceleration_factor
                        .or(sidecar.multiband_acceleration_factor);
                }
                Err(e) => report.notes.push(format!(
                    "Ignored optional BIDS sidecar {}: {e}",
                    path.display()
                )),
            }
        }
        if let Some(note) = sidecar_note(&sidecar) {
            report.notes.push(note);
        }
        report.bids = Some(BidsSources {
            bvec: relative_path(root, &entry.bvec),
            bval: relative_path(root, &entry.bval),
            json: entry
                .sidecars
                .iter()
                .map(|p| relative_path(root, p))
                .collect(),
        });
        let image = report.image.as_ref();
        let flip = report.flip.as_ref();
        if let Some(image) = image.filter(|_| entry.bvec.parent() == Some(root)) {
            let group: &mut OrientationGroup = orientations.entry(entry.bvec.clone()).or_default();
            group.add(relative.split('/').next().unwrap_or_default(), image);
        }
        worst = worst.max(status);
        results.push(serde_json::json!({
            "name": name,
            "dwi": entry.dwi.display().to_string(),
            "status": status.label(),
            "path": relative,
            "report": format!("{name}_report.json"),
            "timestamp": report.timestamp,
            "flip_decision": flip.map(|f| f.decision),
            "best_label": flip.map(|f| &f.best.label),
            "relative_margin": flip.map(|f| f.relative_margin),
            "working_b": flip.map(|f| f.working_b),
            "mask_source": image.map(|m| &m.mask_source),
            "mask_mean_fa": flip.map(|f| f.mask_mean_fa),
            "b0_relative_drift": report
                .b0_drift
                .as_ref()
                .filter(|d| d.indices.len() >= 2)
                .map(|d| d.relative_drift),
            "non_unit_fraction": report.norm_stats.as_ref().map(|n| n.non_unit_fraction),
        }));
        reports.push((entry.bvec, report));
        items.push(BatchItem {
            name,
            dwi: entry.dwi.clone(),
            status,
        });
    }

    plan.protect(protected);
    for (item, (bvec, mut report)) in items.iter().zip(reports) {
        if orientations
            .get(&bvec)
            .is_some_and(|group| group.multiple && group.different && group.oblique)
        {
            report.notes.push("Root bvec shared across subjects with different oblique orientations. Verify the image-relative gradients.".into());
        }
        plan.add(
            &deriv.join(format!("{}_report.json", item.name)),
            serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
            Policy::Refresh,
        );
    }
    if tsv {
        plan.add(
            &deriv.join("dataset_summary.tsv"),
            table(&results).into_bytes(),
            Policy::Refresh,
        );
    }
    let complete = skipped.is_empty() && failed.is_empty() && !items.is_empty();
    let worst = (!items.is_empty()).then_some(worst);
    let exit_code = match worst {
        None => 1,
        Some(_) if !complete => 3,
        Some(status) => status.exit_code(),
    };
    let summary = serde_json::json!({
        "run_id": run_id,
        "complete": complete,
        "exit_code": exit_code,
        "n_detected": inventory.n_detected,
        "n_evaluated": items.len(),
        "n_skipped": skipped.len(),
        "n_failed": failed.len(),
        "skipped": skipped,
        "failed": failed,
        "tool": "gradlint",
        "bids_root": root.display().to_string(),
        "n_datasets": items.len(),
        "status": worst,
        "results": results,
    });
    let summary_path = deriv.join("dataset_summary.json");
    let text = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
    plan.add(&summary_path, text.into_bytes(), Policy::BatchSummary);
    fs::create_dir_all(&deriv).map_err(|e| e.to_string())?;
    plan.commit().map_err(|e| e.to_string())?;
    Ok(BatchOutcome {
        worst,
        summary,
        exit_code,
        summary_path,
        items,
    })
}

fn audit_entry(
    entry: &DwiEntry,
    options: AuditOptions,
    step: Option<f64>,
) -> Result<crate::Report, String> {
    let (table, mut inputs) = Source::Fsl(&entry.bvec, &entry.bval)
        .read()
        .map_err(|e| e.to_string())?;
    options
        .validate_inputs(&table, &inputs)
        .map_err(|e| e.to_string())?;
    let (data, info, _) =
        pipeline::read_dwi(&entry.dwi, &table, options).map_err(|e| e.to_string())?;
    let mut options = options;
    pipeline::apply_geometry(&mut options, &info, GradientFrame::Fsl, step);
    let (selected, ambiguous) = select_mask(entry, &info);
    let mut image = pipeline::image_context(
        &entry.dwi,
        selected.as_ref().map(|(path, _)| path.as_path()),
        &info,
        GradientFrame::Fsl,
        &options,
    );
    let mask = match &selected {
        Some((path, mask)) => {
            let input = InputFile::of(path).map_err(|e| e.to_string())?;
            if let Some(file) = &mut image.mask {
                file.sha256 = Some(input.sha256.clone());
                file.bytes = Some(input.bytes);
                image.mask_source = "bids".into();
            }
            inputs.push(input);
            options.mask_volumes = mask.volumes;
            Some(mask.values.as_slice())
        }
        None => None,
    };
    let mut report = pipeline::audit_image(&table, Some(&data), mask, inputs, options)
        .map_err(|e| e.to_string())?;
    report.image = Some(image);
    if ambiguous {
        report = report.with_note("Ambiguous BIDS masks: using the FA proxy");
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BidsSources {
    pub bvec: String,
    pub bval: String,
    pub json: Vec<String>,
}

#[derive(Default)]
struct OrientationGroup {
    first: Option<(String, [[f64; 3]; 3])>,
    multiple: bool,
    different: bool,
    oblique: bool,
}

impl OrientationGroup {
    fn add(&mut self, subject: &str, image: &crate::io::provenance::ImageContext) {
        let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| image.affine[i][j] / image.voxel_sizes[j])
        });
        self.oblique |= rotation
            .iter()
            .flatten()
            .any(|v| v.abs() > 1e-5 && v.abs() < 1.0 - 1e-5);
        let (first, basis) = self
            .first
            .get_or_insert_with(|| (subject.to_owned(), rotation));
        self.multiple |= first != subject;
        self.different |= basis
            .iter()
            .flatten()
            .zip(rotation.iter().flatten())
            .any(|(a, b)| (a - b).abs() > 1e-5);
    }
}

fn table(results: &[serde_json::Value]) -> String {
    let columns = [
        "name",
        "path",
        "status",
        "report",
        "flip_decision",
        "best_label",
        "relative_margin",
        "working_b",
        "mask_source",
        "mask_mean_fa",
        "b0_relative_drift",
        "non_unit_fraction",
    ];
    let mut text = columns.join("\t");
    text.push('\n');
    for row in results {
        let cells = columns.map(|key| match &row[key] {
            serde_json::Value::Null => "n/a".into(),
            serde_json::Value::String(s) => s.replace(['\t', '\n', '\r'], " "),
            value => value.to_string(),
        });
        text.push_str(&cells.join("\t"));
        text.push('\n');
    }
    text
}

fn sidecar_note(sidecar: &bids::BidsSidecar) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(pe) = &sidecar.phase_encoding_direction {
        parts.push(format!("PE={pe}"));
    }
    if let Some(trt) = sidecar.total_readout_time {
        parts.push(format!("TRT={trt:.4}s"));
    }
    if let Some(mb) = sidecar.multiband_acceleration_factor {
        parts.push(format!("MB={mb}"));
    }
    (!parts.is_empty()).then(|| format!("BIDS sidecar: {}", parts.join(", ")))
}

struct Inventory {
    paths: Vec<PathBuf>,
    entries: Vec<(String, DwiEntry)>,
    skipped: Vec<serde_json::Value>,
    failed: Vec<serde_json::Value>,
    n_detected: usize,
}

fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Runs with resolved FSL gradients, in discovery order.
pub fn discover(root: &Path) -> std::io::Result<Vec<DwiEntry>> {
    Ok(inventory(root)?
        .entries
        .into_iter()
        .map(|(_, entry)| entry)
        .collect())
}

fn inventory(root: &Path) -> std::io::Result<Inventory> {
    inventory_with(root, |dir| fs::read_dir(dir))
}

fn inventory_with(
    root: &Path,
    mut read_dir: impl FnMut(&Path) -> std::io::Result<fs::ReadDir>,
) -> std::io::Result<Inventory> {
    let mut paths = Vec::new();
    let mut failed = Vec::new();
    let mut directories = HashMap::new();
    walk(
        root,
        root,
        0,
        &mut paths,
        &mut failed,
        &mut directories,
        &mut read_dir,
    )?;
    paths.sort();
    failed.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    let n_detected = paths.len() + failed.len();
    let mut entries = Vec::new();
    let mut skipped = Vec::new();
    let mut protect = Vec::new();
    let mut names = HashSet::new();
    let mut seen = HashSet::new();
    for (index, path) in paths.iter().enumerate() {
        let (bvec, bval, sidecars) = match resolve(root, path, &directories) {
            Ok(files) => files,
            Err(reason) => {
                protect.push(path.clone());
                skipped
                    .push(serde_json::json!({"path": relative_path(root, path), "reason": reason}));
                continue;
            }
        };
        let handle = match same_file::Handle::from_path(path) {
            Ok(handle) => handle,
            Err(error) => {
                failed.push(serde_json::json!({
                    "path": relative_path(root, path),
                    "reason": error.to_string(),
                }));
                continue;
            }
        };
        protect.push(path.clone());
        if !seen.insert(handle) {
            skipped.push(serde_json::json!({
                "path": relative_path(root, path), "reason": "Duplicate DWI file"
            }));
            continue;
        }
        let base_name = run_name(path);
        let mut name = base_name.clone();
        let mut suffix = index + 1;
        while !names.insert(name.to_lowercase()) {
            name = format!("{base_name}_entry{suffix}");
            suffix += 1;
        }
        entries.push((
            name,
            DwiEntry {
                dwi: path.clone(),
                bvec,
                bval,
                masks: directories[path.parent().unwrap_or(root)].masks.clone(),
                sidecar: sidecars.last().cloned(),
                sidecars,
            },
        ));
    }
    Ok(Inventory {
        paths: protect,
        entries,
        skipped,
        failed,
        n_detected,
    })
}

#[derive(Default)]
struct Directory {
    masks: Vec<PathBuf>,
    candidates: Vec<PathBuf>,
}

fn applicable(stem: &str, run: &str) -> bool {
    if stem == "dwi" || stem == run {
        return true;
    }
    let Some(prefix) = stem.strip_suffix("_dwi") else {
        return false;
    };
    let mut keys = HashSet::new();
    prefix.split('_').all(|part| {
        part.split_once('-').is_some_and(|(key, value)| {
            !key.is_empty()
                && !value.is_empty()
                && keys.insert(key)
                && run.split('_').any(|entity| entity == part)
        })
    })
}

fn resolve(
    root: &Path,
    path: &Path,
    directories: &HashMap<PathBuf, Directory>,
) -> Result<(PathBuf, PathBuf, Vec<PathBuf>), String> {
    let run = run_name(path);
    let mut entities = HashMap::new();
    for part in run.split('_') {
        if let Some((key, value)) = part.split_once('-') {
            if key.is_empty() || value.is_empty() || entities.insert(key, value).is_some() {
                return Err(format!("Invalid or repeated BIDS entity {key}"));
            }
        }
    }
    for component in path.strip_prefix(root).unwrap_or(path).iter().take(2) {
        if let Some((key @ ("sub" | "ses"), value)) =
            component.to_str().and_then(|s| s.split_once('-'))
        {
            if entities.get(key).is_some_and(|&label| label != value) {
                return Err(format!("Conflicting BIDS entity {key}"));
            }
        }
    }
    let mut bvec = None;
    let mut bval = None;
    let mut sidecars = Vec::new();
    for dir in path.ancestors().skip(1) {
        let mut matches = [None, None, None];
        for candidate in &directories[dir].candidates {
            let kind = match candidate.extension().and_then(|s| s.to_str()) {
                Some("bvec" | "bvecs") => 0,
                Some("bval" | "bvals") => 1,
                _ => 2,
            };
            if (kind == 0 && bvec.is_some()) || (kind == 1 && bval.is_some()) {
                continue;
            }
            let stem = candidate
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if !applicable(stem, &run) {
                continue;
            }
            if matches[kind].replace(candidate).is_some() {
                return Err(format!(
                    "Ambiguous BIDS inheritance for {} in {}",
                    ["bvec", "bval", "json"][kind],
                    dir.display()
                ));
            }
        }
        bvec = bvec.or(matches[0]);
        bval = bval.or(matches[1]);
        if let Some(json) = matches[2] {
            sidecars.push(json.clone());
        }
        if dir == root {
            break;
        }
    }
    sidecars.reverse();
    match (bvec, bval) {
        (Some(vec), Some(val)) => Ok((vec.clone(), val.clone(), sidecars)),
        _ => Err("Unresolved bvec/bval pair after BIDS inheritance".into()),
    }
}

fn is_mask_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !name.starts_with("._")
        && lower.contains("mask")
        && (lower.ends_with(".nii") || lower.ends_with(".nii.gz"))
}

fn entity<'a>(path: &'a Path, prefix: &str) -> Option<&'a str> {
    path.file_name()?
        .to_str()?
        .split('.')
        .next()?
        .split('_')
        .find_map(|part| part.strip_prefix(prefix))
}

fn mask_score(dwi: &Path, mask: &Path) -> Option<usize> {
    let mut score = 0;
    for key in ["sub-", "ses-", "acq-", "dir-", "run-"] {
        if let Some(value) = entity(mask, key) {
            let expected = entity(dwi, key)?;
            if value != expected
                && !(key == "run-"
                    && value.trim_start_matches('0') == expected.trim_start_matches('0'))
            {
                return None;
            }
            score += 1;
        }
    }
    Some(score)
}

type SelectedMask = (PathBuf, crate::volume::GridMask);

fn select_mask(entry: &DwiEntry, info: &VolumeInfo) -> (Option<SelectedMask>, bool) {
    let mut candidates: Vec<_> = entry
        .masks
        .iter()
        .filter_map(|path| mask_score(&entry.dwi, path).map(|score| (score, path)))
        .collect();
    candidates.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    let mut selected = None;
    let mut best = 0;
    for (score, path) in candidates {
        if score < best {
            break;
        }
        if let Ok(mask) = crate::volume::read_grid_mask(path, info) {
            if selected.is_some() {
                return (None, true);
            }
            selected = Some((path.clone(), mask));
            best = score;
        }
    }
    (selected, false)
}

fn walk(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    failed: &mut Vec<serde_json::Value>,
    directories: &mut HashMap<PathBuf, Directory>,
    read_dir: &mut impl FnMut(&Path) -> std::io::Result<fs::ReadDir>,
) -> std::io::Result<()> {
    let mut index = Directory::default();
    for entry in read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("._") {
            continue;
        }
        if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("json" | "bvec" | "bvecs" | "bval" | "bvals")
        ) && path.is_file()
        {
            index.candidates.push(path);
            continue;
        }
        if depth == 3 {
            if is_mask_name(&path) && path.is_file() {
                index.masks.push(path.clone());
            }
            if nifti_base(&path).is_some() {
                match path.metadata() {
                    Ok(meta) if meta.is_file() => out.push(path),
                    Ok(_) => {}
                    Err(error) => failed.push(serde_json::json!({
                        "path": relative_path(root, &path),
                        "reason": error.to_string(),
                    })),
                }
            }
        } else if entry.file_type()?.is_dir() {
            match depth {
                0 if name.starts_with("sub-") => {
                    walk(root, &path, 1, out, failed, directories, read_dir)?
                }
                1 if name.starts_with("ses-") => {
                    walk(root, &path, 2, out, failed, directories, read_dir)?
                }
                1 | 2 if name == "dwi" => walk(root, &path, 3, out, failed, directories, read_dir)?,
                _ => {}
            }
        }
    }
    index.masks.sort();
    index.candidates.sort();
    directories.insert(dir.to_owned(), index);
    Ok(())
}

/// Strip the NIfTI extension from a `*_dwi.nii[.gz]` path, else `None`.
fn nifti_base(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    if name.starts_with("._") {
        return None;
    }
    let stem = name
        .strip_suffix(".nii.gz")
        .or_else(|| name.strip_suffix(".nii"))?;
    if !stem.ends_with("_dwi") {
        return None;
    }
    Some(path.with_file_name(stem))
}

fn run_name(dwi: &Path) -> String {
    nifti_base(dwi)
        .and_then(|b| b.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "dwi".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    include!("../../../tests/bids.rs");

    #[test]
    fn discovers_dwi_with_sidecars_and_skips_derivatives() {
        let dir = tempdir().unwrap();
        let sub = dir.path().join("sub-01").join("dwi");
        fs::create_dir_all(&sub).unwrap();
        for ext in ["nii.gz", "bvec", "bval"] {
            fs::write(sub.join(format!("sub-01_dwi.{ext}")), "x").unwrap();
        }
        // A DWI without sidecars is ignored.
        fs::write(sub.join("sub-02_dwi.nii"), "x").unwrap();
        // Anything under derivatives is skipped.
        let deriv = dir.path().join("derivatives");
        fs::create_dir_all(&deriv).unwrap();
        fs::write(deriv.join("old_dwi.nii"), "x").unwrap();

        let entries = discover(dir.path()).unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].dwi.ends_with("sub-01_dwi.nii.gz"));
        assert!(entries[0].masks.is_empty());
    }

    #[test]
    fn discovers_hcp_spelling_with_mask_and_sidecar() {
        let dir = tempdir().unwrap();
        let sub = dir.path().join("sub-01").join("dwi");
        fs::create_dir_all(&sub).unwrap();
        for name in [
            "sub-01_dwi.nii.gz",
            "sub-01_dwi.bvecs",
            "sub-01_dwi.bvals",
            "sub-01_dwi.json",
            "sub-01_dwi_brainmask.nii.gz",
            "sub-01_T1w_brainmask.nii.gz",
            "._sub-01_dwi.bvecs",
        ] {
            fs::write(sub.join(name), "x").unwrap();
        }

        let entries = discover(dir.path()).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert!(entry.bvec.ends_with("sub-01_dwi.bvecs"));
        assert!(entry.bval.ends_with("sub-01_dwi.bvals"));
        assert!(entry.sidecar.as_ref().unwrap().ends_with("sub-01_dwi.json"));
        // Both mask files are recorded as candidates; the grid-matching one is
        // chosen later, in audit_entry.
        assert_eq!(entry.masks.len(), 2);
    }

    #[test]
    fn sidecar_note_lists_present_fields() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("sub-01_dwi.json");
        fs::write(
            &path,
            r#"{"PhaseEncodingDirection":"j-","MultibandAccelerationFactor":3}"#,
        )
        .unwrap();
        let note = sidecar_note(&bids::read(&path).unwrap()).unwrap();
        assert!(note.contains("PE=j-"));
        assert!(note.contains("MB=3"));
        assert!(sidecar_note(&bids::BidsSidecar::default()).is_none());
    }

    #[test]
    fn nifti_base_requires_dwi_suffix() {
        assert!(nifti_base(Path::new("/d/sub-01_dwi.nii.gz")).is_some());
        assert!(nifti_base(Path::new("/d/sub-01_T1w.nii.gz")).is_none());
        assert!(nifti_base(Path::new("/d/notes.txt")).is_none());
    }

    #[test]
    fn worst_status_is_most_severe() {
        assert_eq!(Status::Pass.max(Status::Warn), Status::Warn);
        assert_eq!(Status::Flag.max(Status::Warn), Status::Flag);
    }

    #[test]
    fn colliding_basenames_and_case_variants_remain_unique() {
        let dir = tempdir().unwrap();
        let runs = [
            ("ses-01", "sub-01_dwi"),
            ("ses-02", "SUB-01_dwi"),
            ("ses-03", "sub-01_dwi"),
        ];
        for (ses, stem) in runs {
            let dwi = dir.path().join("sub-01").join(ses).join("dwi");
            fs::create_dir_all(&dwi).unwrap();
            for ext in ["nii", "bvec", "bval"] {
                fs::write(dwi.join(format!("{stem}.{ext}")), ses).unwrap();
            }
        }
        let inv = inventory(dir.path()).unwrap();
        assert_eq!(inv.entries.len(), 3);
        let unique: HashSet<_> = inv
            .entries
            .iter()
            .map(|(name, _)| name.to_lowercase())
            .collect();
        assert_eq!(unique.len(), 3);
    }

    #[test]
    fn failed_bvec_validation_reports_bvec_path() {
        let dir = tempdir().unwrap();
        let dwi_dir = dir.path().join("sub-01").join("dwi");
        fs::create_dir_all(&dwi_dir).unwrap();
        let bvec = dwi_dir.join("sub-01_dwi.bvec");
        let bval = dwi_dir.join("sub-01_dwi.bval");
        fs::write(dwi_dir.join("sub-01_dwi.nii"), b"not-reached").unwrap();
        fs::write(&bvec, "0 0\n0 0\n0 0\n").unwrap();
        fs::write(&bval, "0 1000\n").unwrap();
        let outcome = run(dir.path(), AuditOptions::default(), None).unwrap();
        assert_eq!(outcome.exit_code, 1);
        let reason = outcome.summary["failed"][0]["reason"].as_str().unwrap();
        assert!(reason.contains("sub-01_dwi.bvec"), "reason={reason}");
    }
}
