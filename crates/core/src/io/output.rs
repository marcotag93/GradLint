use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use same_file::Handle;
use tempfile::NamedTempFile;

use super::provenance::InputFile;
use crate::{Error, Report, Result};

#[derive(Default)]
pub struct Destinations {
    pub dwi: Option<PathBuf>,
    pub mask: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub figures: Option<PathBuf>,
    pub compact: bool,
    pub image: Option<super::provenance::ImageContext>,
}

impl Destinations {
    pub fn emit(&self, report: &Report, mut plan: Plan) -> Result<Vec<PathBuf>> {
        plan.protect(self.dwi.iter().chain(&self.mask).cloned());
        if let Some(path) = &self.report {
            let bytes = if self.compact {
                serde_json::to_vec(report)?
            } else {
                serde_json::to_vec_pretty(report)?
            };
            plan.add(path, bytes, Policy::Report);
        }
        if let Some(dir) = &self.figures {
            if dir.as_os_str().is_empty() {
                return Err(invalid(dir));
            }
            match fs::symlink_metadata(dir) {
                Ok(_) if !dir.is_dir() => return Err(invalid(dir)),
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
            for name in [
                "report.html",
                "shells.png",
                "sphere.png",
                "drift.png",
                "coherence.png",
                "margin.png",
                "glyphs.png",
                "glyphs_inferior.png",
            ] {
                plan.reserve(dir.join(name));
            }
        }
        plan.commit()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Policy {
    Create,
    Backup(Option<usize>),
    Refresh,
    Report,
    BatchSummary,
}

#[derive(Default)]
pub struct Plan {
    inputs: Vec<PathBuf>,
    files: Vec<(PathBuf, Vec<u8>, Policy)>,
    reserved: Vec<PathBuf>,
}

impl Plan {
    pub fn new(inputs: &[InputFile]) -> Self {
        Self {
            inputs: inputs.iter().map(|i| PathBuf::from(&i.path)).collect(),
            ..Self::default()
        }
    }

    pub fn protect(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        self.inputs.extend(paths);
    }

    pub(crate) fn add(&mut self, path: &Path, data: Vec<u8>, policy: Policy) {
        self.files.push((path.to_owned(), data, policy));
    }

    fn reserve(&mut self, path: PathBuf) {
        self.reserved.push(path);
    }

    pub fn commit(self) -> Result<Vec<PathBuf>> {
        if self.files.is_empty() && self.reserved.is_empty() {
            return Ok(Vec::new());
        }
        // Keep preflight, publication and rollback atomic across calls in this process.
        static COMMIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = COMMIT.lock().unwrap_or_else(|e| e.into_inner());
        publish(self.stage()?)
    }

    fn stage(self) -> Result<Vec<Staged>> {
        let mut paths = Paths::default();
        for path in &self.inputs {
            paths.input(path)?;
        }
        for path in &self.reserved {
            paths.output(path, None)?;
        }
        let report_err = |path: &Path, policy: Policy, error: Error| match policy {
            Policy::Report => Error::InvalidRepairRequest(format!(
                "report {}: no outputs published: {error}",
                path.display()
            )),
            _ => error,
        };
        let mut targets = Vec::new();
        for (path, _, policy) in &self.files {
            let allowed = match policy {
                Policy::Backup(index) => *index,
                _ => None,
            };
            let original = paths
                .output(path, allowed)
                .map_err(|e| report_err(path, *policy, e))?;
            let backup = if original.is_some() {
                if matches!(policy, Policy::Create) {
                    return Err(Error::OutputExists {
                        path: path.display().to_string(),
                    });
                }
                let backup = crate::repair::next_backup_path(path)
                    .map_err(|e| report_err(path, *policy, e))?;
                paths
                    .output(&backup, None)
                    .map_err(|e| report_err(path, *policy, e))?;
                Some(backup)
            } else {
                None
            };
            targets.push((original, backup));
        }
        drop(paths);
        let mut staged = Vec::new();
        for ((path, bytes, policy), (original, backup)) in self.files.into_iter().zip(targets) {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let mut temp =
                NamedTempFile::new_in(parent).map_err(|e| report_err(&path, policy, e.into()))?;
            write_all(&mut BufWriter::new(temp.as_file_mut()), &bytes)
                .map_err(|e| report_err(&path, policy, e.into()))?;
            staged.push(Staged {
                path,
                temp,
                original,
                backup,
                summary: matches!(policy, Policy::BatchSummary),
                retain: matches!(policy, Policy::Backup(_)),
                saved: false,
                removed: false,
                published: false,
            });
        }
        Ok(staged)
    }
}

fn write_all(writer: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    writer.write_all(bytes)?;
    writer.flush()
}

#[derive(Default)]
struct Paths {
    entries: Vec<(PathBuf, Option<Arc<Handle>>, bool)>,
}

impl Paths {
    fn input(&mut self, path: &Path) -> Result<()> {
        self.entries.push((normalized(path)?, handle(path)?, true));
        Ok(())
    }

    fn output(&mut self, path: &Path, allowed: Option<usize>) -> Result<Option<Arc<Handle>>> {
        if path.file_name().is_none() {
            return Err(invalid(path));
        }
        match fs::symlink_metadata(path) {
            Ok(meta) if !meta.is_file() => return Err(invalid(path)),
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        let key = normalized(path)?;
        let id = handle(path)?;
        for (i, (other, existing, input)) in self.entries.iter().enumerate() {
            if *input && Some(i) == allowed && key == *other {
                continue;
            }
            if key.starts_with(other)
                || other.starts_with(&key)
                || (id.is_some() && id == *existing)
            {
                return Err(Error::InvalidRepairRequest(format!(
                    "conflicting paths: {} and {}",
                    path.display(),
                    other.display()
                )));
            }
        }
        self.entries.push((key, id.clone(), false));
        Ok(id)
    }
}

fn invalid(path: &Path) -> Error {
    Error::InvalidRepairRequest(format!("invalid output file: {}", path.display()))
}

fn handle(path: &Path) -> io::Result<Option<Arc<Handle>>> {
    match Handle::from_path(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        result => result.map(|id| Some(Arc::new(id))),
    }
}

pub(super) fn same_path(a: &Path, b: &Path) -> bool {
    let is_symlink =
        |p: &Path| fs::symlink_metadata(p).is_ok_and(|meta| meta.file_type().is_symlink());
    if is_symlink(a) || is_symlink(b) {
        return false;
    }
    match (normalized(a), normalized(b)) {
        (Ok(left), Ok(right)) => left == right,
        _ => a == b,
    }
}

fn normalized(path: &Path) -> Result<PathBuf> {
    let full = std::env::current_dir()?.join(path);
    let mut ancestor = full.as_path();
    let mut resolved = loop {
        match fs::canonicalize(ancestor) {
            Ok(real) => break real,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                ancestor = ancestor.parent().ok_or(e)?;
            }
            Err(e) => return Err(e.into()),
        }
    };
    for component in full
        .strip_prefix(ancestor)
        .map_err(|_| invalid(path))?
        .components()
    {
        use std::path::Component;
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                match fs::canonicalize(&resolved) {
                    Ok(real) => resolved = real,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
            _ => resolved.push(component),
        }
    }
    #[cfg(windows)]
    let resolved = PathBuf::from(resolved.to_string_lossy().to_lowercase());
    Ok(resolved)
}

struct Staged {
    path: PathBuf,
    temp: NamedTempFile,
    original: Option<Arc<Handle>>,
    backup: Option<PathBuf>,
    summary: bool,
    retain: bool,
    saved: bool,
    removed: bool,
    published: bool,
}

impl Staged {
    fn save_original(&mut self) -> io::Result<()> {
        if let (Some(original), Some(backup)) = (&self.original, &self.backup) {
            if Handle::from_path(&self.path)? != **original {
                return Err(io::Error::other("destination changed during staging"));
            }
            fs::hard_link(&self.path, backup)?;
            self.saved = true;
            if Handle::from_path(backup)? != **original {
                return Err(io::Error::other("destination changed during backup"));
            }
            if Handle::from_path(&self.path)? != **original {
                return Err(io::Error::other("destination replaced during backup"));
            }
            self.original = None;
            fs::remove_file(&self.path)?;
            self.removed = true;
        }
        Ok(())
    }

    fn publish(&mut self) -> io::Result<()> {
        self.save_original()?;
        // Linking a sibling is an exclusive publication, even on Unix.
        fs::hard_link(self.temp.path(), &self.path)?;
        self.published = true;
        Ok(())
    }

    fn rollback(&self) -> io::Result<()> {
        if self.published {
            if !same_file::is_same_file(self.temp.path(), &self.path)? {
                return Err(io::Error::other("published file was replaced"));
            }
            fs::remove_file(&self.path)?;
        }
        if let Some(backup) = self.backup.as_ref().filter(|_| self.saved) {
            if self.removed {
                fs::hard_link(backup, &self.path)?;
            }
            fs::remove_file(backup)?;
        }
        Ok(())
    }
}

fn publish(mut files: Vec<Staged>) -> Result<Vec<PathBuf>> {
    // Hide the previous summary before replacing any reports. Publish it last.
    let summary = files.iter().position(|file| file.summary);
    let reports = (0..files.len()).filter(|i| Some(*i) != summary);
    let steps = summary
        .into_iter()
        .map(|i| (i, true))
        .chain(reports.clone().chain(summary).map(|i| (i, false)));
    for (index, save_only) in steps {
        let result = if save_only {
            files[index].save_original()
        } else {
            files[index].publish()
        };
        if let Err(error) = result {
            let mut message = format!("publishing {}: {error}", files[index].path.display());
            let mut rollback_failed = false;
            for i in reports.rev().chain(summary) {
                let file = &files[i];
                if let Err(e) = file.rollback() {
                    rollback_failed = true;
                    message.push_str(&format!(
                        "; rollback failed for {}, backup {:?}: {e}",
                        file.path.display(),
                        file.backup
                    ));
                }
            }
            if !rollback_failed {
                message.push_str("; no outputs left published");
            }
            return Err(Error::InvalidRepairRequest(message));
        }
    }
    let mut backups = Vec::new();
    for file in files {
        if let Some(path) = file.backup {
            if file.retain {
                backups.push(path);
            } else {
                fs::remove_file(&path).map_err(|e| {
                    Error::InvalidRepairRequest(format!(
                        "outputs published, backup retained at {}: {e}",
                        path.display()
                    ))
                })?;
            }
        }
    }
    Ok(backups)
}

#[cfg(test)]
#[path = "../../../../tests/output.rs"]
mod tests;
