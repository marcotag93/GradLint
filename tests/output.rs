use super::*;

struct BrokenWriter {
    fail_write: bool,
}

impl Write for BrokenWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.fail_write {
            Err(io::Error::other("write"))
        } else {
            Ok(data.len())
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("flush"))
    }
}

#[test]
fn write_and_flush_errors_propagate() {
    for fail_write in [true, false] {
        let mut writer = BrokenWriter { fail_write };
        let error = write_all(&mut writer, b"{}").unwrap_err();
        assert_eq!(
            error.to_string(),
            if fail_write { "write" } else { "flush" }
        );
    }
}

#[test]
fn concurrent_last_output_restores_previous_files() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first");
    let new = dir.path().join("new");
    let last = dir.path().join("last");
    fs::write(&first, "original").unwrap();
    let mut plan = Plan::default();
    plan.add(&first, vec![1], Policy::Backup(None));
    plan.add(&new, vec![2], Policy::Create);
    plan.add(&last, vec![3], Policy::Create);
    let staged = plan.stage().unwrap();
    fs::write(&last, "concurrent").unwrap();
    let error = publish(staged).unwrap_err();
    assert!(error.to_string().contains("last"));
    assert_eq!(fs::read(first).unwrap(), b"original");
    assert_eq!(fs::read(last).unwrap(), b"concurrent");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn interrupted_batch_restores_reports_and_summary() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("report.json");
    let conflict = dir.path().join("other.json");
    let summary = dir.path().join("dataset_summary.json");
    fs::write(&report, "prior report").unwrap();
    fs::write(&summary, "prior summary").unwrap();
    let mut plan = Plan::default();
    plan.add(&report, vec![1], Policy::Refresh);
    plan.add(&conflict, vec![2], Policy::Refresh);
    plan.add(&summary, vec![3], Policy::BatchSummary);
    let staged = plan.stage().unwrap();
    fs::write(&conflict, "concurrent").unwrap();
    assert!(publish(staged).is_err());
    assert_eq!(fs::read(report).unwrap(), b"prior report");
    assert_eq!(fs::read(summary).unwrap(), b"prior summary");
    assert_eq!(fs::read(conflict).unwrap(), b"concurrent");
}

#[test]
fn relative_in_place_alias_is_allowed_while_hard_link_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("sub");
    fs::create_dir(&sub).unwrap();
    let input = dir.path().join("in.bvec");
    fs::write(&input, "original").unwrap();
    let alias = sub.join("..").join("in.bvec");
    let inputs = vec![InputFile::of(&input).unwrap()];

    let mut allowed = Plan::new(&inputs);
    allowed.add(&alias, b"updated".to_vec(), Policy::Backup(Some(0)));
    let backups = allowed.commit().unwrap();
    assert_eq!(backups.len(), 1);
    assert_eq!(fs::read(&input).unwrap(), b"updated");
    assert_eq!(fs::read(&backups[0]).unwrap(), b"original");

    let hard = dir.path().join("hard.bvec");
    fs::hard_link(&input, &hard).unwrap();
    let mut blocked = Plan::new(&inputs);
    blocked.add(&hard, b"other".to_vec(), Policy::Backup(Some(0)));
    assert!(matches!(
        blocked.commit(),
        Err(Error::InvalidRepairRequest(_))
    ));
    assert_eq!(fs::read(&input).unwrap(), b"updated");
}

#[test]
fn empty_figures_dir_is_rejected() {
    let report = Report::new(crate::SchemeTable {
        directions: vec![[0.0, 0.0, 0.0]],
        bvals: vec![0.0],
    });
    let dest = Destinations {
        figures: Some(PathBuf::new()),
        ..Destinations::default()
    };
    assert!(matches!(
        dest.emit(&report, Plan::default()),
        Err(Error::InvalidRepairRequest(_))
    ));
}

#[test]
fn non_report_existing_output_preserves_error_variant() {
    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("out.bvec");
    let report_path = dir.path().join("report.json");
    fs::write(&existing, "original").unwrap();
    let report = Report::new(crate::SchemeTable {
        directions: vec![[0.0, 0.0, 0.0]],
        bvals: vec![0.0],
    });
    let mut plan = Plan::default();
    plan.add(&existing, b"updated".to_vec(), Policy::Create);
    let dest = Destinations {
        report: Some(report_path.clone()),
        ..Destinations::default()
    };
    let error = dest.emit(&report, plan).unwrap_err();
    assert!(matches!(error, Error::OutputExists { .. }), "{error}");
    assert!(!error.to_string().contains("report.json"), "{error}");
    assert_eq!(fs::read(&existing).unwrap(), b"original");
    assert!(!report_path.exists());
}
