#[test]
fn indexes_each_directory_once_for_multiple_acquisitions() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let folder = root.join("sub-01/ses-01/dwi");
    fs::create_dir_all(&folder).unwrap();
    fs::write(root.join("dwi.bval"), "").unwrap();
    for acq in ["a", "b"] {
        fs::write(root.join(format!("acq-{acq}_dwi.bvec")), "").unwrap();
        for run in 1..=4 {
            let name = format!("sub-01_ses-01_acq-{acq}_run-{run}_dwi.nii");
            fs::write(folder.join(name), "").unwrap();
        }
    }
    let mut visited = HashSet::new();
    let inventory = inventory_with(root, |dir| {
        assert!(visited.insert(dir.to_owned()));
        fs::read_dir(dir)
    })
    .unwrap();
    assert_eq!(visited.len(), 4);
    assert_eq!(inventory.entries.len(), 8);
    for (_, entry) in inventory.entries {
        assert_eq!(entity(&entry.dwi, "acq-"), entity(&entry.bvec, "acq-"));
    }
}

#[test]
fn local_override_ignores_ancestor_bvec_ambiguity_and_rejects_empty_entity_keys() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("dwi.bvec"), "").unwrap();
    fs::write(root.join("acq-a_dwi.bvec"), "").unwrap();
    fs::write(root.join("dwi.bval"), "").unwrap();
    fs::write(root.join("dwi.json"), "{}").unwrap();
    fs::write(root.join("acq-a_acq-a_dwi.bval"), "").unwrap();

    let sub1 = root.join("sub-01/dwi");
    fs::create_dir_all(&sub1).unwrap();
    fs::write(sub1.join("sub-01_acq-a_dwi.nii"), "").unwrap();
    fs::write(sub1.join("sub-01_acq-a_dwi.bvec"), "").unwrap();

    let sub2 = root.join("sub-02/dwi");
    fs::create_dir_all(&sub2).unwrap();
    fs::write(sub2.join("sub-02_acq-a_dwi.nii"), "").unwrap();

    let sub3 = root.join("sub-03/dwi");
    fs::create_dir_all(&sub3).unwrap();
    fs::write(sub3.join("sub-03_-bad_dwi.nii"), "").unwrap();

    let inv = inventory(root).unwrap();
    assert_eq!(inv.entries.len(), 1);
    assert!(inv.entries[0].1.bvec.ends_with("sub-01_acq-a_dwi.bvec"));
    assert!(inv.entries[0].1.bval.ends_with("dwi.bval"));
    assert_eq!(inv.entries[0].1.sidecars.len(), 1);
    assert_eq!(inv.skipped.len(), 2);
    assert!(inv.skipped[0]["reason"]
        .as_str()
        .unwrap()
        .contains("Ambiguous"));
    assert!(inv.skipped[1]["reason"]
        .as_str()
        .unwrap()
        .contains("Invalid or repeated"));
}
