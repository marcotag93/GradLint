use super::*;
use crate::{coherence_index, detect_flip_with_glyphs, fit_dti, FitConfig};

#[test]
fn direct_calls_reject_invalid_indices_masks_and_tables() {
    let mut table = scheme();
    let data = ArrayD::zeros(IxDyn(&[1, 1, 1, table.len()]));
    for (b0, shell) in [(0, table.len()), (table.len(), 1)] {
        assert!(fit_dti(&data, &table, &[b0], &[shell], FitConfig::default()).is_err());
    }
    assert!(fit_dti(&data, &table, &[1], &[1], FitConfig::default()).is_err());
    assert!(mean_for_volumes(&data, &[8], None).is_err());
    assert!(mean_for_volumes(&data, &[0], Some(&[])).is_err());
    assert!(detect_flip(&data, &table, Some(&[]), FlipConfig::default()).is_err());
    assert!(coherence_index([1; 3], &[[1.0; 3]], &[], CoherenceConfig::default()).is_err());
    let zero_step = CoherenceConfig { step: 0.0 };
    assert!(coherence_index([1; 3], &[[1.0; 3]], &[true], zero_step).is_err());
    table.directions.pop();
    assert!(fit_dti(&data, &table, &[0], &[7], FitConfig::default()).is_err());
    assert!(analyze(&table, ShellConfig::default(), AngularConfig::default()).is_err());
}

#[test]
fn full_rank_fit_and_ranking_follow_all_signed_permutations() {
    let truth = scheme();
    let data = crossing(11, &[[3.0, 1.0, 2.0], [1.0, -2.0, 3.0]], 1.5, &truth);
    let config = options().flip;
    let (base, reference) = detect_flip_with_glyphs(&data, &truth, None, config).unwrap();
    for candidate in all_candidates() {
        let stored = apply_transform(&truth, &candidate.matrix);
        let (result, glyphs) = detect_flip_with_glyphs(&data, &stored, None, config).unwrap();
        assert_eq!(glyphs.mask, reference.mask);
        for (a, b) in glyphs.field.fa.iter().zip(&reference.field.fa) {
            assert!((a - b).abs() < 1e-10);
        }
        assert!(same_convention(
            &result.best.matrix,
            &transpose(&candidate.matrix)
        ));
        for (a, b) in result.ranking.iter().zip(&base.ranking) {
            assert!((a.coherence - b.coherence).abs() < 1e-10);
        }
    }
}

#[test]
fn drift_uses_common_finite_voxels() {
    let mut data = ArrayD::ones(IxDyn(&[2, 1, 1, 2]));
    data[[0, 0, 0, 0]] = f32::NAN;
    data[[0, 0, 0, 1]] = 10.0;
    assert_eq!(mean_for_volumes(&data, &[0, 1], None).unwrap(), [1.0, 1.0]);
    data[[1, 0, 0, 1]] = f32::INFINITY;
    assert!(mean_for_volumes(&data, &[0, 1], None).is_err());
}

#[test]
fn distinct_ties_are_inconclusive_but_antipodes_are_equivalent() {
    use crate::{decide, CandidateScore, Decision};
    let score = |sign: f64, value: f64| CandidateScore {
        matrix: [[sign, 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        label: String::new(),
        is_identity: sign == 1.,
        coherence: value,
        n_samples: 10,
    };
    let mut twin = score(-1., 0.9);
    twin.matrix[1][1] = -1.;
    twin.matrix[2][2] = -1.;
    for value in [0., 0.9] {
        assert_eq!(
            decide(&[score(1., value), score(-1., value)], 0.02).0,
            Decision::Warn
        );
    }
    let ranking = [twin, score(1., 0.9), score(-1., 0.899)];
    assert_eq!(decide(&ranking, 0.02).0, Decision::Pass);
}

#[test]
fn rank_is_stable_across_shell_scales() {
    let mut table = scheme();
    for b in [100.0, 1000.0, 10000.0] {
        table.bvals[1..].fill(b);
        let data = ArrayD::ones(IxDyn(&[1, 1, 1, table.len()]));
        let shell = [1, 2, 3, 4, 5, 6, 7];
        assert!(fit_dti(&data, &table, &[0], &shell, FitConfig::default()).is_ok());
        assert!(matches!(
            fit_dti(&data, &table, &[], &shell, FitConfig::default()),
            Err(Error::DesignRank { rank: 6 })
        ));
    }
}

#[test]
fn coherence_ignores_nonfinite_eigenvectors() {
    let shape = [3, 1, 1];
    let v1 = [
        [f64::NAN, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [f64::INFINITY, 0.0, 0.0],
    ];
    let (score, samples) =
        coherence_index(shape, &v1, &[true, true, true], CoherenceConfig::default()).unwrap();
    assert!(score.is_finite());
    assert_eq!(score, 0.0);
    assert_eq!(samples, 0);
}

#[test]
fn format_percent_avoids_float_noise() {
    use crate::report::format_percent;

    assert_eq!(format_percent(0.02), "2");
    assert_eq!(format_percent(0.005), "0.5");
    assert_eq!(format_percent(0.07), "7");
    assert_eq!(format_percent(0.29), "29");
    assert_eq!(format_percent(0.000001), "0.0001");
    assert_eq!(format_percent(1e-9), "1e-7");
}

#[test]
fn handedness_conflict_dry_run_withholds_repair_proposal() {
    let (_truth, corrupted, data) = flip_case();
    let dir = tempdir().unwrap();
    let mut opts = options();
    opts.handedness_conflict = true;
    let spec = RepairSpec {
        bvec: dir.path().join("out.bvec"),
        bval: dir.path().join("out.bval"),
        mrtrix: None,
        provenance: None,
        dry_run: true,
        in_place: false,
        force_repair: true,
        apply_repair: false,
        frame: None,
    };
    let out =
        audit_requested(&corrupted, Some(&data), None, Vec::new(), opts, Some(&spec)).unwrap();
    assert_eq!(out.report.status, Status::Warn);
    assert_eq!(out.report.exit_code(), 3);
    assert!(out.report.repair.is_none());
    assert!(out.repaired.is_none());
    assert!(!spec.bvec.exists());
}

#[test]
fn amplitude_block_withholds_repair_above_majority_only() {
    let (_truth, corrupted, data) = flip_case();
    // 7 non-b0 directions: 3/7 <= 50% allows repair, 4/7 > 50% withholds repair.
    let mut half_or_less = corrupted.clone();
    for d in &mut half_or_less.directions[1..=3] {
        *d = [d[0] * 0.5, d[1] * 0.5, d[2] * 0.5];
    }
    let mut above_half = half_or_less.clone();
    above_half.directions[4] = [
        above_half.directions[4][0] * 0.5,
        above_half.directions[4][1] * 0.5,
        above_half.directions[4][2] * 0.5,
    ];

    let dir = tempdir().unwrap();
    let spec = |dry_run: bool, force_repair: bool| RepairSpec {
        bvec: dir.path().join("out.bvec"),
        bval: dir.path().join("out.bval"),
        mrtrix: None,
        provenance: Some(dir.path().join("prov.json")),
        dry_run,
        in_place: false,
        force_repair,
        apply_repair: true,
        frame: None,
    };

    // <= 50% non-unit: normal FLAG dry-run proposal (not amplitude-blocked).
    let ok = audit_requested(
        &half_or_less,
        Some(&data),
        None,
        Vec::new(),
        options(),
        Some(&spec(true, false)),
    )
    .unwrap();
    assert!(!ok.report.flip.as_ref().unwrap().evidence.amplitude_blocked);
    assert!(ok.report.repair.is_some());

    // > 50% non-unit: FLAG, WARN, dry-run, and glyph paths all withhold repair.
    for (dry_run, margin) in [(false, 0.02), (false, 1.0), (true, 0.02)] {
        let mut opts = options();
        opts.flip.margin_threshold = margin;
        let s = spec(dry_run, true);
        let (out, _glyphs) =
            audit_requested_with_glyphs(&above_half, &data, None, Vec::new(), opts, Some(&s))
                .unwrap();
        let flip = out.report.flip.as_ref().unwrap();
        assert_eq!(out.report.status, Status::Warn);
        assert_eq!(out.report.exit_code(), 3);
        assert_eq!(
            flip.decision,
            if margin < 1.0 {
                Decision::Flag
            } else {
                Decision::Warn
            }
        );
        assert!(flip.evidence.amplitude_blocked);
        assert!(out.report.repair.is_none());
        assert!(out.repaired.is_none());
        assert!(!s.bvec.exists() && !s.provenance.unwrap().exists());
    }

    // --strict still hard-errors on amplitude-encoded tables.
    let mut strict = options();
    strict.strict = true;
    assert!(matches!(
        audit_requested(
            &above_half,
            Some(&data),
            None,
            Vec::new(),
            strict,
            Some(&spec(false, true)),
        ),
        Err(Error::AmplitudeEncoded(_))
    ));

    // detect-flip remains diagnostic.
    let diag = detect(&above_half, &data, None, Vec::new(), options()).unwrap();
    assert_eq!(diag.status, Status::Flag);
    assert!(!diag.flip.as_ref().unwrap().evidence.amplitude_blocked);
}

#[test]
fn coherence_bits_and_threshold_are_independent_of_thread_count() {
    use crate::{decide, Decision};

    let shape = [13, 11, 9];
    let field: Vec<_> = (0..1287)
        .map(|i| {
            let angle = i as f64 * 0.013;
            [angle.sin(), angle.cos(), 0.0]
        })
        .collect();
    let mask: Vec<_> = (0..field.len()).map(|i| i % 7 != 0).collect();
    let table = scheme();
    let data = crossing(13, &[[3., 1., 2.], [1., -2., 3.]], 2., &table);
    let flipped = flip_x(&table);
    let run = || {
        let config = options();
        let (score, count) = coherence_index(shape, &field, &mask, config.flip.coherence).unwrap();
        let report = audit(&flipped, Some(&data), None, vec![], config).unwrap();
        let flip = report.flip.unwrap();
        assert!(flip.n_wm_voxels > 256);
        let edge = flip.relative_margin;
        for (threshold, expected) in [
            (edge.next_down(), Decision::Flag),
            (edge, Decision::Flag),
            (edge.next_up(), Decision::Warn),
        ] {
            assert_eq!(decide(&flip.ranking, threshold).0, expected);
        }
        let bits: Vec<_> = flip
            .ranking
            .iter()
            .map(|row| (row.label.clone(), row.coherence.to_bits(), row.n_samples))
            .collect();
        (
            score.to_bits(),
            count,
            bits,
            flip.margin.to_bits(),
            edge.to_bits(),
        )
    };
    let reference = run();
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(pool.install(run), reference);
    }
}

#[test]
fn selective_read_preserves_full_audit_and_glyphs() {
    let dir = tempdir().unwrap();
    let mut table = scheme();
    for i in 1..8 {
        table.directions.insert(2 * i, table.directions[2 * i - 1]);
        table.bvals.insert(2 * i, 2000.0);
    }
    table.directions.push([0.0; 3]);
    table.bvals.push(0.0);
    let mut data = crossing(11, &[[3.0, 1.0, 2.0], [1.0, -2.0, 3.0]], 1.5, &table);
    data[[0, 0, 0, 0]] = f32::NAN;
    data[[5, 5, 5, 15]] = 900.0;
    let mut mask = vec![true; 11 * 11 * 11];
    mask[0] = false;
    for name in ["dwi.nii", "dwi.nii.gz"] {
        let path = dir.path().join(name);
        nifti::writer::WriterOptions::new(&path)
            .write_nifti(&data)
            .unwrap();
        for working_shell in [None, Some(2000.0)] {
            let opts = AuditOptions {
                working_shell,
                ..options()
            };
            let (loaded, info, _) = read_dwi(&path, &table, opts).unwrap();
            assert_eq!(info.shape, data.shape());
            assert_eq!(loaded.array().shape()[3], 9);
            for selection in [None, Some(mask.as_slice())] {
                let (mut reference, glyphs) =
                    audit_with_glyphs(&table, &data, selection, vec![], opts).unwrap();
                let (report, _, actual) =
                    audit_timed_with_glyphs(&table, &loaded, selection, vec![], opts).unwrap();
                reference.timestamp.clone_from(&report.timestamp);
                assert_eq!(report, reference);
                assert_eq!(actual.field.n_nonfinite, 1);
                assert_eq!(actual, glyphs);
            }
        }
    }
}

#[test]
fn experimental_physical_step_validates_and_disables_repair() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(validate_step_mm(None, Some(bad)).is_err());
    }
    assert!(validate_step_mm(Some(2.0), Some(4.0)).is_err());
    assert!(validate_step_mm(None, Some(4.0)).is_ok());

    let info = affine([-1.0, 1.0, 4.0]);
    let mut dest = Destinations {
        dwi: Some(PathBuf::from("dwi.nii")),
        ..Destinations::default()
    };
    let mut opts = AuditOptions::default();
    assert!(dest
        .detection_geometry(
            &mut opts,
            &info,
            GradientFrame::Fsl,
            None,
            Some(f64::from_bits(1)),
        )
        .is_err());
    assert!(opts.flip.step_axes.is_none());

    dest.detection_geometry(&mut opts, &info, GradientFrame::Fsl, None, Some(4.0))
        .unwrap();
    assert_eq!(opts.flip.step_axes, Some([4.0, 4.0, 1.0]));
    let image = dest.image.as_ref().unwrap();
    assert_eq!(image.step_voxels, None);
    assert_eq!(image.step_mm, Some(4.0));
    let json = serde_json::to_string(image).unwrap();
    assert!(!json.contains("step_voxels") && json.contains("\"step_mm\":4.0"));
    assert_eq!(
        serde_json::from_str::<crate::io::provenance::ImageContext>(&json).unwrap(),
        *image
    );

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
    let err = audit_requested(&corrupted, None, None, vec![], opts, Some(&spec)).unwrap_err();
    assert!(matches!(err, Error::InvalidRepairRequest(_)));
    assert!(!spec.bvec.exists());

    let report = detect(&corrupted, &data, None, vec![], opts).unwrap();
    assert!(report
        .notes
        .iter()
        .any(|note| note.contains("Experimental physical stepping")));
}

fn write_nifti_header_only(
    path: &std::path::Path,
    shape: &[u16],
    srow: Option<[[f32; 4]; 3]>,
    qform: Option<(f32, [f32; 3])>,
    pixdim: [f32; 3],
) {
    let mut hdr = [0u8; 352];
    hdr[0..4].copy_from_slice(&348i32.to_le_bytes());
    let mut dims = [1i16; 8];
    dims[0] = shape.len() as i16;
    for (i, &d) in shape.iter().enumerate() {
        dims[i + 1] = d as i16;
    }
    for (i, d) in dims.iter().enumerate() {
        hdr[40 + 2 * i..42 + 2 * i].copy_from_slice(&d.to_le_bytes());
    }
    hdr[70..72].copy_from_slice(&16i16.to_le_bytes()); // float32
    hdr[72..74].copy_from_slice(&32i16.to_le_bytes()); // bitpix
    let qfac = qform.map_or(1.0, |(f, _)| f);
    let pix = [qfac, pixdim[0], pixdim[1], pixdim[2], 1.0, 0.0, 0.0, 0.0];
    for (i, v) in pix.iter().enumerate() {
        hdr[76 + 4 * i..80 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    hdr[108..112].copy_from_slice(&352.0f32.to_le_bytes());
    hdr[112..116].copy_from_slice(&1.0f32.to_le_bytes());
    hdr[123] = 2; // mm
    if let Some((_, quatern)) = qform {
        hdr[252..254].copy_from_slice(&1i16.to_le_bytes());
        for (i, v) in quatern.iter().enumerate() {
            hdr[256 + 4 * i..260 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(srow) = srow {
        hdr[254..256].copy_from_slice(&1i16.to_le_bytes());
        for (r, offset) in [280usize, 296, 312].into_iter().enumerate() {
            for c in 0..4 {
                hdr[offset + 4 * c..offset + 4 * c + 4].copy_from_slice(&srow[r][c].to_le_bytes());
            }
        }
    }
    hdr[344..348].copy_from_slice(b"n+1\0");
    std::fs::write(path, hdr).unwrap();
}

#[test]
fn recompute_bval_cross_format_uses_header_only_and_enforces_f09() {
    use crate::io::provenance::Provenance;
    use crate::io::source::Source;

    let dir = tempdir().unwrap();
    let fsl_vec = dir.path().join("in.bvec");
    let fsl_val = dir.path().join("in.bval");
    std::fs::write(&fsl_vec, "0 0.6 -0.3\n0 -0.8 0.4\n0 0 0\n").unwrap();
    std::fs::write(&fsl_val, "0 1000 1000\n").unwrap();

    // Header-only 4-D NIfTI (0 payload bytes, declaring a large 128x128x80x3 grid)
    // with divergent positive-determinant affine diag(-2, -2, 2).
    let dwi = dir.path().join("divergent.nii");
    let div_srow = [
        [-2.0, 0.0, 0.0, 0.0],
        [0.0, -2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ];
    let rad_srow = [
        [-2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ];
    write_nifti_header_only(&dwi, &[128, 128, 80, 3], Some(div_srow), None, [2.0; 3]);

    let shell = ShellConfig::default();
    let out_grad = dir.path().join("out.b");
    let prov_path = dir.path().join("prov.json");
    let out = recompute_from_source(
        Source::Fsl(&fsl_vec, &fsl_val),
        shell,
        RecomputeRequest {
            out_grad: Some(out_grad.clone()),
            dwi: Some(dwi.clone()),
            provenance: Some(prov_path.clone()),
            ..RecomputeRequest::default()
        },
    )
    .unwrap();
    assert!(out
        .summary
        .notes
        .iter()
        .any(|n| n.contains("FSL and world frames diverge")));
    // R = diag(-1, -1, 1), A_f = diag(-1, 1, 1) => to_world = R·A_f = diag(1, -1, 1).
    let emitted = mrtrix::read(&out_grad).unwrap();
    assert_eq!(emitted.bvals, vec![0.0, 1000.0, 250.0]);
    assert_eq!(emitted.directions[0], [0.0, 0.0, 0.0]);
    assert!((emitted.directions[1][0] - 0.6).abs() < 1e-6);
    assert!((emitted.directions[1][1] - 0.8).abs() < 1e-6);
    assert!((emitted.directions[2][0] - (-0.6)).abs() < 1e-6);
    assert!((emitted.directions[2][1] - (-0.8)).abs() < 1e-6);
    let prov: Provenance =
        serde_json::from_str(&std::fs::read_to_string(&prov_path).unwrap()).unwrap();
    let fp = prov.frame.unwrap();
    assert_eq!(fp.input_format, "fsl");
    assert!(fp.frames_divergent);
    assert!(!fp.emitted_fsl && fp.emitted_mrtrix);
    assert_eq!(fp.affine_determinant_sign, 1.0);

    // 3-D and 4-D singleton headers also work for amplitude-encoded World -> FSL.
    let in_world = dir.path().join("in.b");
    // Input raw FSL directions mapped to world via to_world = diag(1, -1, 1):
    // [0,0,0] b=0, [0.6, 0.8, 0] b=1000, [-0.3, -0.4, 0] b=1000.
    std::fs::write(&in_world, "0 0 0 0\n0.6 0.8 0 1000\n-0.3 -0.4 0 1000\n").unwrap();
    for (name, shape) in [
        ("ref3d.nii", &[128u16, 128, 80][..]),
        ("ref4d1.nii", &[128u16, 128, 80, 1][..]),
    ] {
        let ref_img = dir.path().join(name);
        write_nifti_header_only(&ref_img, shape, Some(div_srow), None, [2.0; 3]);
        let rt_vec = dir.path().join(format!("{name}.bvec"));
        let rt_val = dir.path().join(format!("{name}.bval"));
        recompute_from_source(
            Source::World(&in_world),
            shell,
            RecomputeRequest {
                out_bvec: Some(rt_vec.clone()),
                out_bval: Some(rt_val.clone()),
                dwi: Some(ref_img),
                ..RecomputeRequest::default()
            },
        )
        .unwrap();
        let rt = fsl::read(&rt_vec, &rt_val).unwrap();
        assert_eq!(rt.bvals, vec![0.0, 1000.0, 250.0]);
        assert_eq!(rt.directions[0], [0.0, 0.0, 0.0]);
        assert!((rt.directions[1][0] - 0.6).abs() < 1e-6);
        assert!((rt.directions[1][1] - (-0.8)).abs() < 1e-6);
        assert!((rt.directions[2][0] - (-0.6)).abs() < 1e-6);
        assert!((rt.directions[2][1] - 0.8).abs() < 1e-6);
    }

    // 4-D volume count mismatch rejected.
    let bad_count = dir.path().join("bad_count.nii");
    write_nifti_header_only(&bad_count, &[8, 8, 8, 5], Some(rad_srow), None, [2.0; 3]);
    assert!(matches!(
        recompute_from_source(
            Source::Fsl(&fsl_vec, &fsl_val),
            shell,
            RecomputeRequest {
                out_grad: Some(dir.path().join("nope.b")),
                dwi: Some(bad_count),
                ..RecomputeRequest::default()
            },
        ),
        Err(Error::VolumeCountMismatch { .. })
    ));

    // F09 handedness conflict rejected on cross-format (even dry-run), allowed on same-format.
    let conflict = dir.path().join("conflict.nii");
    write_nifti_header_only(
        &conflict,
        &[8, 8, 8, 3],
        Some(rad_srow),
        Some((1.0, [0.0; 3])),
        [2.0; 3],
    );
    for dry_run in [false, true] {
        assert!(matches!(
            recompute_from_source(
                Source::Fsl(&fsl_vec, &fsl_val),
                shell,
                RecomputeRequest {
                    out_grad: Some(dir.path().join("blocked.b")),
                    dwi: Some(conflict.clone()),
                    dry_run,
                    ..RecomputeRequest::default()
                },
            ),
            Err(Error::InvalidRepairRequest(_))
        ));
    }
    assert!(recompute_from_source(
        Source::Fsl(&fsl_vec, &fsl_val),
        shell,
        RecomputeRequest {
            out_bvec: Some(dir.path().join("same.bvec")),
            out_bval: Some(dir.path().join("same.bval")),
            dwi: Some(conflict),
            ..RecomputeRequest::default()
        },
    )
    .is_ok());

    // F02: --dwi is protected against output or provenance overwrites.
    let before = std::fs::read(&dwi).unwrap();
    assert!(recompute_from_source(
        Source::Fsl(&fsl_vec, &fsl_val),
        shell,
        RecomputeRequest {
            out_grad: Some(dwi.clone()),
            dwi: Some(dwi.clone()),
            ..RecomputeRequest::default()
        },
    )
    .is_err());
    assert!(recompute_from_source(
        Source::Fsl(&fsl_vec, &fsl_val),
        shell,
        RecomputeRequest {
            out_grad: Some(dir.path().join("ok2.b")),
            dwi: Some(dwi.clone()),
            provenance: Some(dwi.clone()),
            ..RecomputeRequest::default()
        },
    )
    .is_err());
    assert_eq!(std::fs::read(&dwi).unwrap(), before);
}

#[test]
fn signal_qc_clamps_negative_b0_for_otsu_and_skips_collapsed_shell_inversion() {
    use crate::report::Check;

    let table = scheme();
    let mut data = crossing(11, &[[3.0, 1.0, 2.0], [1.0, -2.0, 3.0]], 1.5, &table);
    for v in data.iter_mut() {
        if *v == 0.0 {
            *v = 1.0;
        }
    }
    // Single negative artifact voxel in background must not pull Otsu cut below 0.
    data[[0, 0, 0, 0]] = -10_000.0;
    let report = audit(&table, Some(&data), None, vec![], options()).unwrap();
    assert_eq!(
        report.checks.as_ref().unwrap().signal_bvalue,
        Check::Executed(Status::Pass)
    );
    assert!(report.signal_bvalue.as_ref().unwrap().findings.is_empty());

    // Collapsed lower shell (median 0) must flag signal_collapse, not shell_inversion.
    let mut multi = table.clone();
    multi.directions.extend_from_slice(&table.directions[1..]);
    multi.bvals.extend([3000.0; 7]);
    let mut mdata = crossing(11, &[[3.0, 1.0, 2.0], [1.0, -2.0, 3.0]], 1.5, &multi);
    for t in 1..8 {
        mdata.slice_mut(ndarray::s![.., .., .., t]).fill(0.0);
    }
    let opts = AuditOptions {
        working_shell: Some(3000.0),
        ..options()
    };
    let collapsed = audit(&multi, Some(&mdata), None, vec![], opts).unwrap();
    let findings = &collapsed.signal_bvalue.as_ref().unwrap().findings;
    assert!(findings.iter().any(|f| f.code == "signal_collapse"));
    assert!(!findings.iter().any(|f| f.code == "shell_inversion"));
}
