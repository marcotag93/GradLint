fn gzip(bytes: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn rejects_invalid_gzip_sizes_before_inflation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.nii.gz");
    let bytes = fixture(16, false, false, 1.);
    let reject = |compressed: &[u8]| {
        std::fs::write(&path, compressed).unwrap();
        assert!(read_volume(&path).is_err());
    };
    for bits in [-8_i16, 0, 8] {
        let mut bad = bytes.clone();
        bad[72..74].copy_from_slice(&bits.to_le_bytes());
        reject(&gzip(&bad));
    }
    for offset in [-1., 347., f32::NAN, f32::INFINITY, f32::MAX, 512.] {
        let mut bad = bytes.clone();
        bad[108..112].copy_from_slice(&offset.to_le_bytes());
        reject(&gzip(&bad));
    }
    for size in [0_i16, -1, i16::MAX] {
        let mut bad = bytes.clone();
        bad[40..42].copy_from_slice(&7_i16.to_le_bytes());
        for dim in bad[42..56].as_chunks_mut::<2>().0 {
            dim.copy_from_slice(&size.to_le_bytes());
        }
        reject(&gzip(&bad));
    }
    reject(&gzip(&bytes[..bytes.len() - 1]));
    let compressed = gzip(&bytes);
    reject(&compressed[..compressed.len() - 1]);
}

#[test]
fn gzip_matches_reference_with_extensions_scaling_and_trailing_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vol.nii.gz");
    for big_endian in [true, false] {
        for extension in [true, false] {
            let bytes = fixture(4, big_endian, extension, -2.5);
            let mut compressed = gzip(&bytes);
            for _ in 0..2 {
                std::fs::write(&path, &compressed).unwrap();
                let reference = ReaderOptions::new().read_file(&path).unwrap();
                let (data, info) = read_volume_with_info(&path).unwrap();
                assert_eq!(info, from_header(reference.header()).unwrap());
                assert_eq!(data, reference.into_volume().into_ndarray::<f32>().unwrap());
                compressed.extend_from_slice(&[0; 8]);
            }
        }
    }
}

#[test]
fn incompatible_headers_fail_before_missing_payload() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = fixture(4, false, false, 1.);
    let mut grid = from_header(&NiftiHeader::from_reader(&bytes[..]).unwrap()).unwrap();
    grid.shape[0] += 1;
    let table = crate::GradientTable::new(vec![[1., 0., 0.]; 3], vec![1000.; 3]).unwrap();
    for (name, header) in [
        ("bad.nii", bytes[..352].to_vec()),
        ("bad.nii.gz", gzip(&bytes[..352])),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, header).unwrap();
        assert!(matches!(read_grid_mask(&path, &grid),
            Err(Error::InvalidParameter(message)) if message.contains("mask grid mismatch")));
        assert!(matches!(
            crate::pipeline::read_dwi(&path, &table, Default::default()),
            Err(Error::VolumeCountMismatch {
                gradients: 3,
                volumes: 2
            })
        ));
    }
}

#[test]
fn selective_read_preserves_scaling_and_checks_skipped_tail() {
    let dir = tempfile::tempdir().unwrap();
    let table = crate::GradientTable::new(vec![[1., 0., 0.]; 2], vec![1000., 2000.]).unwrap();
    for big_endian in [true, false] {
        let bytes = fixture(4, big_endian, true, -2.5);
        for name in ["image.nii", "image.nii.gz"] {
            let path = dir.path().join(name);
            let write = |raw: &[u8]| {
                let payload = if name.ends_with("gz") {
                    gzip(raw)
                } else {
                    raw.to_vec()
                };
                std::fs::write(&path, payload).unwrap();
            };
            write(&bytes);
            let (loaded, _, _) =
                crate::pipeline::read_dwi(&path, &table, Default::default()).unwrap();
            assert_eq!(
                loaded.array().index_axis(Axis(3), 0),
                read_volume(&path).unwrap().index_axis(Axis(3), 0)
            );
            write(&bytes[..bytes.len() - 1]);
            assert!(crate::pipeline::read_dwi(&path, &table, Default::default()).is_err());
        }
    }
}

#[test]
fn uncompressed_single_shell_and_mask_validate_offset_bitpix_and_eof() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.nii");
    let bytes = fixture(16, false, false, 1.);
    let grid = from_header(&NiftiHeader::from_reader(&bytes[..]).unwrap()).unwrap();
    let table = crate::GradientTable::new(vec![[1., 0., 0.]; 2], vec![1000., 1000.]).unwrap();
    let reject = |raw: &[u8]| {
        std::fs::write(&path, raw).unwrap();
        assert!(crate::pipeline::read_dwi(&path, &table, Default::default()).is_err());
        assert!(read_grid_mask(&path, &grid).is_err());
    };
    for offset in [-1., 347., f32::NAN, 512.] {
        let mut bad = bytes.clone();
        bad[108..112].copy_from_slice(&offset.to_le_bytes());
        reject(&bad);
    }
    for bits in [-8_i16, 0, 8] {
        let mut bad = bytes.clone();
        bad[72..74].copy_from_slice(&bits.to_le_bytes());
        reject(&bad);
    }
    reject(&bytes[..bytes.len() - 1]);
}
