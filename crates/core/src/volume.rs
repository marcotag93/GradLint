//! NIfTI header inspection: shape, voxel sizes, affine, and handedness.

use std::path::Path;
use std::time::{Duration, Instant};

use ndarray::{ArrayD, Axis};
use nifti::{InMemNiftiVolume, IntoNdArray, NiftiHeader, NiftiObject, ReaderOptions};
use rayon::prelude::*;

use crate::error::{Error, Result};

/// Acquisition-frame handedness, derived from the affine determinant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handedness {
    /// Negative spatial determinant.
    Radiological,
    /// Positive spatial determinant.
    Neurological,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineSource {
    Sform,
    Qform,
}

/// Geometry extracted from a NIfTI header.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeInfo {
    /// Effective volume shape (without the leading dimensionality entry).
    pub shape: Vec<usize>,
    /// Voxel sizes along the first three axes (mm).
    pub voxel_sizes: [f64; 3],
    /// Voxel-to-world affine (4x4, row-major).
    pub affine: [[f64; 4]; 4],
    /// Number of DWI volumes (4th dimension, or 1 if 3-D).
    pub num_volumes: usize,
    pub source: AffineSource,
    pub handedness_conflict: bool,
}

impl VolumeInfo {
    /// Determinant of the 3x3 spatial part of the affine.
    #[must_use]
    pub fn spatial_determinant(&self) -> f64 {
        let a = &self.affine;
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }

    /// Frame handedness from the sign of the spatial determinant.
    #[must_use]
    pub fn handedness(&self) -> Handedness {
        if self.spatial_determinant() < 0.0 {
            Handedness::Radiological
        } else {
            Handedness::Neurological
        }
    }
}

/// Read geometry from a NIfTI file header. Volume data is not loaded.
pub fn read_header<P: AsRef<Path>>(path: P) -> Result<VolumeInfo> {
    let header = NiftiHeader::from_file(path)?;
    from_header(&header)
}

fn from_header(header: &NiftiHeader) -> Result<VolumeInfo> {
    let dim = header.dim()?;
    let shape: Vec<usize> = dim.iter().map(|&d| d as usize).collect();
    let num_volumes = if shape.len() >= 4 { shape[3] } else { 1 };
    let unit = match header.xyzt_units & 7 {
        0 | 2 => 1.0,
        1 => 1000.0,
        3 => 0.001,
        code => {
            return Err(Error::InvalidParameter(format!(
                "invalid NIfTI spatial units {code}"
            )))
        }
    };
    let scales = [header.pixdim[1], header.pixdim[2], header.pixdim[3]];
    if scales.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(Error::InvalidParameter("invalid NIfTI voxel sizes".into()));
    }
    let qform = if header.qform_code > 0 {
        if !matches!(header.pixdim[0], -1.0 | 0.0 | 1.0) {
            return Err(Error::InvalidParameter("invalid qform qfac".into()));
        }
        let quaternion = [header.quatern_b, header.quatern_c, header.quatern_d];
        if quaternion
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            > 1.0 + 1e-6
        {
            return Err(Error::InvalidParameter("invalid qform quaternion".into()));
        }
        let q = qform_affine(header);
        validate_affine(&q)?;
        Some(q)
    } else {
        None
    };
    let (source, mut affine) = if header.sform_code > 0 {
        (AffineSource::Sform, sform_affine(header))
    } else if let Some(q) = qform {
        (AffineSource::Qform, q)
    } else {
        return Err(Error::InvalidParameter(
            "unknown orientation: missing sform and qform".into(),
        ));
    };
    for row in &mut affine[..3] {
        for v in row {
            *v *= unit;
        }
    }
    let mut voxel_sizes = validate_affine(&affine)?;
    for (size, declared) in voxel_sizes.iter_mut().zip(scales) {
        let mm = f64::from(declared) * unit;
        if (*size - mm).abs() <= 1e-6 * mm {
            *size = mm;
        }
    }
    let mut info = VolumeInfo {
        shape,
        voxel_sizes,
        affine,
        num_volumes,
        source,
        handedness_conflict: false,
    };
    info.handedness_conflict =
        qform.is_some() && (info.spatial_determinant() < 0.0) != (header.pixdim[0] < 0.0);
    Ok(info)
}

fn validate_affine(affine: &[[f64; 4]; 4]) -> Result<[f64; 3]> {
    use nalgebra::Matrix3;
    if affine.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter("non-finite NIfTI affine".into()));
    }
    let mut rotation = Matrix3::from_fn(|i, j| affine[i][j]);
    let mut scales = [0.0; 3];
    for (mut column, scale) in rotation.column_iter_mut().zip(&mut scales) {
        *scale = column.norm();
        if *scale < 1e-9 {
            return Err(Error::InvalidParameter(
                "zero or degenerate NIfTI affine column".into(),
            ));
        }
        column /= *scale;
    }
    if rotation.determinant().abs() < 1e-6 {
        return Err(Error::InvalidParameter("singular NIfTI affine".into()));
    }
    if (rotation.transpose() * rotation - Matrix3::identity()).amax() > 1e-5 {
        return Err(Error::InvalidParameter(
            "NIfTI affine has shear (non-orthogonal axes)".into(),
        ));
    }
    Ok(scales)
}

fn sform_affine(h: &NiftiHeader) -> [[f64; 4]; 4] {
    let row = |r: [f32; 4]| [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64];
    [
        row(h.srow_x),
        row(h.srow_y),
        row(h.srow_z),
        [0.0, 0.0, 0.0, 1.0],
    ]
}

// NIfTI-1 qform: rotation from unit quaternion (b, c, d), scaled by voxel
// sizes with the qfac sign on the z column (see nifti1.h).
fn qform_affine(h: &NiftiHeader) -> [[f64; 4]; 4] {
    let (mut b, mut c, mut d) = (h.quatern_b as f64, h.quatern_c as f64, h.quatern_d as f64);
    let residual = 1.0 - (b * b + c * c + d * d);
    let a = if residual < 1e-7 {
        let length = (1.0 - residual).sqrt();
        b /= length;
        c /= length;
        d /= length;
        0.0
    } else {
        residual.sqrt()
    };
    let r = [
        [
            a * a + b * b - c * c - d * d,
            2.0 * (b * c - a * d),
            2.0 * (b * d + a * c),
        ],
        [
            2.0 * (b * c + a * d),
            a * a + c * c - b * b - d * d,
            2.0 * (c * d - a * b),
        ],
        [
            2.0 * (b * d - a * c),
            2.0 * (c * d + a * b),
            a * a + d * d - b * b - c * c,
        ],
    ];
    let (dx, dy, dz) = (h.pixdim[1] as f64, h.pixdim[2] as f64, h.pixdim[3] as f64);
    let qfac = if h.pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    [
        [
            r[0][0] * dx,
            r[0][1] * dy,
            r[0][2] * dz * qfac,
            h.quatern_x as f64,
        ],
        [
            r[1][0] * dx,
            r[1][1] * dy,
            r[1][2] * dz * qfac,
            h.quatern_y as f64,
        ],
        [
            r[2][0] * dx,
            r[2][1] * dy,
            r[2][2] * dz * qfac,
            h.quatern_z as f64,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn open_object(path: &Path) -> Result<(NiftiHeader, InMemNiftiVolume)> {
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
    {
        let object = ReaderOptions::new().read_file(path)?;
        return Ok((object.header().clone(), object.into_volume()));
    }
    open_checked(path, &mut [], |_| Ok(Vec::new()))
}

fn open_checked(
    path: &Path,
    samples: &mut [Vec<f32>],
    mut select: impl FnMut(&NiftiHeader) -> Result<Vec<usize>>,
) -> Result<(NiftiHeader, InMemNiftiVolume)> {
    use std::io::{self, BufReader, Read};

    let mut file = BufReader::new(std::fs::File::open(path)?);
    let gzip = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let (header, stream) = if gzip {
        let mut stream = flate2::read::GzDecoder::new(&mut file);
        (NiftiHeader::from_reader(&mut stream)?, Some(stream))
    } else {
        (NiftiHeader::from_reader(&mut file)?, None)
    };
    if header.magic != *b"n+1\0" {
        let indices = select(&header)?;
        let object = ReaderOptions::new().read_file(path)?;
        return compact(
            object.header().clone(),
            object.into_volume(),
            &indices,
            samples,
        );
    }
    let indices = select(&header)?;
    let len = uncompressed_len(&header)?;
    let offset = payload_offset(&header);
    if let Some(mut stream) = stream {
        let compressed_len = stream.get_ref().get_ref().metadata()?.len();
        // DEFLATE can emit at most 258 bytes per two bits.
        if len as u64 > compressed_len.saturating_mul(1032) {
            return Err(nifti::NiftiError::BadVolumeSize.into());
        }
        #[cfg(feature = "libdeflate")]
        if let Some(result) =
            open_object_libdeflate(stream.get_mut(), &header, len, &indices, samples)?
        {
            return Ok(result);
        }
        let gap = offset as u64 - 348;
        if io::copy(&mut stream.by_ref().take(gap), &mut io::sink())? != gap {
            return Err(nifti::NiftiError::BadVolumeSize.into());
        }
        let result = if indices.is_empty() {
            let volume = InMemNiftiVolume::from_reader(&mut stream, &header)?;
            (header, volume)
        } else {
            let stride = (len - offset) / header.dim[4] as usize;
            let mut bytes = selected_buffer(stride, indices.len())?;
            read_series(&mut stream, &header, stride, &indices, &mut bytes, samples)?;
            selected_volume(header, bytes, indices.len())?
        };
        let _ = stream.read(&mut [0])?;
        return Ok(result);
    }
    use std::io::{Seek, SeekFrom};
    if file.get_ref().metadata()?.len() < len as u64 {
        return Err(nifti::NiftiError::BadVolumeSize.into());
    }
    if indices.is_empty() {
        file.seek(SeekFrom::Start(offset as u64))?;
        let volume = InMemNiftiVolume::from_reader(file, &header)?;
        return Ok((header, volume));
    }
    let stride = (len - offset) / header.dim[4] as usize;
    let mut bytes = selected_buffer(stride, indices.len())?;
    if samples.is_empty() {
        for &index in &indices {
            file.seek(SeekFrom::Start((offset + index * stride) as u64))?;
            append_volume(&mut file, stride, &mut bytes)?;
        }
    } else {
        file.seek(SeekFrom::Start(offset as u64))?;
        read_series(file, &header, stride, &indices, &mut bytes, samples)?;
    }
    selected_volume(header, bytes, indices.len())
}

fn read_series(
    mut reader: impl std::io::Read,
    header: &NiftiHeader,
    stride: usize,
    indices: &[usize],
    bytes: &mut Vec<u8>,
    samples: &mut [Vec<f32>],
) -> Result<()> {
    let mut slots = indices.iter().copied().peekable();
    let mut scratch = selected_buffer(stride, usize::from(!samples.is_empty()))?;
    for index in 0..header.dim[4] as usize {
        if slots.next_if_eq(&index).is_some() {
            append_volume(&mut reader, stride, bytes)?;
        } else if samples.is_empty() {
            use std::io::{self, Read};
            if io::copy(&mut reader.by_ref().take(stride as u64), &mut io::sink())? != stride as u64
            {
                return Err(nifti::NiftiError::BadVolumeSize.into());
            }
        } else {
            scratch.clear();
            append_volume(&mut reader, stride, &mut scratch)?;
            samples[index] = sample_volume(header, &scratch)?;
        }
    }
    Ok(())
}

const SAMPLE_COUNT: usize = 4096;

// One deterministic position per stratum avoids aliasing with the image strides.
pub(crate) fn sample_indices(n: usize) -> impl Iterator<Item = usize> {
    let count = n.min(SAMPLE_COUNT);
    (0..count).map(move |i| {
        let start = (i as u64 * n as u64 / count as u64) as usize;
        let width = ((i + 1) as u64 * n as u64 / count as u64) as usize - start;
        start + (i as u32).wrapping_mul(2654435761).rotate_left(11) as usize % width
    })
}

fn sample_volume(header: &NiftiHeader, bytes: &[u8]) -> Result<Vec<f32>> {
    let width = header.data_type()?.size_of();
    let mut raw = Vec::with_capacity(bytes.len().min(SAMPLE_COUNT * width));
    for i in sample_indices(bytes.len() / width) {
        raw.extend_from_slice(&bytes[i * width..(i + 1) * width]);
    }
    let mut subset = header.clone();
    subset.dim = [1, (raw.len() / width) as u16, 1, 1, 1, 1, 1, 1];
    let volume = InMemNiftiVolume::from_raw_data(&subset, raw)?;
    Ok(volume.into_ndarray::<f32>()?.into_raw_vec())
}

fn sample_excluded(
    header: &NiftiHeader,
    bytes: &[u8],
    stride: usize,
    indices: &[usize],
    samples: &mut [Vec<f32>],
) -> Result<()> {
    for (i, (volume, sample)) in bytes.chunks_exact(stride).zip(samples).enumerate() {
        if indices.binary_search(&i).is_err() {
            *sample = sample_volume(header, volume)?;
        }
    }
    Ok(())
}

fn selected_buffer(stride: usize, count: usize) -> Result<Vec<u8>> {
    let size = stride * count;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| nifti::NiftiError::ReserveVolume(size, e))?;
    Ok(bytes)
}

fn append_volume(reader: impl std::io::Read, stride: usize, bytes: &mut Vec<u8>) -> Result<()> {
    use std::io::Read;
    if reader.take(stride as u64).read_to_end(bytes)? != stride {
        return Err(nifti::NiftiError::BadVolumeSize.into());
    }
    Ok(())
}

fn compact(
    header: NiftiHeader,
    volume: InMemNiftiVolume,
    indices: &[usize],
    samples: &mut [Vec<f32>],
) -> Result<(NiftiHeader, InMemNiftiVolume)> {
    if indices.is_empty() {
        return Ok((header, volume));
    }
    let mut bytes = volume.into_raw_data();
    let stride = bytes.len() / header.dim[4] as usize;
    sample_excluded(&header, &bytes[..], stride, indices, samples)?;
    for (dest, &src) in indices.iter().enumerate() {
        bytes.copy_within(src * stride..(src + 1) * stride, dest * stride);
    }
    bytes.truncate(indices.len() * stride);
    bytes.shrink_to_fit();
    selected_volume(header, bytes, indices.len())
}

fn selected_volume(
    header: NiftiHeader,
    bytes: Vec<u8>,
    count: usize,
) -> Result<(NiftiHeader, InMemNiftiVolume)> {
    let mut selected = header.clone();
    selected.dim[4] = count as u16;
    Ok((header, InMemNiftiVolume::from_raw_data(&selected, bytes)?))
}

fn payload_offset(header: &NiftiHeader) -> usize {
    (header.vox_offset as usize).max(352)
}

fn uncompressed_len(header: &NiftiHeader) -> Result<usize> {
    use nifti::NiftiError::BadVolumeSize;

    let offset = header.vox_offset;
    let width = header.data_type()?.size_of();
    if !offset.is_finite()
        || offset < 348.0
        || offset.fract() != 0.0
        || header.bitpix <= 0
        || header.bitpix as usize != width * 8
    {
        return Err(BadVolumeSize.into());
    }
    let dims = header.dim()?;
    if dims.iter().any(|&d| d > i16::MAX as u16) {
        return Err(BadVolumeSize.into());
    }
    let payload = dims
        .iter()
        .try_fold(width, |size, &dim| size.checked_mul(usize::from(dim)))
        .ok_or(BadVolumeSize)?;
    payload_offset(header)
        .checked_add(payload)
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or(BadVolumeSize.into())
}

#[cfg(feature = "libdeflate")]
fn open_object_libdeflate(
    file: &mut std::io::BufReader<std::fs::File>,
    header: &NiftiHeader,
    len: usize,
    indices: &[usize],
    samples: &mut [Vec<f32>],
) -> Result<Option<(NiftiHeader, InMemNiftiVolume)>> {
    // Larger volumes and non-standard gzip trailers use the streaming reader.
    if len as u64 > 8 << 30 {
        return Ok(None);
    }
    let compressed_len = file.get_ref().metadata()?.len();
    if !(18..=8 << 30).contains(&compressed_len) {
        return Ok(None);
    }
    use std::io::{Read, Seek, SeekFrom};
    let position = file.stream_position()?;
    let expected_trailer = (len as u32).to_le_bytes();
    let raw = file.get_mut();
    raw.seek(SeekFrom::End(-4))?;
    let mut trailer = [0u8; 4];
    raw.read_exact(&mut trailer)?;
    if trailer != expected_trailer {
        file.seek(SeekFrom::Start(position))?;
        return Ok(None);
    }
    raw.rewind()?;
    let size = usize::try_from(compressed_len).map_err(|_| nifti::NiftiError::BadVolumeSize)?;
    let mut compressed = Vec::new();
    compressed
        .try_reserve_exact(size)
        .map_err(|e| nifti::NiftiError::ReserveVolume(size, e))?;
    raw.read_to_end(&mut compressed)?;
    file.seek(SeekFrom::Start(position))?;
    if !compressed.ends_with(&expected_trailer) {
        return Ok(None);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| nifti::NiftiError::ReserveVolume(len, e))?;
    out.resize(len, 0);
    let Ok(actual) = libdeflater::Decompressor::new().gzip_decompress(&compressed, &mut out) else {
        return Ok(None);
    };
    drop(compressed);
    out.truncate(actual);
    owned_payload_selected(header, out, len, indices, samples).map(Some)
}

#[cfg(feature = "libdeflate")]
fn owned_payload_selected(
    header: &NiftiHeader,
    mut bytes: Vec<u8>,
    len: usize,
    indices: &[usize],
    samples: &mut [Vec<f32>],
) -> Result<(NiftiHeader, InMemNiftiVolume)> {
    if indices.is_empty() {
        return Ok((header.clone(), owned_payload(header, bytes)?));
    }
    let offset = payload_offset(header);
    let expected = len - offset;
    let size = bytes
        .len()
        .checked_sub(offset)
        .ok_or(nifti::NiftiError::BadVolumeSize)?;
    if size != expected {
        return Err(nifti::NiftiError::IncompatibleLength(size, expected).into());
    }
    let stride = size / header.dim[4] as usize;
    sample_excluded(header, &bytes[offset..], stride, indices, samples)?;
    for (dest, &src) in indices.iter().enumerate() {
        bytes.copy_within(
            offset + src * stride..offset + (src + 1) * stride,
            dest * stride,
        );
    }
    bytes.truncate(indices.len() * stride);
    bytes.shrink_to_fit();
    selected_volume(header.clone(), bytes, indices.len())
}

#[cfg(feature = "libdeflate")]
fn owned_payload(header: &NiftiHeader, mut bytes: Vec<u8>) -> Result<InMemNiftiVolume> {
    let offset = payload_offset(header);
    let size = bytes
        .len()
        .checked_sub(offset)
        .ok_or(nifti::NiftiError::BadVolumeSize)?;
    bytes.copy_within(offset.., 0);
    bytes.truncate(size);
    Ok(InMemNiftiVolume::from_raw_data(header, bytes)?)
}

mod sealed {
    pub trait Sealed {
        fn sampled_volume(&self, _index: usize) -> Option<&[f32]> {
            None
        }
    }
    impl Sealed for ndarray::ArrayD<f32> {}
    impl Sealed for super::LoadedDwi {
        fn sampled_volume(&self, index: usize) -> Option<&[f32]> {
            self.samples
                .get(index)
                .filter(|v| !v.is_empty())
                .map(Vec::as_slice)
        }
    }
}

/// Original acquisition indices remain authoritative for gradients and drift.
pub trait Dwi: sealed::Sealed + Sync {
    fn array(&self) -> &ArrayD<f32>;
    fn source_count(&self) -> usize;
    fn slots(&self, indices: &[usize]) -> Result<Vec<usize>>;
}

impl Dwi for ArrayD<f32> {
    fn array(&self) -> &ArrayD<f32> {
        self
    }

    fn source_count(&self) -> usize {
        self.shape().get(3).copied().unwrap_or(0)
    }

    fn slots(&self, indices: &[usize]) -> Result<Vec<usize>> {
        Ok(indices.to_vec())
    }
}

pub struct LoadedDwi {
    samples: Vec<Vec<f32>>,
    data: ArrayD<f32>,
    slots: Vec<Option<usize>>,
}

impl Dwi for LoadedDwi {
    fn array(&self) -> &ArrayD<f32> {
        &self.data
    }

    fn source_count(&self) -> usize {
        self.slots.len()
    }

    fn slots(&self, indices: &[usize]) -> Result<Vec<usize>> {
        indices
            .iter()
            .map(|&i| {
                self.slots
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| Error::Fit(format!("DWI volume {i} was not loaded")))
            })
            .collect()
    }
}

pub(crate) fn read_selected(
    path: &Path,
    table: &crate::GradientTable,
    sample: bool,
    select: impl Fn() -> Result<Vec<usize>>,
) -> Result<(LoadedDwi, VolumeInfo, ReadTimings)> {
    let start = Instant::now();
    let mut slots = vec![None; table.len()];
    let mut samples = if sample {
        vec![Vec::new(); table.len()]
    } else {
        Vec::new()
    };
    let (header, volume) = open_checked(path, &mut samples, |header| {
        let info = from_header(header)?;
        if info.shape.len() != 4 {
            return Err(Error::Fit(format!(
                "expected 4-D DWI, got {}-D (shape {:?})",
                info.shape.len(),
                info.shape
            )));
        }
        crate::consistency::check_volume_count(table, Some(info.num_volumes))?;
        let mut indices = select()?;
        indices.sort_unstable();
        indices.dedup();
        check_indices(&indices, table.len())?;
        for (slot, &i) in indices.iter().enumerate() {
            slots[i] = Some(slot);
        }
        if indices.len() == table.len() {
            indices.clear();
        }
        Ok(indices)
    })?;
    let info = from_header(&header)?;
    let decompress = start.elapsed();
    let start = Instant::now();
    let data = volume.into_ndarray::<f32>()?;
    let convert = start.elapsed();
    Ok((
        LoadedDwi {
            data,
            slots,
            samples,
        },
        info,
        ReadTimings {
            decompress,
            convert,
        },
    ))
}

/// Read a full NIfTI volume as an `f32` array (3-D or 4-D).
///
/// `f32` storage halves the allocation versus `f64`; integer DWI converts to
/// `f32` exactly, and all downstream arithmetic promotes to `f64` at use.
pub fn read_volume(path: impl AsRef<Path>) -> Result<ArrayD<f32>> {
    Ok(open_object(path.as_ref())?.1.into_ndarray::<f32>()?)
}

/// Read a NIfTI volume together with its geometry in a single pass.
pub fn read_volume_with_info(path: impl AsRef<Path>) -> Result<(ArrayD<f32>, VolumeInfo)> {
    let (header, volume) = open_object(path.as_ref())?;
    let info = from_header(&header)?;
    let data = volume.into_ndarray::<f32>()?;
    Ok((data, info))
}

/// Wall-clock split of a NIfTI read: stream decode vs `f32` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadTimings {
    /// Header read plus gzip-stream decompression into memory.
    pub decompress: Duration,
    /// `f32` allocation and integer/float conversion of every voxel.
    pub convert: Duration,
}

/// [`read_volume_with_info`] instrumented to time decode vs `f32` conversion.
pub fn read_volume_with_info_timed(
    path: impl AsRef<Path>,
) -> Result<(ArrayD<f32>, VolumeInfo, ReadTimings)> {
    let t0 = Instant::now();
    let (header, volume) = open_object(path.as_ref())?;
    let info = from_header(&header)?;
    let decompress = t0.elapsed();

    let t1 = Instant::now();
    let data = volume.into_ndarray::<f32>()?;
    let convert = t1.elapsed();

    Ok((
        data,
        info,
        ReadTimings {
            decompress,
            convert,
        },
    ))
}

/// Read a mask volume as a flattened row-major `[x][y][z]` boolean mask.
///
/// Nonzero voxels are kept, and a 4-D mask uses its first volume. The voxel
/// order matches the DTI fit grid (`(x·ny + y)·nz + z`).
pub fn read_mask(path: impl AsRef<Path>) -> Result<Vec<bool>> {
    mask_from_volume(&read_volume(path)?)
}

pub(crate) struct GridMask {
    pub values: Vec<bool>,
    pub volumes: usize,
}

pub(crate) fn read_grid_mask(path: &Path, dwi: &VolumeInfo) -> Result<GridMask> {
    let (header, volume) = open_checked(path, &mut [], |header| {
        check_grid(&from_header(header)?, dwi)?;
        Ok(Vec::new())
    })?;
    Ok(GridMask {
        values: mask_from_volume(&volume.into_ndarray::<f32>()?)?,
        volumes: header.dim()?.get(3).copied().unwrap_or(1) as usize,
    })
}

fn check_grid(info: &VolumeInfo, dwi: &VolumeInfo) -> Result<()> {
    if !matches!(info.shape.len(), 3 | 4) {
        return Err(Error::InvalidParameter(format!(
            "expected 3-D or 4-D mask, got {}-D",
            info.shape.len()
        )));
    }
    if dwi.shape.len() != 4 {
        return Err(Error::Fit(format!(
            "expected 4-D DWI, got {}-D",
            dwi.shape.len()
        )));
    }
    if info.handedness_conflict {
        return Err(Error::InvalidParameter(
            "mask sform and qform disagree on handedness".into(),
        ));
    }
    if info.shape[..3] != dwi.shape[..3] {
        return Err(Error::InvalidParameter(format!(
            "mask grid mismatch: mask {:?}, DWI {:?}",
            &info.shape[..3],
            &dwi.shape[..3]
        )));
    }
    for corner in 0..8 {
        let mut squared = 0.0;
        for (a, b) in info.affine[..3].iter().zip(&dwi.affine) {
            let mut delta = a[3] - b[3];
            for j in 0..3 {
                if corner & (1 << j) != 0 {
                    delta += (a[j] - b[j]) * (info.shape[j] - 1).max(1) as f64;
                }
            }
            squared += delta * delta;
        }
        let distance = squared.sqrt();
        if !distance.is_finite() || distance > 0.001 {
            return Err(Error::InvalidParameter(format!(
                "mask grid mismatch: corner {corner} differs by {distance:.6} mm (limit 0.001 mm)"
            )));
        }
    }
    Ok(())
}

fn mask_from_volume(data: &ArrayD<f32>) -> Result<Vec<bool>> {
    let first = match data.shape() {
        [_, _, _] if !data.is_empty() => data.view(),
        [_, _, _, _] if !data.is_empty() => data.index_axis(Axis(3), 0),
        _ => {
            return Err(Error::InvalidParameter(format!(
                "expected 3-D or 4-D mask (volume 0), got shape {:?}",
                data.shape()
            )))
        }
    };
    Ok(first.iter().map(|&v| v.is_finite() && v != 0.0).collect())
}

pub(crate) fn dwi_shape(data: &ArrayD<f32>, mask: Option<&[bool]>) -> Result<[usize; 4]> {
    let &[x, y, z, t] = data.shape() else {
        return Err(Error::Fit(format!(
            "expected 4-D DWI, got {}-D (shape {:?})",
            data.ndim(),
            data.shape()
        )));
    };
    if data.is_empty() {
        return Err(Error::Fit("empty DWI axis".into()));
    }
    if let Some(m) = mask {
        let expected = x * y * z;
        if m.len() != expected {
            return Err(Error::MaskShapeMismatch {
                mask: m.len(),
                expected,
            });
        }
    }
    Ok([x, y, z, t])
}

pub(crate) fn check_indices(indices: &[usize], count: usize) -> Result<()> {
    if let Some(i) = indices.iter().find(|&&i| i >= count) {
        return Err(Error::Fit(format!(
            "volume index {i} out of range for {count} volumes"
        )));
    }
    Ok(())
}

/// Mean signal for selected DWI volumes, optionally restricted to a mask.
pub fn mean_for_volumes(
    data: &ArrayD<f32>,
    volumes: &[usize],
    mask: Option<&[bool]>,
) -> Result<Vec<f64>> {
    let [_, _, _, count] = dwi_shape(data, mask)?;
    check_indices(volumes, count)?;
    let means = |selection: Option<&[bool]>| {
        volumes
            .par_iter()
            .map(|&t| masked_mean(data.index_axis(Axis(3), t).iter().copied(), selection))
            .collect::<Option<Vec<f64>>>()
    };
    if let Some(signal) = means(mask) {
        return Ok(signal);
    }
    // Use the same spatial support for every b0 when a signal is missing.
    let mut finite = mask.map_or_else(|| vec![true; data.len() / count], <[bool]>::to_vec);
    for &t in volumes {
        for (keep, value) in finite.iter_mut().zip(data.index_axis(Axis(3), t)) {
            *keep &= value.is_finite();
        }
    }
    if !finite.iter().any(|&v| v) {
        return Err(Error::Fit("no common finite b0 signal for drift".into()));
    }
    means(Some(&finite)).ok_or_else(|| Error::Fit("non-finite b0 signal".into()))
}

fn masked_mean(values: impl Iterator<Item = f32>, mask: Option<&[bool]>) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    match mask {
        Some(m) => {
            for (v, &keep) in values.zip(m) {
                if keep {
                    if !v.is_finite() {
                        return None;
                    }
                    sum += f64::from(v);
                    n += 1;
                }
            }
        }
        None => {
            for v in values {
                if !v.is_finite() {
                    return None;
                }
                sum += f64::from(v);
                n += 1;
            }
        }
    }
    Some(if n > 0 { sum / n as f64 } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array;

    fn header_4d() -> NiftiHeader {
        NiftiHeader {
            dim: [4, 2, 3, 4, 5, 0, 0, 0],
            sform_code: 0,
            qform_code: 1,
            pixdim: [1.0, 2.0, 2.0, 2.5, 0.0, 0.0, 0.0, 0.0],
            ..Default::default()
        }
    }

    #[test]
    fn extracts_shape_and_volume_count() {
        let info = from_header(&header_4d()).unwrap();
        assert_eq!(info.shape, vec![2, 3, 4, 5]);
        assert_eq!(info.num_volumes, 5);
        assert_eq!(info.voxel_sizes, [2.0, 2.0, 2.5]);
    }

    #[test]
    fn sform_radiological_handedness() {
        let h = NiftiHeader {
            sform_code: 1,
            srow_x: [-2.0, 0.0, 0.0, 0.0],
            srow_y: [0.0, 2.0, 0.0, 0.0],
            srow_z: [0.0, 0.0, 2.5, 0.0],
            ..header_4d()
        };
        let info = from_header(&h).unwrap();
        assert!(info.spatial_determinant() < 0.0);
        assert_eq!(info.handedness(), Handedness::Radiological);
    }

    #[test]
    fn qform_identity_affine_is_scaled() {
        let h = NiftiHeader {
            sform_code: 0,
            qform_code: 1,
            ..header_4d()
        };
        let info = from_header(&h).unwrap();
        assert!((info.affine[0][0] - 2.0).abs() < 1e-9);
        assert!((info.affine[1][1] - 2.0).abs() < 1e-9);
        assert!((info.affine[2][2] - 2.5).abs() < 1e-9);
        assert_eq!(info.handedness(), Handedness::Neurological);
    }

    #[test]
    fn mean_for_volumes_matches_subset() {
        let data = Array::from_shape_vec(
            ndarray::IxDyn(&[2, 1, 1, 3]),
            vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        )
        .unwrap();
        assert_eq!(
            mean_for_volumes(&data, &[0, 2], None).unwrap(),
            vec![5.5, 16.5]
        );
    }

    #[test]
    fn mean_for_volumes_respects_mask() {
        let data = Array::from_shape_vec(
            ndarray::IxDyn(&[2, 1, 1, 3]),
            vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        )
        .unwrap();
        assert_eq!(
            mean_for_volumes(&data, &[1], Some(&[true, false])).unwrap(),
            vec![2.0]
        );
    }

    #[test]
    fn mask_keeps_nonzero_voxels_in_grid_order() {
        let data =
            Array::from_shape_vec(ndarray::IxDyn(&[2, 2, 1]), vec![0.0, 1.0, 0.0, 2.0]).unwrap();
        assert_eq!(
            mask_from_volume(&data).unwrap(),
            vec![false, true, false, true]
        );
    }

    #[test]
    fn mask_from_4d_uses_first_volume() {
        let data =
            Array::from_shape_vec(ndarray::IxDyn(&[1, 2, 1, 2]), vec![0.0, 9.0, 3.0, 0.0]).unwrap();
        assert_eq!(mask_from_volume(&data).unwrap(), vec![false, true]);
    }

    #[test]
    fn mask_excludes_nonfinite_and_rejects_empty_3d() {
        let data = Array::from_shape_vec(
            ndarray::IxDyn(&[2, 2, 1]),
            vec![f32::NAN, 1.0, f32::INFINITY, 0.0],
        )
        .unwrap();
        assert_eq!(
            mask_from_volume(&data).unwrap(),
            vec![false, true, false, false]
        );
        let empty = Array::<f32, _>::zeros(ndarray::IxDyn(&[0, 2, 2]));
        assert!(mask_from_volume(&empty).is_err());
    }
}

#[cfg(test)]
mod gzip_tests {
    include!("../../../tests/gzip.rs");
    use super::*;
    #[cfg(feature = "libdeflate")]
    use ndarray::Array;
    #[cfg(feature = "libdeflate")]
    use nifti::writer::WriterOptions;

    fn put(bytes: &mut [u8], offset: usize, value: &[u8], big_endian: bool) {
        for (i, &byte) in value.iter().enumerate() {
            let index = if big_endian { value.len() - 1 - i } else { i };
            bytes[offset + index] = byte;
        }
    }

    fn fixture(datatype: i16, big_endian: bool, extension: bool, slope: f32) -> Vec<u8> {
        let bitpix: i16 = match datatype {
            2 => 8,
            4 | 512 => 16,
            8 | 16 => 32,
            64 => 64,
            _ => unreachable!(),
        };
        let offset = if extension { 368 } else { 352 };
        let mut bytes = vec![0; offset + 24 * bitpix as usize / 8];
        put(&mut bytes, 0, &348_i32.to_le_bytes(), big_endian);
        for (i, dim) in [4_i16, 2, 3, 2, 2, 1, 1, 1].iter().enumerate() {
            put(&mut bytes, 40 + 2 * i, &dim.to_le_bytes(), big_endian);
        }
        put(&mut bytes, 70, &datatype.to_le_bytes(), big_endian);
        put(&mut bytes, 72, &bitpix.to_le_bytes(), big_endian);
        for (i, size) in [1_f32, 2., 3., 4., 1., 1., 1., 1.].iter().enumerate() {
            put(&mut bytes, 76 + 4 * i, &size.to_le_bytes(), big_endian);
        }
        put(&mut bytes, 108, &(offset as f32).to_le_bytes(), big_endian);
        put(&mut bytes, 112, &slope.to_le_bytes(), big_endian);
        put(&mut bytes, 116, &13.25_f32.to_le_bytes(), big_endian);
        put(&mut bytes, 252, &1_i16.to_le_bytes(), big_endian);
        bytes[344..348].copy_from_slice(b"n+1\0");
        if extension {
            bytes[348] = 1;
            put(&mut bytes, 352, &16_i32.to_le_bytes(), big_endian);
            put(&mut bytes, 356, &6_i32.to_le_bytes(), big_endian);
        }
        for i in 0..24 {
            let v = i as f64 - 12.125;
            let value = match datatype {
                2 => vec![i as u8],
                4 => (v as i16).to_le_bytes().to_vec(),
                512 => (i as u16).to_le_bytes().to_vec(),
                8 => (v as i32 * 10000001).to_le_bytes().to_vec(),
                16 => (v as f32).to_le_bytes().to_vec(),
                64 => v.to_le_bytes().to_vec(),
                _ => unreachable!(),
            };
            put(&mut bytes, offset + i * value.len(), &value, big_endian);
        }
        bytes
    }

    #[cfg(feature = "libdeflate")]
    #[test]
    fn owned_payload_preserves_scaling_types_endianness_and_layout() {
        for datatype in [2, 4, 512, 8, 16, 64] {
            for big_endian in [false, true] {
                for extension in [false, true] {
                    for slope in [0., 1., -2.5] {
                        let bytes = fixture(datatype, big_endian, extension, slope);
                        let reference = nifti::InMemNiftiObject::from_reader(&bytes[..]).unwrap();
                        let header = NiftiHeader::from_reader(&bytes[..]).unwrap();
                        let volume = owned_payload(&header, bytes).unwrap();
                        assert_eq!(
                            from_header(&header).unwrap(),
                            from_header(reference.header()).unwrap()
                        );
                        let expected = reference.into_volume().into_ndarray::<f32>().unwrap();
                        let actual = volume.into_ndarray::<f32>().unwrap();
                        assert_eq!(actual.shape(), expected.shape());
                        assert_eq!(actual.strides(), expected.strides());
                        assert!(actual
                            .iter()
                            .zip(expected.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                        assert_eq!(
                            mask_from_volume(&actual).unwrap(),
                            mask_from_volume(&expected).unwrap()
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "libdeflate")]
    #[test]
    fn owned_payload_rejects_truncated_data() {
        let mut bytes = fixture(16, false, false, 1.);
        bytes.pop();
        let header = NiftiHeader::from_reader(&bytes[..]).unwrap();
        assert!(owned_payload(&header, bytes).is_err());
        assert!(owned_payload(&header, vec![0; 348]).is_err());
    }

    #[cfg(feature = "libdeflate")]
    #[test]
    fn libdeflate_read_matches_reference() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vol.nii.gz");
        let data = Array::from_shape_vec(
            ndarray::IxDyn(&[3, 4, 5, 2]),
            (0..120).map(|v| v as f32).collect(),
        )
        .unwrap();
        WriterOptions::new(&path).write_nifti(&data).unwrap();

        let header = NiftiHeader::from_file(&path).unwrap();
        let mut file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let fast = open_object_libdeflate(
            &mut file,
            &header,
            uncompressed_len(&header).unwrap(),
            &[],
            &mut [],
        )
        .unwrap()
        .expect("libdeflate fast path engaged")
        .1
        .into_ndarray::<f32>()
        .unwrap();
        let reference = ReaderOptions::new()
            .read_file(&path)
            .unwrap()
            .into_volume()
            .into_ndarray::<f32>()
            .unwrap();

        assert_eq!(fast, reference);
    }

    #[cfg(feature = "libdeflate")]
    #[test]
    fn libdeflate_selective_read_shrinks_buffer_and_matches_reference() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.nii.gz");
        let bytes = fixture(16, true, true, -2.5);
        let full_payload = bytes.len() - 368;
        std::fs::write(&path, gzip(&bytes)).unwrap();

        let header = NiftiHeader::from_file(&path).unwrap();
        let len = uncompressed_len(&header).unwrap();
        let mut file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let mut samples = vec![Vec::new(); 2];
        let (_, selected) = open_object_libdeflate(&mut file, &header, len, &[1], &mut samples)
            .unwrap()
            .expect("libdeflate fast path engaged");
        assert_eq!(selected.raw_data().len(), full_payload / 2);

        let reference = ReaderOptions::new()
            .read_file(&path)
            .unwrap()
            .into_volume()
            .into_ndarray::<f32>()
            .unwrap();
        assert_eq!(
            samples[0],
            reference
                .index_axis(Axis(3), 0)
                .as_slice_memory_order()
                .unwrap()
        );
        assert!(samples[1].is_empty());
        assert_eq!(
            selected
                .into_ndarray::<f32>()
                .unwrap()
                .index_axis(Axis(3), 0),
            reference.index_axis(Axis(3), 1)
        );
        let (_, shrunk) =
            owned_payload_selected(&header, bytes.clone(), len, &[1], &mut []).unwrap();
        assert!(shrunk.into_raw_data().capacity() < full_payload);
        assert!(owned_payload_selected(
            &header,
            bytes[..bytes.len() - 1].to_vec(),
            len,
            &[1],
            &mut []
        )
        .is_err());
    }
}
