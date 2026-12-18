use std::path::{Path, PathBuf};

use super::{fsl, mrtrix, provenance::InputFile};
use crate::{frame_for, Error, GradientFrame, GradientTable, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryRoute {
    FslToFsl(PathBuf, PathBuf),
    WorldToWorld(PathBuf),
    FslToWorld {
        fsl: Option<(PathBuf, PathBuf)>,
        world: PathBuf,
    },
    WorldToFsl {
        fsl: (PathBuf, PathBuf),
        world: Option<PathBuf>,
    },
}

impl RecoveryRoute {
    #[must_use]
    pub fn crosses_frame(&self) -> bool {
        matches!(self, Self::FslToWorld { .. } | Self::WorldToFsl { .. })
    }
}

#[derive(Clone, Copy)]
pub enum Source<'a> {
    Fsl(&'a Path, &'a Path),
    World(&'a Path),
}

impl<'a> Source<'a> {
    pub fn resolve(
        bvec: Option<&'a Path>,
        bval: Option<&'a Path>,
        grad: Option<&'a Path>,
    ) -> Result<Self> {
        match (bvec, bval, grad) {
            (Some(vec), Some(val), None) => Ok(Self::Fsl(vec, val)),
            (None, None, Some(path)) => Ok(Self::World(path)),
            _ => Err(Error::InvalidRepairRequest(
                "provide either --bvec and --bval, or --grad".into(),
            )),
        }
    }

    pub fn frame(self) -> GradientFrame {
        frame_for(matches!(self, Self::World(_)))
    }

    pub fn read(self) -> Result<(GradientTable, Vec<InputFile>)> {
        match self {
            Self::Fsl(vec, val) => {
                let (table, vectors, values) = fsl::read_contents(vec, val)?;
                let inputs = vec![
                    InputFile::from_bytes(vec, vectors.as_bytes()),
                    InputFile::from_bytes(val, values.as_bytes()),
                ];
                Ok((table, inputs))
            }
            Self::World(path) => {
                let text = std::fs::read_to_string(path)?;
                let table = mrtrix::parse(path, &text)?;
                Ok((table, vec![InputFile::from_bytes(path, text.as_bytes())]))
            }
        }
    }

    pub fn recovery_route(
        self,
        bvec: Option<PathBuf>,
        bval: Option<PathBuf>,
        grad: Option<PathBuf>,
        has_dwi: bool,
        in_place: bool,
    ) -> Result<RecoveryRoute> {
        use RecoveryRoute::{FslToFsl, FslToWorld, WorldToFsl, WorldToWorld};
        match (self, bvec, bval, grad) {
            (Self::Fsl(..), Some(_), None, _)
            | (Self::Fsl(..), None, Some(_), _)
            | (Self::World(_), Some(_), None, _)
            | (Self::World(_), None, Some(_), _) => Err(Error::InvalidRepairRequest(
                "specify --out-bvec and --out-bval together (or derive both from FSL inputs)"
                    .into(),
            )),
            (Self::Fsl(..), _, _, Some(_)) | (Self::World(_), Some(_), Some(_), _) if !has_dwi => {
                Err(Error::InvalidRepairRequest(
                    "recompute-bval cannot convert frames without image geometry; \
                     pass --dwi for header-based conversion, or use FSL inputs with \
                     --out-bvec and --out-bval, or --grad with --out-grad"
                        .into(),
                ))
            }
            (Self::World(path), None, None, out) => {
                if in_place
                    && out
                        .as_deref()
                        .is_some_and(|p| !super::output::same_path(p, path))
                {
                    return Err(in_place_error());
                }
                Ok(WorldToWorld(
                    out.unwrap_or_else(|| destination(path, in_place)),
                ))
            }
            (Self::World(path), Some(x), Some(y), out) => {
                if in_place
                    && !out
                        .as_deref()
                        .is_some_and(|p| super::output::same_path(p, path))
                {
                    return Err(in_place_error());
                }
                Ok(WorldToFsl {
                    fsl: (x, y),
                    world: out,
                })
            }
            (Self::Fsl(v, b), None, None, None) => {
                Ok(FslToFsl(destination(v, in_place), destination(b, in_place)))
            }
            (Self::Fsl(v, b), Some(x), Some(y), None) => {
                if in_place
                    && (!super::output::same_path(&x, v) || !super::output::same_path(&y, b))
                {
                    return Err(in_place_error());
                }
                Ok(FslToFsl(x, y))
            }
            (Self::Fsl(v, b), fsl_out, bval_out, Some(g)) => {
                let fsl = match (fsl_out, bval_out) {
                    (Some(x), Some(y)) => {
                        if in_place
                            && (!super::output::same_path(&x, v)
                                || !super::output::same_path(&y, b))
                        {
                            return Err(in_place_error());
                        }
                        Some((x, y))
                    }
                    (None, None) => {
                        if in_place {
                            return Err(in_place_error());
                        }
                        None
                    }
                    _ => unreachable!("partial FSL outputs rejected above"),
                };
                Ok(FslToWorld { fsl, world: g })
            }
        }
    }
}

fn in_place_error() -> Error {
    Error::InvalidRepairRequest("--force requires matching in-place destinations".into())
}

fn destination(path: &Path, in_place: bool) -> PathBuf {
    if in_place {
        return path.into();
    }
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(".recovered");
    if let Some(ext) = path.extension() {
        name.push(".");
        name.push(ext);
    }
    path.with_file_name(name)
}
