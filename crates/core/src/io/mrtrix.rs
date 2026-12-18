//! MRtrix `.b` gradient-table reading and writing (world coordinates).

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::gradient::GradientTable;

/// Read an MRtrix `.b` table (`x y z b` per row; `#` starts a comment).
pub fn read(path: impl AsRef<Path>) -> Result<GradientTable> {
    let path = path.as_ref();
    parse(path, &fs::read_to_string(path)?)
}

pub(super) fn parse(path: &Path, text: &str) -> Result<GradientTable> {
    let mut directions = Vec::new();
    let mut bvals = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.split_once('#').map_or(line, |(data, _)| data).trim();
        if line.is_empty() {
            continue;
        }
        let row = parse_row(line, path, i + 1)?;
        directions.push([row[0], row[1], row[2]]);
        bvals.push(row[3]);
    }
    let name = path.to_string_lossy();
    GradientTable::from_source(directions, bvals, &name, &name)
}

/// Write an MRtrix `.b` gradient table.
pub fn write(path: impl AsRef<Path>, table: &GradientTable) -> Result<()> {
    use super::output::{Plan, Policy};
    let mut plan = Plan::default();
    plan.add(path.as_ref(), encode(table), Policy::Refresh);
    plan.commit()?;
    Ok(())
}

pub(crate) fn encode(table: &GradientTable) -> Vec<u8> {
    let mut out = String::new();
    for (d, b) in table.directions.iter().zip(&table.bvals) {
        out.push_str(&format!(
            "{} {} {} {}\n",
            super::fmt_component(d[0]),
            super::fmt_component(d[1]),
            super::fmt_component(d[2]),
            b
        ));
    }
    out.into_bytes()
}

fn parse_row(line: &str, path: &Path, row: usize) -> Result<[f64; 4]> {
    let nums: Vec<f64> = line
        .split_whitespace()
        .take(5)
        .enumerate()
        .map(|(i, tok)| {
            tok.parse::<f64>().map_err(|_| Error::Parse {
                path: path.display().to_string(),
                reason: format!("line {row}, column {}: invalid number {tok:?}", i + 1),
            })
        })
        .collect::<Result<_>>()?;
    if nums.len() != 4 {
        return Err(Error::Parse {
            path: path.display().to_string(),
            reason: format!("line {row}: expected 4 values per row"),
        });
    }
    Ok([nums[0], nums[1], nums[2], nums[3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn roundtrip_and_skips_comments() {
        let dir = tempdir().unwrap();
        let p = dir.path().join("grad.b");
        fs::write(&p, "# header\n0 0 0 0\n1 0 0 1000\n\n0 1 0 1000\n").unwrap();
        let table = read(&p).unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(table.bvals, vec![0.0, 1000.0, 1000.0]);

        write(&p, &table).unwrap();
        assert_eq!(read(&p).unwrap(), table);
    }

    #[test]
    fn short_row_is_error() {
        let dir = tempdir().unwrap();
        let p = dir.path().join("bad.b");
        fs::write(&p, "1 0 0\n").unwrap();
        assert!(read(&p).is_err());
    }
}
