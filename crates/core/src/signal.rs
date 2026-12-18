//! Advisory attenuation checks on a common spatial sample across all volumes.
use serde::{Deserialize, Serialize};

use crate::report::{Check, Report, Status};
use crate::volume::{sample_indices, Dwi};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalSummary {
    pub foreground_samples: usize,
    pub volume_medians: Vec<Option<f64>>,
    pub shell_medians: Vec<Option<f64>>,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub code: String,
    pub indices: Vec<usize>,
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut finite = values.filter(|v| v.is_finite());
    let first = finite.next()?;
    let Some(second) = finite.next() else {
        return Some(first);
    };
    let mut values: Vec<_> = [first, second].into_iter().chain(finite).collect();
    let n = values.len();
    let (left, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    Some(if n % 2 == 0 {
        (*mid + left.iter().copied().fold(f64::NEG_INFINITY, f64::max)) / 2.0
    } else {
        *mid
    })
}

pub(crate) fn assess(report: &mut Report, data: &dyn Dwi, mask: Option<&[bool]>) {
    let (Some(summary), Some(checks)) = (&report.shells, &mut report.checks) else {
        return;
    };
    checks.signal_bvalue = Check::Inconclusive;
    let array = data.array();
    let [nx, ny, nz, _] = array.shape() else {
        return;
    };
    let points: Vec<_> = sample_indices(nx * ny * nz)
        .map(|i| (i % nx, i / nx % ny, i / nx / ny))
        .collect();
    let value = |slot: usize, k: usize| {
        let (x, y, z) = points[k];
        f64::from(array[[x, y, z, slot]])
    };
    let Ok(b0) = data.slots(&summary.b0.indices) else {
        return;
    };
    let foreground: Vec<_> = if let Some(mask) = mask {
        points
            .iter()
            .enumerate()
            .filter_map(|(k, &(x, y, z))| mask[(x * ny + y) * nz + z].then_some(k))
            .collect()
    } else {
        let baseline: Vec<_> = (0..points.len())
            .map(|k| {
                median(b0.iter().map(|&slot| value(slot, k)))
                    .unwrap_or(0.0)
                    .max(0.0)
            })
            .collect();
        let cut = crate::tensor::otsu_threshold(&baseline);
        baseline
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| (v > 0.0 && v >= cut).then_some(k))
            .collect()
    };
    if foreground.is_empty() {
        return;
    }
    let mut volumes = Vec::with_capacity(data.source_count());
    for i in 0..data.source_count() {
        let signal = if let Some(samples) = data.sampled_volume(i) {
            median(foreground.iter().map(|&k| f64::from(samples[k])))
        } else if let Ok(slots) = data.slots(&[i]) {
            median(foreground.iter().map(|&k| value(slots[0], k)))
        } else {
            return;
        };
        volumes.push(signal);
    }
    let shells = &summary.shells;
    let levels: Vec<_> = shells
        .iter()
        .map(|s| median(s.indices.iter().filter_map(|&i| volumes[i])))
        .collect();
    let reference = median(summary.b0.indices.iter().filter_map(|&i| volumes[i]));
    let mut findings = Vec::new();
    let mut flag = |code: &str, indices: Vec<usize>| {
        findings.push(Finding {
            code: code.into(),
            indices,
        });
    };
    for (s, &level) in shells.iter().zip(&levels) {
        for &i in &s.indices {
            let Some(v) = volumes[i] else {
                flag("nonfinite_signal", vec![i]);
                continue;
            };
            if v <= 0.0 || level.is_some_and(|m| v < 0.1 * m) {
                flag("signal_collapse", vec![i]);
            } else if s.is_b0 {
                if reference.is_some_and(|m| v < 0.75 * m || v > 1.25 * m)
                    || shells
                        .iter()
                        .zip(&levels)
                        .any(|(d, m)| d.min_b >= 500.0 && !d.is_b0 && m.is_some_and(|m| v < m))
                {
                    flag("abnormal_b0", vec![i]);
                }
            } else if report.scheme.bvals[i] >= 500.0
                && reference.is_some_and(|m| m > 0.0 && v >= 0.9 * m)
            {
                flag("dwi_at_b0_level", vec![i]);
            }
        }
    }
    for pair in summary.b0.indices.windows(2) {
        if let (Some(a), Some(b)) = (volumes[pair[0]], volumes[pair[1]]) {
            if a.min(b) > 0.0 && a.max(b) > 1.3 * a.min(b) {
                flag("b0_scale_jump", pair.to_vec());
            }
        }
    }
    for (j, high) in shells.iter().enumerate() {
        if let Some(i) = (0..j).find(|&i| {
            !shells[i].is_b0
                && high.min_b - shells[i].max_b >= 500.0
                && matches!((levels[i], levels[j]), (Some(a), Some(b)) if a > 0.0 && b > 1.15 * a)
        }) {
            flag(
                "shell_inversion",
                vec![shells[i].indices[0], high.indices[0]],
            );
        }
    }
    checks.signal_bvalue = if !findings.is_empty() {
        report.notes.push(format!("Signal/b-value QC found {} anomalies. Check volume labels and acquisition gain. Intra-shell order is unverified.", findings.len()));
        Check::Executed(Status::Warn)
    } else if reference.is_some_and(|m| m > 0.0)
        && shells.iter().any(|s| !s.is_b0 && s.max_b >= 500.0)
    {
        Check::Executed(Status::Pass)
    } else {
        Check::Inconclusive
    };
    report.signal_bvalue = Some(SignalSummary {
        foreground_samples: foreground.len(),
        volume_medians: volumes,
        shell_medians: levels,
        findings,
    });
}
