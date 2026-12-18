# GradLint

<p align="center">
  <a href="https://doi.org/10.1016/j.jneumeth.2026.110942"><img src="https://img.shields.io/badge/Paper_DOI-10.1016%2Fj.jneumeth.2026.110942-B31B1B" alt="Journal of Neuroscience Methods paper DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.20847595"><img src="https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.20847595-1682D4" alt="Zenodo software archive DOI"></a>
  <a href="https://github.com/marcotag93/GradLint/releases/latest"><img src="https://img.shields.io/github/v/release/marcotag93/GradLint" alt="Latest release"></a>
  <a href="https://github.com/marcotag93/GradLint/actions/workflows/ci.yml"><img src="https://github.com/marcotag93/GradLint/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://pypi.org/project/gradlint/"><img src="https://img.shields.io/pypi/v/gradlint.svg?cacheSeconds=3600" alt="PyPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
</p>

Fast, standalone **gradient-scheme quality control**, **b-vector flip / axis-permutation
detection**, and **auto-repair** for diffusion MRI.

GradLint is a quality-control *gate*. It runs in seconds before a diffusion pipeline starts: it catches the silent wrong-`bvec` error,
audits the b-value and gradient scheme, and — with `--apply-repair` — writes an authorized
correction together with a machine-readable provenance log. The input gradient files
are never modified in place unless explicitly requested.

---

## 👤 Author

**Marco Tagliaferri, PhD**
🏛️ [Center for Mind/Brain Sciences (CIMeC)](https://www.cimec.unitn.it/), University of Trento, Italy
[![Email](https://img.shields.io/badge/Email-marco.tagliaferri%40unitn.it-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.tagliaferri@unitn.it)
[![Email](https://img.shields.io/badge/Email-marco.tagliaferri93%40gmail.com-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.tagliaferri93@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-marcotag93-181717?style=flat&logo=github)](https://github.com/marcotag93)

If you use GradLint in your research, please cite the article:

> Tagliaferri, M., & Cattaneo, L. (2027). GradLint: A fast, open-source Rust tool for b-vector flip detection, gradient-scheme QC, and auto-repair in diffusion MRI. *Journal of Neuroscience Methods, 438*, 110942. [https://doi.org/10.1016/j.jneumeth.2026.110942](https://doi.org/10.1016/j.jneumeth.2026.110942)

**BibTeX:**

```bibtex
@article{Tagliaferri_GradLint_2027,
  author    = {Tagliaferri, Marco and Cattaneo, Luigi},
  title     = {{GradLint}: A fast, open-source {Rust} tool for b-vector flip detection, gradient-scheme {QC}, and auto-repair in diffusion {MRI}},
  journal   = {Journal of Neuroscience Methods},
  year      = {2027},
  volume    = {438},
  pages     = {110942},
  doi       = {10.1016/j.jneumeth.2026.110942},
  url       = {https://doi.org/10.1016/j.jneumeth.2026.110942}
}
```

Citation metadata is provided in [CITATION.cff](CITATION.cff) and is available through
GitHub's "Cite this repository" button, with the article as the preferred citation.

---

## Install

```bash
pip install gradlint
```

Alternatively, install the `gradlint` command in its own isolated environment with
[pipx](https://pipx.pypa.io/):

```bash
pipx install gradlint
```

Both routes install from the same pre-built PyPI wheels.

This installs the single `gradlint` command — every subcommand (`inspect`, `audit`,
`detect-flip`, `recompute-bval`) and every flag — plus the importable `gradlint`
Python package.
The command is a thin wrapper; all computation runs in the native Rust core compiled into
the wheel. The published wheels are pure-Rust and need no C toolchain.

### Build from source

The build backend is [maturin](https://www.maturin.rs/) (pulled in automatically), so a
Rust toolchain (≥ 1.88) is the only prerequisite:

```bash
pip install ./crates/py
```

### Faster decompression (`libdeflate`)

On large, fine-resolution scans (e.g. HCP 1.25 mm, 288 volumes) the audit is bound by
gzip decompression of the DWI. The opt-in `libdeflate` feature roughly halves the
decompress stage with **byte-identical output** (same verdict, same report). It is off by
default. Enable it at build time via either toolchain:

```bash
# cargo
cargo build --release -p gradlint-cli --features libdeflate

# pip
pip install ./crates/py --config-settings=build-args="--features libdeflate"
```

The feature compiles a small C library. On ~2 mm data the audit is already a few seconds,
so most users do not need it.

### Linker note for source builds

This applies to **every** source build — `cargo`, `pip install ./crates/py`, with or
without `libdeflate`. If linking fails with `rust-lld: error: undefined symbol: getauxval`,
a non-system linker is earlier on your `PATH` (common with FSL or conda toolchains). Export
the system linker first, then re-run the install or build command:

```bash
export PATH="/usr/bin:$PATH" CC=/usr/bin/gcc CXX=/usr/bin/g++
export RUSTFLAGS="-C linker=/usr/bin/gcc -C link-self-contained=no -C linker-features=-lld"
```

The variables must be exported in the same shell before building; a fresh shell needs them
again. The pre-built PyPI wheels are unaffected — this is only relevant when compiling from
source.

## Usage

GradLint is a single command-line tool with one importable Python package behind it.
Every subcommand and flag below — including `--bids`, `--profile`, and `--figures` — is
available from the same `gradlint` install; there is no separate or feature-reduced build.

Use `--nthreads N` to choose the number of worker threads (for example,
`--nthreads 8`); omit it to keep the default environment/automatic setting.
The Python API accepts `threads=N`. With `--profile`, the effective worker
count is printed alongside the timings.

### Command line

```bash
# Inspect the gradient scheme only (no image needed)
gradlint inspect --bvec dwi.bvec --bval dwi.bval

# Full audit: scheme QC + b-vector flip detection, write a JSON report
gradlint audit --bvec dwi.bvec --bval dwi.bval --dwi dwi.nii.gz \
  --mask wm.nii.gz --report report.json

# Repair after verifying volume-to-gradient pairing (writes a corrected copy)
gradlint audit --apply-repair --bvec dwi.bvec --bval dwi.bval --dwi dwi.nii.gz \
  --out-bvec dwi.fixed.bvec --out-bval dwi.fixed.bval --provenance prov.json

# Opt-in: recover b-values hidden in amplitude-encoded bvec norms (separate from repair)
gradlint recompute-bval --bvec dwi.bvec --bval dwi.bval \
  --out-bvec dwi.bvec.recovered --out-bval dwi.bval.recovered

# BIDS dataset: audit every *_dwi and write derivatives under derivatives/gradlint/
gradlint audit --bids /data/my_bids

# Audit with a per-stage timing breakdown (decompress / convert / fit / coherence)
gradlint audit --bvec dwi.bvec --bval dwi.bval --dwi dwi.nii.gz --profile

# Use a 0.5% margin (the default is 2%)
gradlint audit --bvec dwi.bvec --bval dwi.bval --dwi dwi.nii.gz \
  --margin-threshold 0.005

# Audit and write the HTML report, standard figures, and tensor glyph QC
gradlint audit --bvec dwi.bvec --bval dwi.bval --dwi dwi.nii.gz \
  --figures qc_figures
```

`audit` ranks all 48 candidate gradient conventions by fibre coherence,
mark the current table and the best-scoring convention, and end with a one-line verdict.
When a flip is detected, the fix is reported as a per-axis remap (e.g. `x=-x, y=+y, z=+z`).
Progress streams to stderr; the machine-readable verdict goes to stdout, so the run is
safe to pipe.

### Outcomes

For `audit`, exit `0` continues the pipeline, exit `3` stops for review, and exit `1` indicates an input or I/O error.

| Verdict | Exit | Meaning |
| --- | --- | --- |
| **PASS** | `0` | No signed axis-permutation error detected, or scheme-only QC passed without a DWI. |
| **WARN** | `3`; `0` if corrected | Correction withheld, inconclusive evidence, or scheme-quality warning. |
| **FLAG** | `0` | Confident flip detected and authorized correction written. |

**Consent & specificity.** Detection is specificity-first: ambiguous margins (below `--margin-threshold`, default `0.02` = 2%) emit `WARN` rather than auto-repairing.

- Writing requires `--apply-repair`; a thin-margin `WARN` also requires `--force-repair`. Without write consent — or with `--dry-run` — non-identity proposals return `WARN` (exit `3`) while `flip.decision` retains `FLAG` or `WARN`.
- `detect-flip` is diagnostic only (exits `0`, never writes, skips scheme gates).
- Verify volume-to-gradient pairing before applying corrections: GradLint evaluates the 48 discrete signed axis permutations (`±C` as one convention), not arbitrary preprocessing rotations or intra-shell reordering.
- Missing usable tensor fits or coherence samples exits `1`. Zero coherence or a tie between distinct conventions yields an inconclusive `WARN` that `--force-repair` cannot override.

**Checks & safeguards** (structured in `report.json` under `checks`, `notes`, `signal_bvalue`, `norm_stats`, and `image`):

| Check / Area | Behavior |
| --- | --- |
| **Report scope (`checks`)** | Optional schema-1 block recording `scheme`, `nifti_geometry`, `volume_count`, `discrete_48`, `signal_bvalue`, and `repair_write` (`executed`, `not_requested`, `unsupported`, or `inconclusive`). Cross-shell concordance, preprocessing rotations, and intra-shell order are marked `unsupported`. |
| **Geometry, masks & fit** | Requires a 4-D DWI with valid orthogonal NIfTI `sform`/`qform` (`sform` preferred; missing/singular/sheared headers fail) and a rank-7 DTI fit. Conflicting `sform`/`qform` handedness notes the mismatch and blocks repair (including `--dry-run`). Without `--mask`, GradLint builds an Otsu foreground-gated FA white-matter proxy; supplied 3-D/4-D masks are used as-is and must match the DWI grid and physical corners (no resampling; mismatched grids or volume counts exit `1`). |
| **Scheme & angular QC** | Advisory by default: checks shells, b0 drift (requires ≥ 2 b0s), DTI conditioning, duplicates, per-shell polarity balance (`full_sphere`/`half_sphere`/`imbalanced` for eddy review), unique axes, and even SH `l_max` (for CSD review). `--strict` promotes *severe* scheme findings (`PASS → WARN`) without affecting flip verdicts. |
| **Signal & b-values** | Advisory across all DWI volumes (sampled foreground medians, 0-based indices): flags nonpositive/dropped signal, abnormal b0 jumps/deviations, and DWI/shell attenuation inversions. Never alters verdicts, repairs, or exit codes, even under `--strict`. |
| **Amplitude-encoded bvecs** | When > 50% of non-b0 vectors deviate from unit length (`--norm-tolerance`, default `0.05`), `audit` emits `WARN` and blocks orientation repair (`amplitude_blocked`; `--strict` exits `1`). Recover b-values explicitly with `recompute-bval`. |
| **FSL ↔ MRtrix frames** | FSL `bvec` (image-relative, determinant x-flip) and MRtrix `.b` (world) are analyzed natively and converted through the image affine on cross-format output (`--out-grad` / `--out-bvec`), matching `mrinfo`. Divergent frames add an advisory note. |
| **Input & write safety** | Rejects empty, non-finite, or negative tables, mixed/partial gradient inputs, and path collisions across inputs, outputs, reports, provenance, figures, and `.bak` backups before writing; stages files beside destinations before publishing. |

### Options

All options are long form (`--name value` or `--name`; abbreviations disabled). Run `gradlint --help` or `gradlint <command> --help` for per-command usage.

**Inputs:**

- `--bvec FILE --bval FILE` — FSL gradient table (use either this pair or `--grad`).
- `--grad FILE` — MRtrix `.b` gradient table (`x y z b`).
- `--dwi FILE` — 4-D DWI NIfTI (`.nii`/`.nii.gz`); required for flip detection, optional header-only on `recompute-bval`.
- `--mask FILE` — optional 3-D/4-D brain or WM mask (a WM mask yields wider margins).

**Scheme & detection tuning:**

- `--tolerance F` — relative shell-clustering tolerance (default `0.05`).
- `--b0-threshold F` — maximum b-value treated as b0 (default `50`).
- `--shell B` — working shell for the DTI fit (default: auto near `b = 1000`).
- `--step VOXELS` — coherence sampling step in voxels (`audit`/`detect-flip`; default: auto ≈ 4 mm).
- `--step-mm MM` — *experimental* physical step in mm (`detect-flip` only; mutually exclusive with `--step`; threshold unvalidated).
- `--margin-threshold F` — relative margin for `FLAG` (`audit`/`detect-flip`; default `0.02` = 2%, without changing ranking).
- `--strict` — promote severe scheme issues (`PASS → WARN`) and exit `1` on majority amplitude-encoded bvecs.
- `--norm-tolerance F` — unit-norm tolerance for the amplitude-encoding check (default `0.05`).

**Reports & figures:**

- `--report FILE` — write canonical JSON report (with optional `image`, `checks`, and `signal_bvalue` metadata; write failure exits `1`).
- `--figures DIR` — write self-contained `report.html` + figure PNGs (lazy-loads `matplotlib`/`jinja2`; rendering errors warn to stderr without changing QC exit codes). Image runs add `glyphs.png` reusing the detection tensor fit.
- `--glyph-center I,J,K` — 0-based native voxel center for the glyph ROI (`audit`/`detect-flip` with `--figures` + `--dwi`; mutually exclusive with `--glyph-roi`).
- `--glyph-roi {auto,inferior,both}` — glyph ROI mode: `auto` (central/supratentorial high-FA density), `inferior`, or `both` (also writes and embeds `glyphs_inferior.png`).

**Authorized repair** (`audit` only; requires `--dwi`, `--out-bvec`, `--out-bval`; incompatible with `--bids`/`--profile`):

- `--apply-repair` — authorize writing corrected gradients on `FLAG`.
- `--force-repair` — also write on thin-margin `WARN` (requires `--apply-repair`; cannot override inconclusive/blocked states).
- `--out-bvec FILE` / `--out-bval FILE` / `--out-grad FILE` — corrected outputs (require `--apply-repair` or `--dry-run`).
- `--provenance FILE` — write JSON provenance log (includes geometry/frame metadata).
- `--dry-run` — preview proposed repair without writing.
- `--force` — overwrite existing outputs (keeps `.bak` backups).

**`recompute-bval`** (opt-in b-value recovery from single-shell amplitude-encoded bvecs; never run from `audit`):

- `--out-bvec FILE --out-bval FILE` / `--out-grad FILE` — recovered outputs (omitting creates `.recovered` siblings; multi-shell supports `--dry-run` preview only).
- `--dwi FILE` — optional NIfTI for header-only `FSL ↔ MRtrix .b` frame conversion (validates geometry/handedness without reading voxel data).
- `--b0-threshold F`, `--provenance FILE`, `--dry-run`, `--force` — b0 cutoff, provenance log, preview, and overwrite with `.bak` backup.

**Batch & profiling** (`audit` only):

- `--bids DIR` — audit all `sub-*/[ses-*/]dwi/*_dwi.nii[.gz]` using [BIDS inheritance](https://bids-specification.readthedocs.io/en/stable/common-principles.html#the-inheritance-principle) (supports `.bvecs`/`.bvals` and auto-matched masks; never writes repairs). Writes per-run reports and `derivatives/gradlint/dataset_summary.json` (partial coverage exits `3`; no evaluated runs exits `1`).
- `--tsv` — with `--bids`, also export `dataset_summary.tsv` (`n/a` for missing values).
- `--profile` — print per-stage timings (`decompress`, `convert`, `fit`, `coherence`) and worker count (requires `--dwi`).

**Global:**

- `--nthreads N`, `-h`/`--help`, `-v`/`--version` (package/core version and `libdeflate: on|off`). Output is coloured on a TTY and plain when piped (`NO_COLOR`).

### Python

```python
from pathlib import Path
import gradlint as gg

report = gg.audit("dwi.bvec", "dwi.bval", dwi="dwi.nii.gz")
print(report.status, report.flip.best.label)

# Authorized repair (after verifying volume-to-gradient pairing):
fixed = gg.audit(
    "dwi.bvec", "dwi.bval", dwi="dwi.nii.gz", apply_repair=True,
    out_bvec="dwi.fixed.bvec", out_bval="dwi.fixed.bval",
    provenance="provenance.json",
)

# BIDS batch audit (typed BidsSummary) and stage profiling (AuditProfile):
summary = gg.audit_bids("/data/my_bids", tsv=True)
report, profile = gg.audit_profiled("dwi.nii.gz", "dwi.bvec", "dwi.bval")

# Render self-contained HTML (figures embedded):
Path("report.html").write_text(gg.render_html(report), encoding="utf-8")
```

`inspect`, `audit`, `audit_profiled`, and `detect_flip` accept `report_path=` for native JSON output and release the Python GIL during native work; `load_report("report.json")` and `gradlint.report.figures.save_figures(report, Path("figures"))` render standard figures without re-reading the DWI (Jinja2/Matplotlib load lazily; `build_figures`, `save_figures`, and `render_html` also accept `glyph_center=`/`glyph_roi=`).

**Glyph QC (`glyphs.png`).** Generated only on image-based CLI runs with `--figures` (tensor fields are not stored in `report.json`). Columns show the input table, the best candidate (with explicit applied, force-applied, withheld, preview, dry-run, or PASS status), and anatomical locators on identical voxels and backgrounds, with native-to-nearest-RAS axis mapping, obliquity angle, and per-view glyph counts. Without `--mask`, display uses a square-root Otsu `b0` foreground (`FA ≥ 0.20` visual filter) so deep white matter remains visible alongside T2-bright CSF without altering coherence scoring. Verify curved/oblique tracts rather than purely cardinal tracts (flip-invariant under `v1 ≡ −v1`), and account for single-tensor limits in crossing fibers, lesions, and partial-volume regions.

### Example notebook

A runnable [quickstart notebook](examples/quickstart.ipynb) walks through the full
workflow — inspect, audit, authorize correction, and verify — on a public diffusion MRI example,
downloaded automatically on first run. It needs only
`pip install gradlint dipy`.

## Layout

```
crates/core   Rust core: I/O, metrics, DTI fit, coherence index, repair, BIDS batch
crates/cli    Internal reference binary over the same core (not the published CLI)
crates/py     Python bindings (PyO3 / maturin), the gradlint CLI, and report rendering
tests/        Cross-language smoke and integration tests
```

Data flows one way: the Rust core computes every metric and emits a canonical JSON
report, which the Python layer renders to Markdown/HTML. With `--figures`, the core also
returns the already-fitted tensor field needed for glyph rendering; it is not fitted a
second time. No metric logic is duplicated in Python.

## Validation

GradLint was compared with MRtrix3 `dwigradcheck` on three multi-shell DWI cohorts:
HCP1200 (N = 105), single-site (N = 57), and OpenNeuro ds007908 (N = 28).
Testing covered acquired tables and injected axis flips under Rician noise and
direction-count reduction:

- **0 false repairs** on 133 clean acquired tables.
- **1106/1106 correct top-ranked conventions**, with 100% antipode-aware agreement
  with `dwigradcheck`; all **1022 FLAG repairs** matched the oracle, while
  **84 WARN cases** withheld repair. Writing requires `--apply-repair` for FLAG
  output and both repair flags for WARN output.
- Frame-aware FSL ↔ MRtrix emission passed all numerical comparisons in
  **190/190 subjects** through both input routes.

With GradLint 1.1.5 and libdeflate, median paired speed-ups were **12.90–23.25×**
at eight threads per tool and **5.27–8.91×** with automatic/default threading
across the three tested cohort groups. These results concern the tested
axis flips; they do not establish repair safety for errors outside that model.

## Development

Requires a Rust toolchain (≥ 1.88), Python (≥ 3.10), and
[maturin](https://www.maturin.rs/).

```bash
# Rust
cargo test --workspace --exclude gradlint-py
cargo clippy --workspace --exclude gradlint-py -- -D warnings

# Python bindings: editable dev install into the active virtual environment
maturin develop --release -m crates/py/Cargo.toml
pytest
```

`maturin develop` rebuilds the native extension into the current virtual environment on
each call — use it while iterating on the Rust core.

## License

MIT — see [LICENSE](LICENSE).
