from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

import gradlint as gg

DIRECTIONS = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.7071, 0.7071, 0.0],
    [0.7071, 0.0, 0.7071],
    [0.0, 0.7071, 0.7071],
    [0.5774, 0.5774, 0.5774],
]
BVALS = [0.0] + [1000.0] * 7


def write_nifti(path: str, data: np.ndarray, voxel: float = 2.0) -> None:
    data = np.asarray(data, dtype="<f4")
    dim = ([data.ndim] + list(data.shape) + [1] * 7)[:8]
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, *[int(d) for d in dim])
    struct.pack_into("<h", hdr, 70, 16)  # datatype float32
    struct.pack_into("<h", hdr, 72, 32)  # bitpix
    struct.pack_into("<8f", hdr, 76, 1.0, voxel, voxel, voxel, 1.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)  # vox_offset
    struct.pack_into("<f", hdr, 112, 1.0)  # scl_slope
    struct.pack_into("<h", hdr, 254, 1)  # sform_code
    # Radiological (negative-determinant) affine, so the FSL frame map is the
    # identity and the phantom — synthesized directly in voxel space — is audited
    # in its own convention (a positive determinant would add an x-flip).
    struct.pack_into("<4f", hdr, 280, -voxel, 0.0, 0.0, 0.0)
    struct.pack_into("<4f", hdr, 296, 0.0, voxel, 0.0, 0.0)
    struct.pack_into("<4f", hdr, 312, 0.0, 0.0, voxel, 0.0)
    hdr[344:348] = b"n+1\x00"
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(data.tobytes(order="F"))


def crossing_phantom(n: int = 23, radius: float = 1.0) -> np.ndarray:
    c = (n - 1) / 2.0
    axes = [np.array(a, float) for a in ([3.0, 1.0, 2.0], [-1.0, 3.0, 1.0])]
    axes = [a / np.linalg.norm(a) for a in axes]
    tensors = [np.eye(3) * 0.3e-3 + (1.7e-3 - 0.3e-3) * np.outer(a, a) for a in axes]
    grad = np.array(DIRECTIONS, float)
    bvals = np.array(BVALS, float)
    out = np.zeros((n, n, n, len(BVALS)), dtype=float)
    for x in range(n):
        for y in range(n):
            for z in range(n):
                p = np.array([x - c, y - c, z - c])
                acc = np.zeros(len(BVALS))
                count = 0
                for a, d in zip(axes, tensors, strict=True):
                    perp = p - (p @ a) * a
                    if np.linalg.norm(perp) <= radius:
                        q = np.sum((grad @ d) * grad, axis=1)
                        acc += np.exp(-bvals * q)
                        count += 1
                if count:
                    out[x, y, z] = 1000.0 * acc / count
    return out


def write_bvec(path: str, directions: list[list[float]]) -> None:
    rows = [[d[axis] for d in directions] for axis in range(3)]
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(" ".join(str(v) for v in row) + "\n")


def write_scheme(directory: str, directions: list[list[float]]) -> tuple[str, str]:
    bvec = os.path.join(directory, "dwi.bvec")
    bval = os.path.join(directory, "dwi.bval")
    write_bvec(bvec, directions)
    with open(bval, "w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in BVALS) + "\n")
    return bvec, bval


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    d = str(tmp_path_factory.mktemp("dwi"))
    bvec, bval = write_scheme(d, DIRECTIONS)
    dwi = os.path.join(d, "dwi.nii")
    write_nifti(dwi, crossing_phantom())
    flipped = [[-x, y, z] for x, y, z in DIRECTIONS]
    bvec_flipped = os.path.join(d, "dwi_flipped.bvec")
    write_bvec(bvec_flipped, flipped)
    return {
        "dir": d,
        "bvec": bvec,
        "bval": bval,
        "dwi": dwi,
        "bvec_flipped": bvec_flipped,
    }


def test_gradient_bytes_and_shell_selection(tmp_path: Path) -> None:
    from gradlint import _gradlint
    from gradlint.cli import main

    root = tmp_path / "sub-test" / "dwi"
    root.mkdir(parents=True)
    base = root / "sub-test_dwi"
    vec, val, grad, dwi = (
        base.with_suffix(ext) for ext in (".bvec", ".bval", ".b", ".nii")
    )
    directions = DIRECTIONS + DIRECTIONS[1:]
    values = [75] + [980] * 7 + [1020] * 7
    write_bvec(str(vec), directions)
    val.write_bytes(("  ".join(map(str, values)) + "\r\n").encode())
    grad.write_bytes(
        b"# gradient table\r\n"
        + "".join(
            f"{x} {y} {z} {b}\r\n"
            for (x, y, z), b in zip(directions, values, strict=True)
        ).encode()
    )
    data = crossing_phantom(11)
    write_nifti(str(dwi), np.concatenate((data, data[..., 1:]), axis=3))
    opts = dict(b0_threshold=75.0, tolerance=0.01)
    fsl = dict(bvec=str(vec), bval=str(val))

    def check(report: dict, paths: list[Path]) -> None:
        for item, path in zip(report["inputs"], paths, strict=True):
            raw = path.read_bytes()
            assert item["sha256"] == hashlib.sha256(raw).hexdigest()
            assert item["bytes"] == len(raw)
        assert report["shells"]["b0"]["indices"] == [0]
        assert len(report["shells"]["shells"]) == 3

    check(json.loads(_gradlint.inspect(grad=str(grad), **opts)), [grad])
    report = json.loads(_gradlint.audit(dwi=str(dwi), **fsl, **opts))
    check(report, [vec, val])
    assert report["flip"]["working_b"] == 980
    assert main(
        [
            "audit",
            "--bids",
            str(tmp_path),
            "--b0-threshold",
            "75",
            "--tolerance",
            "0.01",
        ]
    ) in (0, 3)
    output = tmp_path / "derivatives" / "gradlint" / "sub-test_dwi_report.json"
    batch = json.loads(output.read_text())
    check(batch, [vec, val])
    assert batch["flip"] == report["flip"]


def test_inspect_returns_scheme_only(dataset: dict[str, str]) -> None:
    report = gg.inspect(dataset["bvec"], dataset["bval"])
    assert report.status == "PASS"
    assert report.shells is not None
    assert report.flip is None
    assert report.checks["scheme"].outcome == "PASS"
    assert report.checks["discrete_48"].state == "not_requested"
    assert report.checks["signal_bvalue"].state == "not_requested"
    assert "intra_shell_order" in gg.render_markdown(report)
    assert "preprocessing_rotation" in gg.render_html(report, with_figures=False)


@pytest.mark.parametrize(
    ("pattern", "b", "sampling", "unique", "degree", "condition"),
    [
        ("full", 2000, "full_sphere", 58, 8, 4.62),
        ("half", 700, "half_sphere", 64, 8, 1.65),
        ("pairs", 2000, "full_sphere", 32, 6, 2.62),
        ("cap", 2000, "imbalanced", 64, 2, 8.53),
        ("plane", 2000, "imbalanced", 21, 0, 1.0),
    ],
)
def test_angular_sampling(
    tmp_path: Path,
    pattern: str,
    b: int,
    sampling: str,
    unique: int,
    degree: int,
    condition: float,
) -> None:
    n = 32 if pattern == "pairs" else 64
    i = np.arange(n) + 0.5
    azimuth = i * np.pi * (3 - np.sqrt(5))
    z = i / n if pattern in ("half", "pairs") else 2 * i / n - 1
    if pattern == "cap":
        z = 0.85 + 0.1 * z
    elif pattern == "plane":
        z = np.zeros(n)
    radius = np.sqrt(1 - z**2)
    dirs = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    if pattern == "pairs":
        dirs = np.vstack((dirs, -dirs))
    path = tmp_path / "scheme.b"
    np.savetxt(path, np.column_stack((dirs, np.full(64, b))))
    report = gg.inspect(grad=str(path))
    strict = gg.inspect(grad=str(path), strict=True)
    assert report.status == "PASS"
    assert strict.status == ("WARN" if pattern == "plane" else "PASS")
    assert report.angular == strict.angular
    shell = report.angular.shells[0]
    assert shell.count == 64 and shell.meets_csd_minimum
    assert shell.sampling == sampling
    assert shell.mean_resultant_length == pytest.approx(np.linalg.norm(dirs.mean(0)))
    assert shell.unique_directions == unique
    assert shell.l_max == degree
    assert shell.sh_condition_number == pytest.approx(condition, abs=0.005)
    assert any("eddy" in note for note in report.notes)
    assert any("CSD" in note for note in report.notes) == (pattern != "full")
    assert shell.angular_detail in gg.render_markdown(report)
    assert shell.angular_detail in gg.render_html(report, with_figures=False)


def test_inspect_emits_scheme_note(dataset: dict[str, str]) -> None:
    report = gg.inspect(dataset["bvec"], dataset["bval"])
    # The 7-direction shell is below the recommended 30: an advisory note, but
    # not a severe issue, so the status stays PASS even without --strict.
    assert report.status == "PASS"
    assert any("recommended" in n for n in report.notes)


def test_strict_promotes_severe_scheme_to_warn(tmp_path: Path) -> None:
    # 5 directions in the b=1000 shell, below the DTI minimum of 6: a severe
    # scheme issue that --strict promotes from PASS to WARN.
    bvec = tmp_path / "few.bvec"
    bval = tmp_path / "few.bval"
    write_bvec(str(bvec), DIRECTIONS[:6])
    bval.write_text(" ".join(str(v) for v in BVALS[:6]) + "\n", encoding="utf-8")

    lenient = gg.inspect(str(bvec), str(bval))
    assert lenient.status == "PASS"
    assert any("DTI minimum" in n for n in lenient.notes)

    strict = gg.inspect(str(bvec), str(bval), strict=True)
    assert strict.status == "WARN"


def test_audit_without_image_skips_flip(dataset: dict[str, str]) -> None:
    report = gg.audit(dataset["bvec"], dataset["bval"])
    assert report.flip is None
    assert report.b0_drift is None
    assert report.checks["nifti_geometry"].state == "not_requested"
    assert report.checks["repair_write"].state == "not_requested"


def test_audit_with_image_includes_flip(dataset: dict[str, str]) -> None:
    report = gg.audit(dataset["bvec"], dataset["bval"], dwi=dataset["dwi"])
    assert report.flip is not None
    assert len(report.flip.ranking) == 48
    assert report.b0_drift is not None
    assert report.checks["nifti_geometry"].outcome == "PASS"
    assert report.checks["volume_count"].outcome == "PASS"
    assert report.checks["intra_shell_order"].state == "unsupported"
    assert report.checks["discrete_48"].outcome == report.flip.decision
    # A consistent table must never be auto-repaired (specificity first).
    assert report.status != "FLAG"


def test_detect_flip_returns_ranking(dataset: dict[str, str]) -> None:
    report = gg.detect_flip(dataset["dwi"], dataset["bvec"], dataset["bval"])
    assert report.checks["scheme"].state == "not_requested"
    assert report.checks["repair_write"].state == "not_requested"
    assert report.checks["discrete_48"].outcome == report.flip.decision
    assert report.flip is not None
    assert len(report.flip.ranking) == 48


def test_margin_threshold_changes_verdict_not_candidate(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    import json

    from gradlint.cli import main

    baseline = gg.detect_flip(dataset["dwi"], dataset["bvec_flipped"], dataset["bval"])
    assert baseline.flip is not None
    assert not baseline.flip.best.is_identity
    margin = baseline.flip.relative_margin
    assert 0 < margin < 1
    low_value = margin / 2
    high_value = (margin + 1) / 2
    low = gg.detect_flip(
        dataset["dwi"],
        dataset["bvec_flipped"],
        dataset["bval"],
        margin_threshold=low_value,
    )
    report_path = tmp_path / "high_threshold.json"
    exit_code = main(
        [
            "detect-flip",
            "--dwi",
            dataset["dwi"],
            "--bvec",
            dataset["bvec_flipped"],
            "--bval",
            dataset["bval"],
            "--margin-threshold",
            str(high_value),
            "--report",
            str(report_path),
        ]
    )
    high = json.loads(report_path.read_text(encoding="utf-8"))
    assert exit_code == 3
    assert low.status == "FLAG"
    assert high["status"] == "WARN"
    assert low.flip is not None
    assert low.flip.best.label == baseline.flip.best.label
    assert high["flip"]["best"]["label"] == baseline.flip.best.label
    assert low.flip.margin_threshold == low_value
    assert high["flip"]["margin_threshold"] == high_value
    assert high["flip"]["relative_margin"] == pytest.approx(margin)

    low_bvec = tmp_path / "low.bvec"
    low_bval = tmp_path / "low.bval"
    low_repair = gg.audit(
        dwi=dataset["dwi"],
        out_bvec=str(low_bvec),
        out_bval=str(low_bval),
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
        margin_threshold=low_value,
        apply_repair=True,
    )
    high_bvec = tmp_path / "high.bvec"
    high_bval = tmp_path / "high.bval"
    high_repair = gg.audit(
        dwi=dataset["dwi"],
        out_bvec=str(high_bvec),
        out_bval=str(high_bval),
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
        margin_threshold=high_value,
        apply_repair=True,
    )
    assert low_repair.status == "FLAG"
    assert low_bvec.exists() and low_bval.exists()
    assert high_repair.status == "WARN"
    assert not high_bvec.exists() and not high_bval.exists()


def test_invalid_margin_threshold_is_rejected(dataset: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="margin threshold"):
        gg.detect_flip(
            dataset["dwi"],
            dataset["bvec_flipped"],
            dataset["bval"],
            margin_threshold=float("nan"),
        )


def test_cli_figures_include_glyph_png_and_html(
    dataset: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gradlint.cli import main

    output = tmp_path / "figures"
    code = main(
        [
            "detect-flip",
            "--dwi",
            dataset["dwi"],
            "--bvec",
            dataset["bvec"],
            "--bval",
            dataset["bval"],
            "--figures",
            str(output),
        ]
    )

    assert code in {0, 3}
    assert (output / "glyphs.png").read_bytes().startswith(b"\x89PNG")
    assert 'alt="tensor glyph orientation"' in (output / "report.html").read_text(
        encoding="utf-8"
    )

    capsys.readouterr()
    args = ["inspect", "--bvec", dataset["bvec"], "--bval", dataset["bval"]]
    assert main([*args, "--figures", str(output)]) == 0
    inventory = capsys.readouterr().out
    assert "report.html" in inventory and "sphere.png" in inventory
    assert "glyphs.png" not in inventory and (output / "glyphs.png").exists()


def test_cli_glyph_roi_and_center_preserve_report(
    dataset: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gradlint.cli import main

    base_report = tmp_path / "base.json"
    dual_report = tmp_path / "dual.json"
    custom_report = tmp_path / "custom.json"
    dual_dir = tmp_path / "dual_figs"
    custom_dir = tmp_path / "custom_figs"
    oob_dir = tmp_path / "oob_figs"

    base_args = [
        "audit",
        "--dwi",
        dataset["dwi"],
        "--bvec",
        dataset["bvec"],
        "--bval",
        dataset["bval"],
    ]
    code_base = main([*base_args, "--report", str(base_report)])
    code_dual = main(
        [
            *base_args,
            "--report",
            str(dual_report),
            "--figures",
            str(dual_dir),
            "--glyph-roi",
            "both",
        ]
    )
    code_custom = main(
        [
            *base_args,
            "--report",
            str(custom_report),
            "--figures",
            str(custom_dir),
            "--glyph-center",
            "6,6,6",
        ]
    )

    assert code_base == code_dual == code_custom
    for path in (dual_dir / "glyphs.png", dual_dir / "glyphs_inferior.png"):
        assert path.read_bytes().startswith(b"\x89PNG")
    html = (dual_dir / "report.html").read_text(encoding="utf-8")
    assert 'alt="tensor glyph orientation"' in html
    assert 'alt="tensor glyph orientation (inferior ROI)"' in html
    assert (custom_dir / "glyphs.png").read_bytes().startswith(b"\x89PNG")
    assert not (custom_dir / "glyphs_inferior.png").exists()

    rep_base = json.loads(base_report.read_text(encoding="utf-8"))
    rep_dual = json.loads(dual_report.read_text(encoding="utf-8"))
    rep_custom = json.loads(custom_report.read_text(encoding="utf-8"))
    for rep in (rep_base, rep_dual, rep_custom):
        rep.pop("timestamp")
    assert rep_base == rep_dual == rep_custom

    capsys.readouterr()
    code_oob = main(
        [
            *base_args,
            "--figures",
            str(oob_dir),
            "--glyph-center",
            "99,0,0",
        ]
    )
    assert code_oob == code_base
    assert "out of bounds" in capsys.readouterr().err


def test_audit_rejects_gradient_volume_mismatch(dataset: dict[str, str]) -> None:
    short_bvec = os.path.join(dataset["dir"], "short.bvec")
    short_bval = os.path.join(dataset["dir"], "short.bval")
    write_bvec(short_bvec, DIRECTIONS[:-1])
    with open(short_bval, "w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in BVALS[:-1]) + "\n")
    with pytest.raises(ValueError, match="volume mismatch"):
        gg.audit(short_bvec, short_bval, dwi=dataset["dwi"])


def test_audit_rejects_mask_grid_mismatch(dataset: dict[str, str]) -> None:
    mask = os.path.join(dataset["dir"], "mask_wrong.nii")
    write_nifti(mask, np.ones((3, 3, 3), dtype="<f4"))
    with pytest.raises(ValueError, match="mask grid mismatch"):
        gg.audit(dataset["bvec"], dataset["bval"], dwi=dataset["dwi"], mask=mask)


def test_audit_repair_dry_run_never_writes(dataset: dict[str, str]) -> None:
    out_bvec = os.path.join(dataset["dir"], "dry.bvec")
    out_bval = os.path.join(dataset["dir"], "dry.bval")
    report = gg.audit(
        dwi=dataset["dwi"],
        out_bvec=out_bvec,
        out_bval=out_bval,
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
        dry_run=True,
    )
    assert report.flip is not None
    assert not Path(out_bvec).exists()
    assert not Path(out_bval).exists()


def test_audit_repair_consistent_table_writes_nothing(dataset: dict[str, str]) -> None:
    out_bvec = os.path.join(dataset["dir"], "noop.bvec")
    out_bval = os.path.join(dataset["dir"], "noop.bval")
    report = gg.audit(
        dwi=dataset["dwi"],
        out_bvec=out_bvec,
        out_bval=out_bval,
        bvec=dataset["bvec"],
        bval=dataset["bval"],
        apply_repair=True,
    )
    assert report.status != "FLAG"
    assert report.repair is None
    assert not Path(out_bvec).exists()


def _amplitude_scheme(directory: str) -> tuple[str, str]:
    # Constant nominal bval (3000); the true weighting hides in |g| = sqrt(b / 3000).
    ratios = [1.0, 2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 1.0]
    axes = [0, 1, 2, 0, 1, 2]
    directions = [[0.0, 0.0, 0.0]]
    for axis, ratio in zip(axes, ratios, strict=True):
        d = [0.0, 0.0, 0.0]
        d[axis] = ratio**0.5
        directions.append(d)
    bvals = [0.0] + [3000.0] * len(ratios)
    bvec = os.path.join(directory, "amp.bvec")
    bval = os.path.join(directory, "amp.bval")
    write_bvec(bvec, directions)
    with open(bval, "w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in bvals) + "\n")
    return bvec, bval


def test_inspect_clean_table_has_unit_norms(dataset: dict[str, str]) -> None:
    report = gg.inspect(dataset["bvec"], dataset["bval"])
    assert report.status == "PASS"
    assert report.norm_stats is not None
    assert report.norm_stats.non_unit_count == 0


def test_inspect_warns_on_amplitude_encoded(tmp_path: Path) -> None:
    bvec, bval = _amplitude_scheme(str(tmp_path))
    report = gg.inspect(bvec, bval)
    assert report.status == "WARN"
    assert report.norm_stats is not None
    assert report.norm_stats.non_unit_fraction > 0.5
    assert any("amplitude-encoded" in n for n in report.notes)


def test_inspect_strict_hard_errors_on_amplitude_encoded(tmp_path: Path) -> None:
    bvec, bval = _amplitude_scheme(str(tmp_path))
    with pytest.raises(ValueError, match="amplitude-encoded"):
        gg.inspect(bvec, bval, strict=True)


def test_recompute_bval_recovers_multishell(tmp_path: Path) -> None:
    bvec, bval = _amplitude_scheme(str(tmp_path))
    out_bvec = os.path.join(str(tmp_path), "rec.bvec")
    out_bval = os.path.join(str(tmp_path), "rec.bval")
    summary = gg.recompute_bval(out_bvec, out_bval, bvec=bvec, bval=bval)
    after = sorted(s["nominal_b"] for s in summary["after"])
    assert after == [0.0, 1000.0, 2000.0, 3000.0]
    np.testing.assert_array_equal(
        np.loadtxt(out_bval), [0.0, 3000.0, 2000.0, 1000.0, 2000.0, 1000.0, 3000.0]
    )
    recovered = np.loadtxt(out_bvec).T
    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(recovered, expected, rtol=0, atol=2e-6)
    report = gg.inspect(out_bvec, out_bval)
    assert report.status == "PASS"
    assert report.norm_stats is not None
    assert report.norm_stats.non_unit_count == 0


def test_recompute_force_overwrites_inputs_and_keeps_backups(tmp_path: Path) -> None:
    from gradlint.cli import main

    bvec, bval = _amplitude_scheme(str(tmp_path))
    original_bvec = Path(bvec).read_bytes()
    original_bval = Path(bval).read_bytes()

    code = main(
        [
            "recompute-bval",
            "--bvec",
            bvec,
            "--bval",
            bval,
            "--force",
        ]
    )

    assert code == 0
    assert Path(f"{bvec}.bak").read_bytes() == original_bvec
    assert Path(f"{bval}.bak").read_bytes() == original_bval
    assert Path(bvec).read_bytes() != original_bvec
    assert Path(bval).read_bytes() != original_bval


def test_all_b0_no_false_positive(tmp_path: Path) -> None:
    bvec = os.path.join(str(tmp_path), "b0.bvec")
    bval = os.path.join(str(tmp_path), "b0.bval")
    write_bvec(bvec, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with open(bval, "w", encoding="utf-8") as f:
        f.write("0 0\n")
    report = gg.inspect(bvec, bval, strict=True)
    assert report.status == "PASS"
    assert report.norm_stats is not None
    assert report.norm_stats.non_b0_count == 0


def test_thread_pools_preserve_reports_and_repairs(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    from gradlint import _gradlint

    kwargs = dict(
        dwi=dataset["dwi"],
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
    )
    baseline_json, default_profile = _gradlint.audit_profiled(**kwargs)
    baseline = json.loads(baseline_json)
    repaired = []
    for threads in (1, 2, 4, 8, 16, 1):
        raw, profile = _gradlint.audit_profiled(**kwargs, threads=threads)
        report = json.loads(raw)
        assert profile["threads"] == threads
        assert report.keys() == baseline.keys()
        assert report["status"] == baseline["status"]
        assert report["flip"] == baseline["flip"]
        ordinary = json.loads(_gradlint.audit(**kwargs, threads=threads))
        assert ordinary["flip"] == baseline["flip"]
        bvec = tmp_path / f"{len(repaired)}.bvec"
        bval = tmp_path / f"{len(repaired)}.bval"
        gg.audit(
            out_bvec=str(bvec),
            out_bval=str(bval),
            **kwargs,
            threads=threads,
            apply_repair=True,
        )
        repaired.append((bvec.read_bytes(), bval.read_bytes()))
        withheld_bvec = tmp_path / f"warn-{len(repaired)}.bvec"
        withheld_bval = tmp_path / f"warn-{len(repaired)}.bval"
        withheld = gg.audit(
            out_bvec=str(withheld_bvec),
            out_bval=str(withheld_bval),
            **kwargs,
            threads=threads,
            margin_threshold=1.0,
            apply_repair=True,
        )
        assert withheld.status == "WARN"
        assert not withheld_bvec.exists()
        assert not withheld_bval.exists()
    assert all(files == repaired[0] for files in repaired)
    _, profile = _gradlint.audit_profiled(**kwargs)
    assert profile["threads"] == default_profile["threads"]


def test_nthreads_cli_and_invalid_count(
    dataset: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    from gradlint.cli import main

    args = [
        "audit",
        "--bvec",
        dataset["bvec"],
        "--bval",
        dataset["bval"],
        "--dwi",
        dataset["dwi"],
        "--profile",
    ]
    for count, arguments in (
        (1, ["--nthreads", "1"] + args),
        (2, args + ["--nthreads", "2"]),
    ):
        assert main(arguments) == 0
        assert f"threads: {count}" in capsys.readouterr().out
    assert main(args + ["--nthreads", "0"]) == 1
    assert main(["audit", "--bids", dataset["dir"], "--nthreads", "0"]) == 1
    assert "positive integer" in capsys.readouterr().err
    with pytest.raises(ValueError, match="positive integer"):
        gg.audit(dataset["bvec"], dataset["bval"], threads=0)


@pytest.mark.parametrize("margin_threshold", [0.000001, 1.0])
@pytest.mark.parametrize("apply_repair", [False, True])
@pytest.mark.parametrize("force_repair", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_audit_repair_write_consent_matrix(
    dataset: dict[str, str],
    tmp_path: Path,
    margin_threshold: float,
    apply_repair: bool,
    force_repair: bool,
    dry_run: bool,
) -> None:
    from gradlint.cli import _report_exit_code

    paths = [tmp_path / name for name in ("out.bvec", "out.bval", "out.b", "prov.json")]
    before = Path(dataset["bvec_flipped"]).read_bytes()
    outputs = (
        dict(
            out_bvec=str(paths[0]),
            out_bval=str(paths[1]),
            out_grad=str(paths[2]),
            provenance=str(paths[3]),
        )
        if apply_repair or dry_run
        else {}
    )
    report = gg.audit(
        dwi=dataset["dwi"],
        **outputs,
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
        margin_threshold=margin_threshold,
        apply_repair=apply_repair,
        force_repair=force_repair,
        dry_run=dry_run,
        in_place=True,
        threads=2,
    )
    assert report.flip is not None
    decision = "FLAG" if margin_threshold < 1.0 else "WARN"
    assert report.flip.decision == decision
    written = apply_repair and not dry_run and (decision == "FLAG" or force_repair)
    if written:
        outcome = "forced" if decision == "WARN" else "applied"
    elif dry_run and (decision == "FLAG" or force_repair):
        outcome = "dry_run"
    elif apply_repair or dry_run:
        outcome = "force_required"
    else:
        outcome = "consent_required"
    assert report.checks["repair_write"].outcome == outcome
    assert report.checks["discrete_48"].outcome == decision
    assert all(path.exists() == written for path in paths)
    markdown = gg.render_markdown(report)
    assert ("## Applied repair" in markdown) == written
    if report.repair and dry_run:
        assert "no files written" in markdown
    assert _report_exit_code(report) == (0 if written else 3)
    assert report.status == ("FLAG" if written and decision == "FLAG" else "WARN")
    if written:
        assert report.repair is not None
        assert len(report.repair.outputs) == 3
        np.testing.assert_array_equal(np.loadtxt(paths[1]), np.loadtxt(dataset["bval"]))
        world = np.loadtxt(paths[2])
        expected_world = np.loadtxt(paths[0]).T * [-1, 1, 1]
        np.testing.assert_allclose(world[:, :3], expected_world, atol=1e-6)
        np.testing.assert_array_equal(world[:, 3], np.loadtxt(paths[1]))
        provenance = json.loads(paths[3].read_text())
        assert any("--apply-repair" in note for note in provenance["notes"])
    else:
        assert report.repair is None or not report.repair.outputs
        assert not list(tmp_path.glob("*.bak*"))
    assert Path(dataset["bvec_flipped"]).read_bytes() == before


@pytest.mark.parametrize("apply_repair", [False, True])
@pytest.mark.parametrize("force_repair", [False, True])
def test_audit_repair_cli_write_consent(
    dataset: dict[str, str], tmp_path: Path, apply_repair: bool, force_repair: bool
) -> None:
    from gradlint.cli import main
    from gradlint.report.model import correction_presentation

    report_path = tmp_path / "report.json"
    output = tmp_path / "fixed.bvec"
    args = [
        "audit",
        "--dwi",
        dataset["dwi"],
        "--bvec",
        dataset["bvec_flipped"],
        "--bval",
        dataset["bval"],
        "--out-bvec",
        str(output),
        "--out-bval",
        str(tmp_path / "fixed.bval"),
        "--report",
        str(report_path),
        "--margin-threshold",
        "0.000001",
        "--nthreads",
        "2",
    ]
    if not apply_repair:
        start = args.index("--out-bvec")
        del args[start : start + 4]
    if apply_repair:
        args.append("--apply-repair")
    if force_repair:
        args.append("--force-repair")
    if not apply_repair and not force_repair:
        args.extend(["--figures", str(tmp_path / "figures")])
    assert main(args) == (0 if apply_repair else 3)
    assert output.exists() == apply_repair
    report = gg.load_report(report_path)
    presentation = correction_presentation(report)
    assert presentation is not None
    assert presentation.kind == ("applied" if apply_repair else "withheld")
    if not apply_repair:
        assert "--apply-repair" in presentation.summary
        assert "--apply-repair" in gg.render_html(report, with_figures=False)


@pytest.mark.parametrize("apply_repair", [False, True])
def test_audit_repair_count_error_cannot_be_overridden(
    dataset: dict[str, str], tmp_path: Path, apply_repair: bool
) -> None:
    bvec = tmp_path / "short.bvec"
    bval = tmp_path / "short.bval"
    write_bvec(str(bvec), DIRECTIONS[:-1])
    bval.write_text(" ".join(str(v) for v in BVALS[:-1]))
    with pytest.raises(ValueError, match="volume mismatch"):
        gg.audit(
            dwi=dataset["dwi"],
            out_bvec=str(tmp_path / "out.bvec") if apply_repair else None,
            out_bval=str(tmp_path / "out.bval") if apply_repair else None,
            bvec=str(bvec),
            bval=str(bval),
            apply_repair=apply_repair,
            force_repair=True,
            in_place=True,
        )
    assert not (tmp_path / "out.bvec").exists()


@pytest.mark.parametrize("apply_repair", [False, True])
@pytest.mark.parametrize("margin_threshold", [0.000001, 1.0])
def test_native_glyph_repair_respects_write_consent(
    dataset: dict[str, str],
    tmp_path: Path,
    apply_repair: bool,
    margin_threshold: float,
) -> None:
    from gradlint import _gradlint
    from gradlint.cli import _report_exit_code
    from gradlint.report.model import Report, correction_presentation

    output = tmp_path / "out.bvec"
    outputs = (
        dict(out_bvec=str(output), out_bval=str(tmp_path / "out.bval"))
        if apply_repair
        else {}
    )
    text, glyphs = _gradlint.audit_with_glyphs(
        dataset["dwi"],
        **outputs,
        bvec=dataset["bvec_flipped"],
        bval=dataset["bval"],
        apply_repair=apply_repair,
        force_repair=True,
        margin_threshold=margin_threshold,
        threads=2,
    )
    report = Report.from_json(text)
    assert glyphs
    assert output.exists() == apply_repair
    assert _report_exit_code(report) == (0 if apply_repair else 3)
    presentation = correction_presentation(report)
    assert presentation is not None
    assert presentation.kind == (
        ("applied" if margin_threshold < 1.0 else "force_applied")
        if apply_repair
        else "withheld"
    )


@pytest.mark.parametrize("extra", [[], ["--profile"], ["--profile", "--figures"]])
def test_audit_blocks_flag_without_changing_detection(
    dataset: dict[str, str], tmp_path: Path, extra: list[str]
) -> None:
    from gradlint.cli import main

    expected = gg.detect_flip(
        dataset["dwi"],
        dataset["bvec_flipped"],
        dataset["bval"],
        margin_threshold=0.000001,
        threads=2,
    )
    if "--figures" in extra:
        extra = [*extra, str(tmp_path / "figures")]
    report_path = tmp_path / "audit.json"
    assert (
        main(
            [
                "audit",
                "--dwi",
                dataset["dwi"],
                "--bvec",
                dataset["bvec_flipped"],
                "--bval",
                dataset["bval"],
                "--margin-threshold",
                "0.000001",
                "--nthreads",
                "2",
                "--report",
                str(report_path),
                *extra,
            ]
        )
        == 3
    )
    actual = gg.load_report(report_path)
    assert actual.status == "WARN"
    assert actual.flip is not None and expected.flip is not None
    assert actual.flip.decision == expected.flip.decision == "FLAG"
    assert actual.flip.best.label == expected.flip.best.label
    assert actual.flip.relative_margin == pytest.approx(expected.flip.relative_margin)
    assert {r.label: r.coherence for r in actual.flip.ranking} == pytest.approx(
        {r.label: r.coherence for r in expected.flip.ranking}, abs=1e-12
    )
    assert actual.repair is None


@pytest.mark.parametrize(
    "options, message",
    [
        ({"apply_repair": True}, "require --dwi"),
        ({"dwi": "missing.nii", "apply_repair": True}, "require --out-bvec"),
        ({"out_bvec": "unused.bvec"}, "output paths require"),
    ],
)
def test_audit_rejects_invalid_requests_before_io(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gg.audit(bvec="missing.bvec", bval="missing.bval", **options)


@pytest.mark.parametrize("mode", ["--bids", "--profile"])
@pytest.mark.parametrize(
    "option", ["--apply-repair", "--dry-run", "--force", "--force-repair"]
)
def test_audit_rejects_batch_or_profile_repair(mode: str, option: str) -> None:
    from gradlint.cli import main

    args = ["audit", mode]
    if mode == "--bids":
        args.append("missing")
    assert main([*args, option]) == 1


@pytest.mark.parametrize(
    "case", ["empty", "background", "sparse", "step", "zero", "b0"]
)
def test_no_evidence_blocks_forced_repair(
    dataset: dict[str, str], tmp_path: Path, case: str
) -> None:
    data = crossing_phantom(11)
    mask = np.ones(data.shape[:3])
    if case == "empty":
        data.fill(0)
    elif case == "background":
        mask = data[..., 0] == 0
    elif case == "sparse":
        mask.fill(0)
        mask[5, 5, 5] = 1
    elif case == "b0":
        data[..., 0] = np.nan
    write_nifti(str(tmp_path / "mask.nii"), mask)
    write_nifti(str(tmp_path / "data.nii"), data)
    reason = "usable tensor|valid coherence|step|finite b0"
    with pytest.raises(ValueError, match=reason):
        gg.audit(
            dataset["bvec_flipped"],
            dataset["bval"],
            dwi=str(tmp_path / "data.nii"),
            mask=str(tmp_path / "mask.nii"),
            step={"step": 500.0, "zero": 0.0}.get(case, 2.0),
            apply_repair=True,
            force_repair=True,
            out_bvec=str(tmp_path / "out.bvec"),
            out_bval=str(tmp_path / "out.bval"),
        )
    assert not list(tmp_path.glob("out.*"))


def test_uniform_field_with_nonfinite_voxels_abstains(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    data = crossing_phantom(9)
    data[:] = data[4, 4, 4].copy()
    data[0, 0, 0, 0] = np.nan
    data[-1, -1, -1, 1] = np.inf
    write_nifti(str(tmp_path / "data.nii"), data)
    write_nifti(str(tmp_path / "mask.nii"), np.ones(data.shape[:3]))
    report = gg.audit(
        dataset["bvec_flipped"],
        dataset["bval"],
        dwi=str(tmp_path / "data.nii"),
        mask=str(tmp_path / "mask.nii"),
        apply_repair=True,
        force_repair=True,
        out_bvec=str(tmp_path / "out.bvec"),
        out_bval=str(tmp_path / "out.bval"),
    )
    flip = report.flip
    assert flip and flip.n_nonfinite == 2
    assert flip.n_usable == flip.n_wm_voxels - 2
    assert len(flip.ranking) == 48 and flip.best.n_samples > 0
    assert report.status == "WARN" and flip.inconclusive
    assert report.checks["discrete_48"].state == "inconclusive"
    assert report.checks["repair_write"].outcome == "insufficient_evidence"
    assert report.repair is None and not list(tmp_path.glob("out.*"))
    html = gg.render_html(report, with_figures=False)
    for rendered in (gg.render_markdown(report), html):
        assert "Repair disabled" in rendered
        assert "--apply-repair" not in rendered


def test_bids_coverage_and_rerun(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint.cli import main

    def add_run(directory: Path, plural: str = "") -> Path:
        directory.mkdir(parents=True)
        base = directory / "sub-test_dwi"
        for key in ["bvec", "bval"]:
            shutil.copyfile(dataset[key], base.with_suffix(f".{key}{plural}"))
        shutil.copyfile(dataset["dwi"], base.with_suffix(".nii"))
        return base

    subject = tmp_path / "sub-test"
    first = add_run(subject / "ses-01" / "dwi")
    first.with_suffix(".json").write_text("{")
    second = add_run(subject / "ses-02" / "dwi", "s")
    second.with_suffix(".bvals").rename(subject / "sub-other_dwi.bval")
    add_run(tmp_path / "sourcedata" / "sub-test" / "dwi")
    first.with_name("._sub-test_dwi.nii").touch()
    args = ["audit", "--bids", str(tmp_path), "--nthreads", "2"]
    dest = tmp_path / "derivatives" / "gradlint"
    path = dest / "dataset_summary.json"
    assert main(args) == 3
    partial = json.loads(path.read_text())
    assert partial["status"] == "PASS" and not partial["complete"]
    assert partial["n_detected"] == 2 and partial["n_evaluated"] == 1
    assert partial["n_skipped"] == 1 and partial["n_failed"] == 0
    assert partial["skipped"][0]["path"] == "sub-test/ses-02/dwi/sub-test_dwi.nii"
    assert "inheritance" in partial["skipped"][0]["reason"]
    report = json.loads((dest / "sub-test_dwi_report.json").read_text())
    assert report["image"]["dwi"]["identifier"] == "sub-test_dwi.nii"
    assert report["image"]["mask_source"] == "fa_proxy"
    assert any("Ignored optional" in n for n in report["notes"])

    second.with_suffix(".bvals").write_text("bad")
    assert main(args) == 3
    assert json.loads(path.read_text())["n_failed"] == 1
    shutil.copyfile(dataset["bval"], second.with_suffix(".bvals"))
    assert main(args) == 0
    complete = json.loads(path.read_text())
    assert complete["complete"] and complete["run_id"] != partial["run_id"]
    assert len({r["report"] for r in complete["results"]}) == 2
    for result in complete["results"]:
        report = json.loads((dest / result["report"]).read_text())
        assert result["timestamp"] == report["timestamp"]

    assert main(args + ["--step", "500"]) == 1
    failed = json.loads(path.read_text())
    assert failed["status"] is None and failed["n_failed"] == 2
    assert not failed["results"]


def test_bids_blocks_unapplied_flag(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint.cli import main

    directory = tmp_path / "sub-test" / "dwi"
    directory.mkdir(parents=True)
    for key, suffix in [("dwi", "nii"), ("bvec_flipped", "bvec"), ("bval", "bval")]:
        shutil.copyfile(dataset[key], directory / f"sub-test_dwi.{suffix}")
    assert (
        main(
            [
                "audit",
                "--bids",
                str(tmp_path),
                "--margin-threshold",
                "0.000001",
                "--nthreads",
                "2",
            ]
        )
        == 3
    )
    output = tmp_path / "derivatives" / "gradlint"
    summary = json.loads((output / "dataset_summary.json").read_text())
    assert summary["status"] == "WARN"
    report = json.loads(next(output.glob("*_report.json")).read_text())
    assert report["status"] == "WARN"
    assert report["flip"]["decision"] == "FLAG"
    assert report["checks"]["repair_write"]["outcome"] == "consent_required"
    assert report["checks"]["discrete_48"]["outcome"] == "FLAG"
    assert not report.get("repair")


def test_audit_cli_writes_only_with_consent_and_force_controls_backups(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    from gradlint.cli import main

    bvec, bval = tmp_path / "out.bvec", tmp_path / "out.bval"
    bvec.write_text("existing output")
    before = Path(dataset["bvec_flipped"]).read_bytes()
    args = [
        "audit",
        "--dwi",
        dataset["dwi"],
        "--bvec",
        dataset["bvec_flipped"],
        "--bval",
        dataset["bval"],
        "--margin-threshold",
        "0.000001",
        "--out-bvec",
        str(bvec),
        "--out-bval",
        str(bval),
        "--nthreads",
        "2",
    ]
    assert main(args + ["--force"]) == 1
    assert bvec.read_text() == "existing output"
    assert not Path(f"{bvec}.bak").exists()
    assert main(args + ["--apply-repair"]) == 1
    assert main(args + ["--apply-repair", "--force"]) == 0
    assert Path(f"{bvec}.bak").read_text() == "existing output"
    assert Path(dataset["bvec_flipped"]).read_bytes() == before
    assert bval.exists()


@pytest.mark.parametrize("world_input", [False, True])
def test_unified_audit_cross_format(
    dataset: dict[str, str], tmp_path: Path, world_input: bool
) -> None:
    outputs = dict(
        out_bvec=str(tmp_path / "fixed.bvec"),
        out_bval=str(tmp_path / "fixed.bval"),
        out_grad=str(tmp_path / "fixed.b"),
    )
    if world_input:
        source = tmp_path / "input.b"
        directions = np.loadtxt(dataset["bvec_flipped"]).T * [-1, 1, 1]
        np.savetxt(source, np.column_stack((directions, BVALS)))
        inputs = dict(grad=str(source))
    else:
        inputs = dict(bvec=dataset["bvec_flipped"], bval=dataset["bval"])
    report = gg.audit(
        dwi=dataset["dwi"],
        **inputs,
        **outputs,
        apply_repair=True,
        margin_threshold=0.000001,
        threads=2,
    )
    assert report.status == "FLAG"
    corrected = np.loadtxt(outputs["out_bvec"]).T
    truth = np.array(DIRECTIONS)[1:]
    cosine = np.sum(corrected[1:] * truth, axis=1) / (
        np.linalg.norm(corrected[1:], axis=1) * np.linalg.norm(truth, axis=1)
    )
    np.testing.assert_allclose(np.abs(cosine), 1.0, atol=1e-6)
    world = np.loadtxt(outputs["out_grad"])
    np.testing.assert_allclose(world[:, :3], corrected * [-1, 1, 1], atol=1e-6)
    np.testing.assert_array_equal(world[:, 3], BVALS)


def test_qform_fallback_and_sform_precedence(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    raw = bytearray(Path(dataset["dwi"]).read_bytes())
    # qfac=-1 with quaternion (0, 1/sqrt(2), -1/sqrt(2), 0) gives
    # [[0, -2, 0], [-2, 0, 0], [0, 0, 2]] (det < 0).
    inv_sqrt2 = 0.5**0.5
    qform_world = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    world_grad = tmp_path / "qform.b"
    np.savetxt(
        world_grad,
        np.column_stack((np.array(DIRECTIONS) @ qform_world.T, BVALS)),
    )

    qform_only = bytearray(raw)
    struct.pack_into("<f", qform_only, 76, -1.0)
    struct.pack_into("<2h", qform_only, 252, 1, 0)
    struct.pack_into("<3f", qform_only, 256, inv_sqrt2, -inv_sqrt2, 0.0)
    struct.pack_into("<4f", qform_only, 280, 2.0, 0.0, 0.0, 0.0)
    qform_path = tmp_path / "qform_only.nii"
    qform_path.write_bytes(qform_only)
    for kwargs in (
        dict(bvec=dataset["bvec"], bval=dataset["bval"]),
        dict(grad=str(world_grad)),
    ):
        report = gg.detect_flip(str(qform_path), **kwargs)
        assert report.status == "PASS"

    sform_pref = bytearray(raw)
    struct.pack_into("<f", sform_pref, 76, 1.0)
    struct.pack_into("<2h", sform_pref, 252, 1, 1)
    struct.pack_into("<3f", sform_pref, 256, 0.0, 0.0, 0.0)
    sform_path = tmp_path / "sform_pref.nii"
    sform_path.write_bytes(sform_pref)
    report = gg.detect_flip(str(sform_path), bvec=dataset["bvec"], bval=dataset["bval"])
    assert report.status == "PASS"
    assert report.checks["nifti_geometry"].state == "inconclusive"
    assert any("handedness" in note for note in report.notes)
    blocked = gg.audit(
        dataset["bvec_flipped"],
        dataset["bval"],
        dwi=str(sform_path),
        margin_threshold=1e-6,
    )
    assert blocked.status == "WARN" and blocked.flip.decision == "FLAG"
    html = gg.render_html(blocked, with_figures=False)
    for text in (gg.render_markdown(blocked), html):
        assert "Repair disabled" in text
        assert "--apply-repair" not in text
    dry = gg.audit(
        dataset["bvec_flipped"],
        dataset["bval"],
        dwi=str(sform_path),
        margin_threshold=1e-6,
        dry_run=True,
        out_bvec=str(tmp_path / "dry.bvec"),
        out_bval=str(tmp_path / "dry.bval"),
    )
    assert dry.status == "WARN" and dry.repair is None
    assert not (tmp_path / "dry.bvec").exists()
    for text in (gg.render_markdown(dry), gg.render_html(dry, with_figures=False)):
        assert "Repair disabled" in text
        assert "dry-run" not in text


@pytest.mark.parametrize(
    "target", ["dwi.nii", "bval", "out.bvec", "missing/report.json"]
)
def test_audit_report_failure_preserves_set(
    dataset: dict[str, str], tmp_path: Path, target: str
) -> None:
    from gradlint.cli import main

    for key in ("dwi", "bval", "bvec_flipped"):
        name = "dwi.nii" if key == "dwi" else key
        (tmp_path / name).write_bytes(Path(dataset[key]).read_bytes())
    (tmp_path / "out.bvec").write_bytes(b"old")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    args = [
        "audit",
        "--dwi",
        str(tmp_path / "dwi.nii"),
        "--bvec",
        str(tmp_path / "bvec_flipped"),
        "--bval",
        str(tmp_path / "bval"),
        "--apply-repair",
        "--force",
        "--out-bvec",
        str(tmp_path / "out.bvec"),
        "--out-bval",
        str(tmp_path / "out.bval"),
        "--report",
        str(tmp_path / target),
    ]
    assert main(args) == 1
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_pass_ignores_unused_repair_paths(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    existing = tmp_path / "existing"
    existing.write_bytes(b"old")
    report = gg.audit(
        dwi=dataset["dwi"],
        bvec=dataset["bvec"],
        bval=dataset["bval"],
        apply_repair=True,
        out_bvec=str(existing),
        out_bval=str(tmp_path / "unused"),
    )
    assert report.status == "PASS"
    assert existing.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [existing]


@pytest.mark.parametrize("shape", [(3, 3, 3), (3, 3, 3, 8, 1)])
def test_dwi_rank_before_drift(tmp_path: Path, shape: tuple[int, ...]) -> None:
    from gradlint import _gradlint

    vec, val = write_scheme(
        str(tmp_path), DIRECTIONS[1:2] + DIRECTIONS[:1] + DIRECTIONS[2:]
    )
    Path(val).write_text("1000 0 1000 1000 1000 1000 1000 1000")
    image = tmp_path / "image.nii"
    write_nifti(str(image), np.ones(shape))
    for run in (
        _gradlint.audit,
        _gradlint.audit_profiled,
        _gradlint.audit_with_glyphs,
        _gradlint.audit_profiled_with_glyphs,
        _gradlint.detect_flip,
        _gradlint.detect_flip_with_glyphs,
    ):
        with pytest.raises(ValueError, match="expected 4-D DWI"):
            run(dwi=str(image), bvec=vec, bval=val)


def test_mask_grid_and_first_volume(dataset: dict[str, str], tmp_path: Path) -> None:
    mask = tmp_path / "mask.nii"
    args = dict(
        dwi=dataset["dwi"],
        bvec=dataset["bvec"],
        bval=dataset["bval"],
        mask=str(mask),
        threads=1,
    )
    write_nifti(str(mask), np.ones((23, 23)))
    with pytest.raises(ValueError, match="3-D or 4-D mask"):
        gg.audit(**args)
    write_nifti(str(mask), np.ones((23, 529, 1)))
    with pytest.raises(ValueError, match="mask grid mismatch"):
        gg.audit(**args)
    full = np.ones((23, 23, 23))
    write_nifti(str(mask), full)
    reference = gg.audit(**args)
    assert reference.image and reference.image.mask_source == "supplied"
    assert reference.image.mask and reference.image.mask.identifier == "mask.nii"
    assert reference.image.mask.sha256 is None and reference.image.fa_threshold is None
    write_nifti(str(mask), np.stack((full, full * 0), axis=-1))
    raw = bytearray(mask.read_bytes())
    for offset, value in [(292, 1.0), (280, 2.0), (300, 5.0)]:
        invalid = raw.copy()
        struct.pack_into("<f", invalid, offset, value)
        mask.write_bytes(invalid)
        with pytest.raises(ValueError, match="mask grid mismatch"):
            gg.audit(**args)
    struct.pack_into("<f", raw, 292, 0.0001)
    mask.write_bytes(raw)
    result = gg.audit(**args)
    assert any("volume 0" in note for note in result.notes)
    assert result.b0_drift == reference.b0_drift
    assert result.flip == reference.flip
    slab = tmp_path / "slab.nii"
    slab_mask = tmp_path / "slab_mask.nii"
    write_nifti(str(slab), crossing_phantom(5)[..., :1, :])
    write_nifti(str(slab_mask), np.ones((5, 5, 1)))
    flipped_slab = bytearray(slab_mask.read_bytes())
    struct.pack_into("<f", flipped_slab, 320, -2.0)
    slab_mask.write_bytes(flipped_slab)
    with pytest.raises(ValueError, match="mask grid mismatch"):
        gg.audit(
            dataset["bvec"],
            dataset["bval"],
            dwi=str(slab),
            mask=str(slab_mask),
            threads=1,
        )


def test_bids_mask_run_and_ambiguity(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint.cli import main

    root = tmp_path / "sub-a" / "dwi"
    root.mkdir(parents=True)
    for run in (1, 2):
        prefix = f"sub-a_run-{run}"
        for key, ext in (("dwi", "nii"), ("bvec", "bvec"), ("bval", "bval")):
            (root / f"{prefix}_dwi.{ext}").write_bytes(Path(dataset[key]).read_bytes())
        write_nifti(str(root / f"{prefix}_mask.nii"), np.ones((23, 23, 23)))
    write_nifti(str(root / "sub-a_run-1_aaa_mask.nii"), np.ones((23, 529, 1)))
    write_nifti(str(root / "sub-a_run-2_other_mask.nii"), np.ones((23, 23, 23)))
    assert main(["audit", "--bids", str(tmp_path), "--nthreads", "1"]) in (0, 3)
    output = tmp_path / "derivatives" / "gradlint"
    first, second = [
        json.loads(p.read_text()) for p in sorted(output.glob("*_report.json"))
    ]
    assert Path(first["inputs"][-1]["path"]).name == "sub-a_run-1_mask.nii"
    assert first["image"]["mask_source"] == "bids"
    assert first["image"]["mask"]["sha256"] == first["inputs"][-1]["sha256"]
    assert second["image"]["mask"] is None
    assert not any("mask" in Path(i["path"]).name for i in second["inputs"])
    assert any("Ambiguous" in note for note in second["notes"])


@pytest.mark.parametrize(
    ("offset", "fmt", "value", "message"),
    [
        (254, "h", 0, "missing sform"),
        (280, "f", 0.0, "column"),
        (284, "f", 0.4, "shear"),
        (292, "f", np.nan, "non-finite"),
        (252, "h", 1, "handedness"),
        (123, "B", 7, "units"),
    ],
)
def test_invalid_frame_blocks_writes(
    dataset: dict[str, str],
    tmp_path: Path,
    offset: int,
    fmt: str,
    value: float,
    message: str,
) -> None:
    raw = bytearray(Path(dataset["dwi"]).read_bytes())
    struct.pack_into("<" + fmt, raw, offset, value)
    image = tmp_path / "image.nii.gz"
    image.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match=message):
        gg.audit(
            dataset["bvec_flipped"],
            dataset["bval"],
            dwi=str(image),
            apply_repair=True,
            force_repair=True,
            out_bvec=str(tmp_path / "x.bvec"),
            out_bval=str(tmp_path / "x.bval"),
            out_grad=str(tmp_path / "x.b"),
            provenance=str(tmp_path / "x.json"),
            threads=1,
        )
    assert list(tmp_path.iterdir()) == [image]


@pytest.mark.parametrize(
    "indices",
    [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 4, 1, 2, 4],
        [0, 1, 2, 3, 4, 5, 1],
        [1, 2, 3, 4, 5, 6, 7],
    ],
)
def test_unidentifiable_design(tmp_path: Path, indices: list[int]) -> None:
    dirs = np.array(DIRECTIONS)[indices] * [-1, 1, 1]
    dirs[-1] *= -1
    vec, val = write_scheme(str(tmp_path), dirs.tolist())
    np.savetxt(val, np.array(BVALS)[indices])
    image = tmp_path / "image.nii"
    write_nifti(str(image), crossing_phantom(9)[..., indices])
    assert gg.inspect(vec, val).flip is None
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    for strict in (False, True):
        with pytest.raises(ValueError, match="design rank"):
            gg.audit(
                vec,
                val,
                dwi=str(image),
                strict=strict,
                apply_repair=True,
                force_repair=True,
                out_bvec=str(tmp_path / "x.bvec"),
                out_bval=str(tmp_path / "x.bval"),
                provenance=str(tmp_path / "log"),
            )
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_rank_only_on_selected_shell(tmp_path: Path) -> None:
    indices = [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6]
    vec, val = write_scheme(str(tmp_path), [DIRECTIONS[i] for i in indices])
    np.savetxt(val, [0] + [1000] * 5 + [1500] * 6)
    image = tmp_path / "image.nii"
    write_nifti(str(image), crossing_phantom(13)[..., indices])
    with pytest.raises(ValueError, match="design rank.*--shell 1500"):
        gg.audit(vec, val, dwi=str(image))
    result = gg.audit(vec, val, dwi=str(image), shell=1500, threads=1)
    assert result.flip is not None and result.flip.working_b == 1500
    assert len(result.flip.ranking) == 48


@pytest.mark.parametrize("qfac", [-1, 1])
@pytest.mark.parametrize("sform", [False, True])
def test_oblique_frame_map(
    dataset: dict[str, str], tmp_path: Path, qfac: int, sform: bool
) -> None:
    from gradlint import _gradlint

    angle = np.deg2rad(23.0)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, qfac]])
    raw = bytearray(Path(dataset["dwi"]).read_bytes())
    struct.pack_into("<2h", raw, 252, 1, int(sform))
    struct.pack_into("<4f", raw, 76, qfac, 0.002, 0.002, 0.002)
    raw[123] = 1
    if sform:
        for i, row in enumerate(rotation):
            struct.pack_into("<4f", raw, 280 + 16 * i, *(0.002 * row), 0.0)
    else:
        struct.pack_into("<f", raw, 264, np.sin(angle / 2))
    image = tmp_path / "oblique.nii.gz"
    image.write_bytes(gzip.compress(raw))
    source = tmp_path / "world.b"
    np.savetxt(source, np.column_stack((DIRECTIONS @ rotation.T, BVALS)))
    text, glyphs = _gradlint.detect_flip_with_glyphs(
        str(image), grad=str(source), threads=1
    )
    assert json.loads(text)["status"] == "PASS"
    np.testing.assert_allclose(glyphs["voxel_sizes"], [2, 2, 2], atol=1e-6)
    np.testing.assert_allclose(glyphs["frame_map"], rotation.T, atol=1e-6)
    np.testing.assert_allclose(
        np.array(glyphs["affine"])[:3, :3], 2 * rotation, atol=1e-6
    )

    corrupt = (DIRECTIONS @ rotation.T) * [-1, 1, 1]
    np.savetxt(source, np.column_stack((corrupt, BVALS)))
    output = tmp_path / "corrected.b"
    report = gg.audit(
        dwi=str(image),
        grad=str(source),
        apply_repair=True,
        margin_threshold=1e-6,
        out_grad=str(output),
        out_bvec=str(tmp_path / "corrected.bvec"),
        out_bval=str(tmp_path / "corrected.bval"),
        threads=1,
    )
    assert report.status == "FLAG" and report.flip is not None
    expected = corrupt @ np.array(report.flip.best.matrix).T
    np.testing.assert_allclose(np.loadtxt(output)[:, :3], expected, atol=5e-7, rtol=0)
    assert "-0.000000" not in output.read_text()


def test_amplitude_gate_withholds_orientation_repair_above_half(
    dataset: dict[str, str], tmp_path: Path
) -> None:
    from gradlint import _gradlint
    from gradlint.cli import main

    # 8 non-b0 directions so exact 50% (4/8) vs just above 50% (5/8) is exact.
    dirs = DIRECTIONS + [DIRECTIONS[1]]
    bvals = BVALS + [1000.0]
    data = crossing_phantom(13)
    dwi_path = tmp_path / "dwi.nii"
    write_nifti(str(dwi_path), np.concatenate([data, data[..., 1:2]], axis=-1))
    bval_path = tmp_path / "dwi.bval"
    bval_path.write_text(" ".join(str(int(b)) for b in bvals) + "\n")

    def write_scaled(name: str, n_scaled: int, flip: bool) -> str:
        vecs = np.array(dirs, dtype=float)
        if flip:
            vecs *= [-1.0, 1.0, 1.0]
        vecs[1 : 1 + n_scaled] *= 0.5
        path = str(tmp_path / name)
        write_bvec(path, vecs.tolist())
        return path

    exact_half = write_scaled("half.bvec", 4, flip=True)
    above_half = write_scaled("above.bvec", 5, flip=True)
    above_clean = write_scaled("above_clean.bvec", 5, flip=False)

    # Exact 50% is not flagged as amplitude-encoded; repair proceeds normally.
    half_bvec = tmp_path / "half_out.bvec"
    half_bval = tmp_path / "half_out.bval"
    half_rep = gg.audit(
        exact_half,
        str(bval_path),
        dwi=str(dwi_path),
        apply_repair=True,
        margin_threshold=1e-6,
        out_bvec=str(half_bvec),
        out_bval=str(half_bval),
        threads=1,
    )
    assert half_rep.status == "FLAG" and half_rep.flip is not None
    assert not half_rep.flip.amplitude_blocked and half_rep.repair is not None
    assert half_bvec.exists() and half_bval.exists()

    # > 50% with flip=PASS: status WARN, exit 3, amplitude_blocked=True, no repair.
    clean_rep = gg.audit(above_clean, str(bval_path), dwi=str(dwi_path), threads=1)
    assert clean_rep.status == "WARN" and clean_rep.flip is not None
    assert clean_rep.flip.decision == "PASS" and clean_rep.flip.amplitude_blocked
    assert clean_rep.repair is None and clean_rep.scheme.bvals == bvals

    # > 50% with flip=FLAG/WARN + apply/force/dry-run: withheld, exit 3, no files.
    out_bvec = tmp_path / "blocked.bvec"
    out_bval = tmp_path / "blocked.bval"
    for extra in (
        ["--apply-repair", "--margin-threshold", "1e-6"],
        ["--apply-repair", "--force-repair", "--margin-threshold", "1"],
        ["--dry-run", "--margin-threshold", "1e-6"],
    ):
        rep_json = tmp_path / "report.json"
        rc = main(
            [
                "audit",
                "--dwi",
                str(dwi_path),
                "--bvec",
                above_half,
                "--bval",
                str(bval_path),
                "--out-bvec",
                str(out_bvec),
                "--out-bval",
                str(out_bval),
                "--report",
                str(rep_json),
                "--nthreads",
                "1",
                *extra,
            ]
        )
        assert rc == 3
        assert not out_bvec.exists() and not out_bval.exists()
        loaded = gg.load_report(rep_json)
        assert loaded.status == "WARN" and loaded.repair is None
        assert loaded.flip is not None and loaded.flip.amplitude_blocked
        assert loaded.checks["scheme"].outcome == "WARN"
        assert loaded.checks["repair_write"].outcome == "amplitude_blocked"
        assert loaded.scheme.bvals == bvals
        assert len(loaded.flip.ranking) == 48

    # Glyph path enforces the same block.
    text, glyphs = _gradlint.audit_with_glyphs(
        str(dwi_path),
        bvec=above_half,
        bval=str(bval_path),
        apply_repair=True,
        force_repair=True,
        margin_threshold=1e-6,
        out_bvec=str(out_bvec),
        out_bval=str(out_bval),
        threads=1,
    )
    assert glyphs and not out_bvec.exists()
    glyph_rep = gg.Report.from_json(text)
    assert glyph_rep.status == "WARN" and glyph_rep.repair is None
    assert glyph_rep.flip is not None and glyph_rep.flip.amplitude_blocked
    assert glyph_rep.flip.decision == "FLAG"

    # --strict stays exit 1 and writes nothing.
    strict_rep = tmp_path / "strict.json"
    assert (
        main(
            [
                "audit",
                "--dwi",
                str(dwi_path),
                "--bvec",
                above_half,
                "--bval",
                str(bval_path),
                "--strict",
                "--apply-repair",
                "--out-bvec",
                str(out_bvec),
                "--out-bval",
                str(out_bval),
                "--report",
                str(strict_rep),
            ]
        )
        == 1
    )
    assert not out_bvec.exists() and not strict_rep.exists()

    # detect-flip stays diagnostic.
    diag = gg.detect_flip(
        str(dwi_path), above_half, str(bval_path), margin_threshold=1e-6, threads=1
    )
    assert diag.status == "FLAG" and diag.flip is not None
    assert diag.flip.decision == "FLAG" and not diag.flip.amplitude_blocked


@pytest.mark.parametrize(
    "flag", ["mask", "bvec", "bval", "grad", "dwi", "report", "figures"]
)
def test_batch_conflicts_before_io(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from gradlint.cli import main

    assert main(["audit", "--bids", "missing", f"--{flag}", "path"]) == 1
    assert f"--{flag} conflicts with --bids" in capsys.readouterr().err
    if flag == "mask":
        assert main(["audit", "--mask", "missing"]) == 1
        assert "--mask requires --dwi" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["audit", "profile", "repair"])
def test_output_failures(
    dataset: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    from gradlint.cli import main
    from gradlint.report import figures

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("renderer failed")

    monkeypatch.setattr(figures, "build_figures", fail)
    fixed = tmp_path / "fixed.bvec"
    args = [
        "audit",
        "--dwi",
        dataset["dwi"],
        "--bvec",
        dataset["bvec_flipped"],
        "--bval",
        dataset["bval"],
        "--figures",
        str(tmp_path / "plots"),
        "--margin-threshold",
        "0.000001",
        "--nthreads",
        "2",
    ]
    if mode == "profile":
        args.append("--profile")
    elif mode == "repair":
        args.extend(
            [
                "--apply-repair",
                "--out-bvec",
                str(fixed),
                "--out-bval",
                str(tmp_path / "fixed.bval"),
            ]
        )
    assert main([*args, "--report", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert str(tmp_path) in error and "no outputs published" in error
    assert "Traceback" not in error and not list(tmp_path.iterdir())
    report = tmp_path / "report.json"
    assert main([*args, "--report", str(report)]) == (0 if mode == "repair" else 3)
    output = capsys.readouterr()
    assert "renderer failed" in output.err and "Traceback" not in output.err
    assert "report.html" in output.err and "glyphs.png" in output.err
    assert report.exists() and fixed.exists() == (mode == "repair")
    assert not (tmp_path / "plots").exists()
    assert "generated this run: none" in output.out


def test_image_context(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint import _gradlint

    args = dict(bvec=dataset["bvec_flipped"], bval=dataset["bval"], threads=2)
    dwi = dataset["dwi"]
    image = gg.Report.from_json(_gradlint.audit(dwi=dwi, **args)).image
    assert image and image.input_format == "fsl" and image.affine_source == "sform"
    assert image.dwi.identifier == "dwi.nii" and image.dwi.sha256 is None
    assert image.dwi.bytes == Path(dwi).stat().st_size
    assert image.step_voxels == 2 and image.mask_source == "fa_proxy"
    assert image.affine_determinant_sign == -1 and image.spatial_unit == "mm"
    assert gg.Report.from_json(_gradlint.detect_flip(dwi, **args)).image == image
    for run in (
        _gradlint.audit_profiled,
        _gradlint.audit_with_glyphs,
        _gradlint.audit_profiled_with_glyphs,
        _gradlint.detect_flip_with_glyphs,
    ):
        assert gg.Report.from_json(run(dwi, **args)[0]).image == image

    other = tmp_path / "other.nii"
    write_nifti(str(other), crossing_phantom(), voxel=1.25)
    log = tmp_path / "provenance.json"
    result = json.loads(
        _gradlint.audit(
            dwi=str(other),
            **args,
            apply_repair=True,
            margin_threshold=1e-6,
            out_bvec=str(tmp_path / "out.bvec"),
            out_bval=str(tmp_path / "out.bval"),
            provenance=str(log),
        )
    )
    context = result.pop("image")
    assert context["step_voxels"] == 3.2 and context["affine"] != image.affine
    assert context["margin_threshold"] == 1e-6
    provenance = json.loads(log.read_text())
    assert context == provenance["image"]
    assert context["input_format"] == provenance["frame"]["input_format"]
    minimal_context = dict(context)
    minimal_context["dwi"] = {"identifier": "other.nii", "extra": 1}
    minimal_context.pop("fa_threshold")
    parsed_context = gg.Report.from_dict({**result, "image": minimal_context}).image
    assert parsed_context is not None
    assert parsed_context.dwi.bytes is None and parsed_context.dwi.sha256 is None
    assert parsed_context.fa_threshold is None
    assert gg.Report.from_dict(result).image is None


def test_divergence_is_advisory(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint.cli import main

    outcomes = []
    for sign in (1, -1):
        data = bytearray(Path(dataset["dwi"]).read_bytes())
        struct.pack_into("<f", data, 280, sign * 2.0)
        struct.pack_into("<f", data, 300, sign * 2.0)
        dwi = tmp_path / f"{sign}.nii"
        dwi.write_bytes(data)
        report = dwi.with_suffix(".json")
        code = main(
            [
                "audit",
                "--dwi",
                str(dwi),
                "--bvec",
                dataset["bvec"],
                "--bval",
                dataset["bval"],
                "--report",
                str(report),
                "--margin-threshold",
                "0.000001",
                "--apply-repair",
                "--out-bvec",
                str(dwi.with_suffix(".bvec")),
                "--out-bval",
                str(dwi.with_suffix(".bval")),
            ]
        )
        result = gg.load_report(report)
        assert any("diverge" in note for note in result.notes) == (sign < 0)
        outcomes.append((code, result.status, result.flip.decision))
    assert outcomes[0] == outcomes[1]


def test_physical_step(dataset: dict[str, str], tmp_path: Path) -> None:
    from gradlint import _gradlint
    from gradlint.cli import main

    args = dataset["dwi"], dataset["bvec"], dataset["bval"]
    default = gg.detect_flip(*args)
    physical = gg.detect_flip(*args, step_mm=4)
    assert physical.flip == default.flip == gg.detect_flip(*args, step=2).flip
    assert physical.image.step_mm == 4 and physical.image.step_voxels is None
    assert default.image.step_mm is None and default.image.step_voxels == 2
    assert any("Experimental physical stepping" in note for note in physical.notes)
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="step_mm"):
            gg.detect_flip(*args, step_mm=invalid)
    with pytest.raises(ValueError, match="mutually exclusive"):
        gg.detect_flip(*args, step=1, step_mm=4)
    report_path = tmp_path / "physical.json"
    assert (
        main(
            [
                "detect-flip",
                "--dwi",
                args[0],
                "--bvec",
                args[1],
                "--bval",
                args[2],
                "--step-mm",
                "4",
                "--report",
                str(report_path),
                "--nthreads",
                "1",
            ]
        )
        == 0
    )
    raw_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert raw_report["image"]["step_mm"] == 4.0
    assert "step_voxels" not in raw_report["image"]
    assert gg.load_report(report_path).image == physical.image
    with pytest.raises(SystemExit) as error:
        main(
            [
                "audit",
                "--dwi",
                args[0],
                "--bvec",
                args[1],
                "--bval",
                args[2],
                "--step-mm",
                "4",
            ]
        )
    assert error.value.code == 2
    data = bytearray(Path(args[0]).read_bytes())
    for offset in (88, 320):
        struct.pack_into("<f", data, offset, 5)
    dwi = tmp_path / "thick.nii"
    dwi.write_bytes(data)
    text, _ = _gradlint.detect_flip_with_glyphs(str(dwi), *args[1:], step_mm=4)
    thick = gg.detect_flip(str(dwi), *args[1:], step_mm=4)
    assert gg.Report.from_json(text).flip == thick.flip
    assert thick.flip != gg.detect_flip(str(dwi), *args[1:]).flip


def test_concurrent_outputs(dataset: dict[str, str], tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from gradlint import _gradlint

    args = dataset["dwi"], dataset["bvec_flipped"], dataset["bval"]
    barrier = Barrier(2)

    def run(threads: int) -> float:
        barrier.wait(timeout=10)
        _, profile = _gradlint.audit_profiled(
            *args, threads=threads, report_path=str(tmp_path / f"{threads}.json")
        )
        return profile["threads"]

    def publish(index: int) -> bool:
        barrier.wait(timeout=10)
        try:
            _gradlint.audit(
                bvec=args[1],
                bval=args[2],
                dwi=args[0],
                threads=1,
                apply_repair=True,
                out_bvec=str(tmp_path / "shared.bvec"),
                out_bval=str(tmp_path / f"{index}.bval"),
            )
        except ValueError as exc:
            assert "exist" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, (1, 2))) == [1, 2]
        for index in (1, 2):
            assert json.loads((tmp_path / f"{index}.json").read_text())["flip"]
        winners = list(pool.map(publish, (1, 2)))
    assert sum(winners) == 1
    assert (tmp_path / "shared.bvec").is_file()
    assert [(tmp_path / f"{i}.bval").exists() for i in (1, 2)] == winners


def test_cli_lazy_imports(dataset: dict[str, str]) -> None:
    import subprocess
    import sys

    code = """
import sys
from gradlint.cli import main
try:
    result = main(sys.argv[1:])
except SystemExit as exc:
    result = exc.code
assert result == 0
assert not {"jinja2", "matplotlib"}.intersection(sys.modules)
"""
    scheme = ["--bvec", dataset["bvec"], "--bval", dataset["bval"]]
    audit = ["audit", *scheme, "--dwi", dataset["dwi"]]
    for args in (["-v"], ["inspect", *scheme], audit):
        subprocess.run([sys.executable, "-c", code, *args], check=True)


def test_oblique_sampling_distance(tmp_path: Path) -> None:
    bvec, bval = write_scheme(str(tmp_path), DIRECTIONS)
    dwi = tmp_path / "oblique.nii"
    signal = np.zeros((11, 5, 5, len(BVALS)))
    direction = np.array([0.6, 0.0, 0.8])
    adc = 0.0003 + 0.0014 * (np.asarray(DIRECTIONS) @ direction) ** 2
    for i in (-1, 0, 1):
        signal[5 + 3 * i, 2, 2 + i] = 1000 * np.exp(-np.asarray(BVALS) * adc)
    write_nifti(str(dwi), signal, voxel=1)
    data = bytearray(dwi.read_bytes())
    for offset in (88, 320):
        struct.pack_into("<f", data, offset, 4)
    dwi.write_bytes(data)
    flip = gg.detect_flip(str(dwi), bvec, bval, step_mm=5).flip
    identity = next(c for c in flip.ranking if c.label == "+x+y+z")
    assert identity.n_samples == 4
    assert identity.coherence == pytest.approx(4 / 6)

    # Oblique anisotropic MRtrix world frame (det > 0): physical step matches Rᵀ·v.
    angle = np.deg2rad(25.0)
    cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
    rot = np.array([[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]])
    affine = rot @ np.diag([1.0, 1.0, 4.0])
    world_dir = rot @ direction
    world_signal = np.zeros((11, 5, 5, len(BVALS)))
    world_adc = 0.0003 + 0.0014 * (np.asarray(DIRECTIONS) @ world_dir) ** 2
    world_decay = 1000 * np.exp(-np.asarray(BVALS) * world_adc)
    for i in (-1, 0, 1):
        world_signal[5 + 3 * i, 2, 2 + i] = world_decay
    oblique = tmp_path / "oblique_world.nii"
    write_nifti(str(oblique), world_signal, voxel=1)
    raw = bytearray(oblique.read_bytes())
    struct.pack_into("<h", raw, 252, 0)
    struct.pack_into("<3f", raw, 80, 1.0, 1.0, 4.0)
    for row, offset in enumerate((280, 296, 312)):
        struct.pack_into("<4f", raw, offset, *affine[row], 0.0)
    oblique.write_bytes(raw)
    grad = tmp_path / "world.b"
    rows = [
        f"{g[0]} {g[1]} {g[2]} {b:g}" for g, b in zip(DIRECTIONS, BVALS, strict=True)
    ]
    grad.write_text("\n".join(rows) + "\n")
    world_flip = gg.detect_flip(str(oblique), grad=str(grad), step_mm=5).flip
    world_id = next(c for c in world_flip.ranking if c.label == "+x+y+z")
    assert world_id.n_samples == 4
    assert world_id.coherence == pytest.approx(4 / 6)


def _euler_rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = float(np.cos(rx)), float(np.sin(rx))
    cy, sy = float(np.cos(ry)), float(np.sin(ry))
    cz, sz = float(np.cos(rz)), float(np.sin(rz))
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def _rot_to_nifti_quatern(rot: np.ndarray) -> tuple[float, float, float]:
    # Convert a proper rotation matrix (det = +1) into NIfTI (b, c, d) with a >= 0.
    tr = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    a = float(np.sqrt(max(0.0, 1.0 + tr)) / 2.0)
    b = float((rot[2, 1] - rot[1, 2]) / (4.0 * a))
    c = float((rot[0, 2] - rot[2, 0]) / (4.0 * a))
    d = float((rot[1, 0] - rot[0, 1]) / (4.0 * a))
    return b, c, d


def _write_recompute_header(
    path: Path,
    n_vols: int,
    *,
    sform: np.ndarray | None = None,
    qform_rot: np.ndarray | None = None,
    qfac: float = 1.0,
    pixdim: tuple[float, float, float] = (2.0, 2.0, 2.0),
    xyzt_units: int = 2,
) -> Path:
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 4, 64, 64, 48, n_vols, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 16)
    struct.pack_into("<h", hdr, 72, 32)
    struct.pack_into("<8f", hdr, 76, qfac, *pixdim, 1.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<f", hdr, 112, 1.0)
    hdr[123] = xyzt_units
    if qform_rot is not None:
        qb, qc, qd = _rot_to_nifti_quatern(qform_rot)
        struct.pack_into("<h", hdr, 252, 1)
        struct.pack_into("<3f", hdr, 256, qb, qc, qd)
    if sform is not None:
        struct.pack_into("<h", hdr, 254, 1)
        for row, offset in enumerate((280, 296, 312)):
            struct.pack_into("<4f", hdr, offset, *sform[row], 0.0)
    hdr[344:348] = b"n+1\x00"
    path.write_bytes(hdr)
    return path


def test_recompute_bval_cross_format_analytical(tmp_path: Path) -> None:
    import re

    from gradlint.cli import main

    # Includes b0, recovered-to-zero (b=0), b=1 below b0, and mixed-sign oblique rows.
    raw_dirs = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.025, -0.025, 0.0],
            [-0.6, 0.3, -0.2],
            [0.2, -0.5, 0.4],
            [0.6, -0.5, 0.6244998],
        ],
        dtype=float,
    )
    raw_bvals = np.array([0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0], dtype=float)
    norms = np.linalg.norm(raw_dirs, axis=1)
    max_norm = float(norms[raw_bvals > 50.0].max())
    expected_bvals = np.array(
        [
            0.0 if b <= 50.0 else float(round(1000.0 * (n / max_norm) ** 2))
            for b, n in zip(raw_bvals, norms, strict=True)
        ]
    )
    expected_unit = np.zeros_like(raw_dirs)
    for idx, (vec, b_in, b_out, n) in enumerate(
        zip(raw_dirs, raw_bvals, expected_bvals, norms, strict=True)
    ):
        if b_in > 50.0 and b_out > 0.0:
            expected_unit[idx] = vec / n
    assert expected_bvals.tolist()[:3] == [0.0, 0.0, 1.0]

    oblique = _euler_rotation(11.0, -17.0, 23.0)
    qrot = _euler_rotation(8.0, 12.0, -19.0)
    cases = [
        ("rad_diag", np.diag([-2.0, 2.0, 2.0]), None, 1.0, (2.0, 2.0, 2.0), 2, False),
        ("neuro_diag", np.diag([2.0, 2.0, 2.0]), None, 1.0, (2.0, 2.0, 2.0), 2, False),
        ("divergent", np.diag([-2.0, -2.0, 2.0]), None, 1.0, (2.0, 2.0, 2.0), 2, True),
        (
            "oblique_neg",
            oblique @ np.diag([-1.5, 2.0, 3.0]),
            None,
            1.0,
            (1.5, 2.0, 3.0),
            2,
            False,
        ),
        (
            "oblique_pos",
            oblique @ np.diag([1.5, 2.0, 3.0]),
            None,
            1.0,
            (1.5, 2.0, 3.0),
            2,
            False,
        ),
        ("qform_pos", None, qrot, 1.0, (1.5, 2.0, 2.5), 2, False),
        ("qform_neg", None, qrot, -1.0, (1.5, 2.0, 2.5), 2, False),
        (
            "sform_precedence",
            oblique @ np.diag([2.0, 2.0, 2.0]),
            qrot,
            1.0,
            (2.0, 2.0, 2.0),
            2,
            False,
        ),
        (
            "units_meters",
            (oblique @ np.diag([-1.5, 2.0, 2.5])) * 1e-3,
            None,
            1.0,
            (1.5e-3, 2.0e-3, 2.5e-3),
            1,
            False,
        ),
        (
            "units_microns",
            (oblique @ np.diag([1.5, 2.0, 2.5])) * 1e3,
            None,
            1.0,
            (1.5e3, 2.0e3, 2.5e3),
            3,
            False,
        ),
    ]

    six_dec = re.compile(r"^-?\d+\.\d{6}$")
    for name, sform, qform_rot, qfac, pixdim, units, divergent in cases:
        case_dir = tmp_path / name
        case_dir.mkdir()
        dwi = _write_recompute_header(
            case_dir / "header.nii",
            len(raw_bvals),
            sform=sform,
            qform_rot=qform_rot,
            qfac=qfac,
            pixdim=pixdim,
            xyzt_units=units,
        )
        if sform is not None:
            aff = sform
        else:
            assert qform_rot is not None
            aff = qform_rot @ np.diag([pixdim[0], pixdim[1], pixdim[2] * qfac])
        rot = aff / np.linalg.norm(aff, axis=0)
        det_sign = 1.0 if np.linalg.det(aff) > 0 else -1.0
        a_f = np.diag([-1.0, 1.0, 1.0]) if det_sign > 0 else np.eye(3)
        to_world = rot @ a_f
        to_fsl = a_f @ rot.T

        in_bvec = case_dir / "in.bvec"
        in_bval = case_dir / "in.bval"
        write_bvec(str(in_bvec), raw_dirs.tolist())
        in_bval.write_text(
            " ".join(f"{b:g}" for b in raw_bvals) + "\n", encoding="utf-8"
        )

        # 1. FSL -> World (API, combined FSL+World + provenance)
        out_bvec = case_dir / "comb.bvec"
        out_bval = case_dir / "comb.bval"
        out_grad = case_dir / "comb.b"
        prov_fsl = case_dir / "prov_fsl.json"
        summary = gg.recompute_bval(
            str(out_bvec),
            str(out_bval),
            bvec=str(in_bvec),
            bval=str(in_bval),
            dwi=str(dwi),
            out_grad=str(out_grad),
            provenance=str(prov_fsl),
        )
        assert summary["outputs"] == [str(out_bvec), str(out_bval), str(out_grad)]
        assert any("diverge" in n for n in summary["notes"]) is divergent
        got_fsl = np.loadtxt(out_bvec).T
        got_world = np.loadtxt(out_grad)
        np.testing.assert_array_equal(np.loadtxt(out_bval), expected_bvals)
        np.testing.assert_allclose(got_fsl, expected_unit, atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            got_world[:, :3], expected_unit @ to_world.T, atol=2e-6, rtol=0
        )
        np.testing.assert_array_equal(got_world[:, 3], expected_bvals)

        # Verify 6-decimal formatting and absence of -0.000000 on b0/zeroed rows.
        grad_lines = out_grad.read_text(encoding="utf-8").splitlines()
        for row_idx, line in enumerate(grad_lines):
            toks = line.split()
            assert len(toks) == 4 and all(six_dec.match(t) for t in toks[:3])
            if expected_bvals[row_idx] == 0.0:
                assert toks[:3] == ["0.000000", "0.000000", "0.000000"]

        pf = json.loads(prov_fsl.read_text(encoding="utf-8"))["frame"]
        assert pf["input_format"] == "fsl"
        assert pf["emitted_fsl"] is True and pf["emitted_mrtrix"] is True
        assert pf["frames_divergent"] is divergent
        assert pf["affine_determinant_sign"] == det_sign
        np.testing.assert_allclose(pf["rotation"], rot, atol=1e-6, rtol=0)
        np.testing.assert_allclose(pf["fsl_voxel_map"], a_f, atol=1e-12, rtol=0)
        np.testing.assert_allclose(pf["world_voxel_map"], rot.T, atol=1e-6, rtol=0)

        # 2. World -> FSL via Python CLI (single-format cross output + provenance)
        in_world = case_dir / "in.b"
        world_raw = raw_dirs @ to_world.T
        in_world.write_text(
            "\n".join(
                f"{g[0]:.12g} {g[1]:.12g} {g[2]:.12g} {b:g}"
                for g, b in zip(world_raw, raw_bvals, strict=True)
            )
            + "\n",
            encoding="utf-8",
        )
        rt_bvec = case_dir / "rt.bvec"
        rt_bval = case_dir / "rt.bval"
        prov_world = case_dir / "prov_world.json"
        rc = main(
            [
                "recompute-bval",
                "--grad",
                str(in_world),
                "--dwi",
                str(dwi),
                "--out-bvec",
                str(rt_bvec),
                "--out-bval",
                str(rt_bval),
                "--provenance",
                str(prov_world),
            ]
        )
        assert rc == 0
        np.testing.assert_array_equal(np.loadtxt(rt_bval), expected_bvals)
        np.testing.assert_allclose(
            np.loadtxt(rt_bvec).T, expected_unit, atol=2e-6, rtol=0
        )
        np.testing.assert_allclose(
            np.loadtxt(rt_bvec).T, got_world[:, :3] @ to_fsl.T, atol=2e-6, rtol=0
        )
        for line in rt_bvec.read_text(encoding="utf-8").splitlines():
            toks = line.split()
            assert len(toks) == len(raw_bvals) and all(six_dec.match(t) for t in toks)
            assert toks[0] == "0.000000" and toks[1] == "0.000000"
        pw = json.loads(prov_world.read_text(encoding="utf-8"))["frame"]
        assert pw["input_format"] == "mrtrix"
        assert pw["emitted_fsl"] is True and pw["emitted_mrtrix"] is False
        assert pw["frames_divergent"] is divergent

        # 3. Single-shell round-trip FSL -> World -> FSL and back within 2e-6.
        unit_bvec = case_dir / "unit.bvec"
        unit_bval = case_dir / "unit.bval"
        unit_dirs = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [-0.6, 0.8, 0.0],
                [0.36, -0.48, 0.8],
                [-0.5, -0.5, 0.707107],
            ],
            dtype=float,
        )
        unit_dirs[1:] /= np.linalg.norm(unit_dirs[1:], axis=1, keepdims=True)
        write_bvec(str(unit_bvec), unit_dirs.tolist())
        unit_bval.write_text("0 1000 1000 1000 1000 1000\n", encoding="utf-8")
        step1_world = case_dir / "rt_step1.b"
        step2_bvec = case_dir / "rt_step2.bvec"
        step2_bval = case_dir / "rt_step2.bval"
        step3_world = case_dir / "rt_step3.b"
        gg.recompute_bval(
            bvec=str(unit_bvec),
            bval=str(unit_bval),
            dwi=str(dwi),
            out_grad=str(step1_world),
        )
        gg.recompute_bval(
            str(step2_bvec),
            str(step2_bval),
            grad=str(step1_world),
            dwi=str(dwi),
        )
        gg.recompute_bval(
            bvec=str(step2_bvec),
            bval=str(step2_bval),
            dwi=str(dwi),
            out_grad=str(step3_world),
        )
        np.testing.assert_allclose(
            np.loadtxt(step2_bvec).T, unit_dirs, atol=2e-6, rtol=0
        )
        np.testing.assert_allclose(
            np.loadtxt(step3_world)[:, :3],
            np.loadtxt(step1_world)[:, :3],
            atol=2e-6,
            rtol=0,
        )


@pytest.mark.parametrize("compressed", [False, True])
def test_signal_outside_fit(tmp_path: Path, compressed: bool) -> None:
    data = crossing_phantom(11)
    dwi = tmp_path / "dwi.nii"
    vec, val = write_scheme(str(tmp_path), DIRECTIONS)
    write_bvec(vec, DIRECTIONS + DIRECTIONS[1:4])
    Path(val).write_text(" ".join(map(str, BVALS + [3000] * 3)))
    extra = np.stack([data[..., 0], data[..., 0] * 0.2, data[..., 0] * 0], axis=3)
    write_nifti(str(dwi), np.concatenate((data, extra), axis=3))
    if compressed:
        payload = gzip.compress(dwi.read_bytes())
        dwi = tmp_path / "dwi.nii.gz"
        dwi.write_bytes(payload)
    report = gg.audit(vec, val, dwi=str(dwi), shell=1000)
    path = tmp_path / "report.json"
    timed, profile = gg.audit_profiled(
        str(dwi), vec, val, shell=1000, threads=2, report_path=str(path)
    )
    assert profile.threads == 2 and profile.total > 0
    assert gg.load_report(path) == timed
    assert timed.signal_bvalue == report.signal_bvalue
    assert report.checks["signal_bvalue"].outcome == "WARN"
    assert report.checks["intra_shell_order"].state == "unsupported"
    assert report.signal_bvalue.volume_medians[-3:] == [1000, 200, 0]
    assert [(f.code, f.indices) for f in report.signal_bvalue.findings] == [
        ("dwi_at_b0_level", [8]),
        ("signal_collapse", [10]),
    ]
    assert report.flip == gg.detect_flip(str(dwi), vec, val, shell=1000).flip


def test_bids_inheritance_and_tsv(dataset: dict[str, str], tmp_path: Path) -> None:
    import csv

    from gradlint.cli import main

    sub = tmp_path / "sub-test"
    ses = sub / "ses-01"
    folder = ses / "dwi"
    folder.mkdir(parents=True)
    stem = folder / "sub-test_ses-01_acq-a_dwi"
    shutil.copyfile(dataset["dwi"], stem.with_suffix(".nii"))
    shutil.copyfile(dataset["bvec"], tmp_path / "acq-a_dwi.bvec")
    shutil.copyfile(dataset["bval"], sub / "sub-test_dwi.bval")
    (tmp_path / "dwi.json").write_text(
        '{"PhaseEncodingDirection":"i","TotalReadoutTime":0.05}'
    )
    (ses / "ses-01_dwi.json").write_text('{"PhaseEncodingDirection":"j"}')
    stem.with_suffix(".json").write_text('{"MultibandAccelerationFactor":3}')
    (folder / "acq-b_dwi.bvec").write_text("invalid")
    summary = gg.audit_bids(str(tmp_path), tsv=True)
    assert summary.complete and summary.exit_code == 0
    (run,) = summary.results
    dest = Path(summary.summary_path).parent
    report = gg.load_report(dest / run.report)
    assert report.bids.bvec == "acq-a_dwi.bvec"
    assert report.bids.bval == "sub-test/sub-test_dwi.bval"
    assert len(report.bids.json) == 3
    assert "BIDS sidecar: PE=j, TRT=0.0500s, MB=3" in report.notes
    assert run.best_label == report.flip.best.label
    with (dest / "dataset_summary.tsv").open() as stream:
        (row,) = csv.DictReader(stream, delimiter="\t")
    assert row["best_label"] == run.best_label
    assert float(row["relative_margin"]) == run.relative_margin
    assert run.b0_relative_drift is None and row["b0_relative_drift"] == "n/a"
    shutil.copyfile(dataset["bvec"], stem.with_suffix(".bvecs"))
    assert main(["audit", "--bids", str(tmp_path), "--tsv"]) == summary.exit_code
    assert gg.load_report(dest / run.report).bids.bvec.endswith(".bvecs")
    (folder / "acq-a_dwi.bvec").touch()
    ambiguous = gg.audit_bids(str(tmp_path))
    assert ambiguous.exit_code == 1 and "Ambiguous" in ambiguous.skipped[0].reason

    # Two identical b0 volumes yield a measured zero drift (not n/a).
    two_b0_root = tmp_path / "two_b0"
    two_dir = two_b0_root / "sub-01" / "dwi"
    two_dir.mkdir(parents=True)
    data = crossing_phantom(11)
    write_nifti(
        str(two_dir / "sub-01_dwi.nii"),
        np.concatenate([data, data[..., :1]], axis=3),
    )
    write_bvec(str(two_dir / "sub-01_dwi.bvec"), DIRECTIONS + [DIRECTIONS[0]])
    (two_dir / "sub-01_dwi.bval").write_text(" ".join(map(str, BVALS + [0.0])))
    two_summary = gg.audit_bids(str(two_b0_root), tsv=True)
    assert two_summary.results[0].b0_relative_drift == 0.0
    with (Path(two_summary.summary_path).parent / "dataset_summary.tsv").open() as s:
        (two_row,) = csv.DictReader(s, delimiter="\t")
    assert float(two_row["b0_relative_drift"]) == 0.0
