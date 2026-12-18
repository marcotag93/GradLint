from pathlib import Path

import pytest

import gradlint
from gradlint.cli import main


@pytest.fixture
def scheme(tmp_path: Path) -> list[str]:
    vec, val = tmp_path / "in.bvec", tmp_path / "in.bval"
    vec.write_bytes(b"0 1 0\n0 0 0.5\n0 0 0\n")
    val.write_bytes(b"0 1000 1000\n")
    (tmp_path / "in.b").write_bytes(b"0 0 0 0\n1 0 0 1000\n0 0.5 0 1000\n")
    return ["--bvec", str(vec), "--bval", str(val)]


@pytest.mark.parametrize(
    ("command", "options"),
    [
        ("recompute-bval", ["--grad", "in.b", "--force"]),
        ("recompute-bval", ["--out-bvec", "out"]),
        ("recompute-bval", ["--force", "--out-bvec", "a", "--out-bval", "b"]),
        ("inspect", ["--report", "in.bval"]),
        ("inspect", ["--figures", "fig", "--report", "fig/report.html"]),
        ("inspect", ["--figures", "fig", "--report", "fig/glyphs_inferior.png"]),
        ("recompute-bval", ["--force", "--provenance", "in.bvec.bak"]),
        ("recompute-bval", ["--out-grad", "in.b"]),
        ("recompute-bval", ["--force", "--provenance", "missing/log"]),
    ],
)
def test_rejected_write(
    tmp_path: Path,
    scheme: list[str],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    options: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert main([command, *scheme, *options]) == 1
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_mixed_api_inputs(tmp_path: Path, scheme: list[str]) -> None:
    with pytest.raises(ValueError):
        gradlint.inspect(bvec=scheme[1], bval=scheme[3], grad=str(tmp_path / "in.b"))


def test_recovery_stays_in_source_frame(tmp_path: Path, scheme: list[str]) -> None:
    grad = tmp_path / "in.b"
    grad.write_bytes(b"# world\n0 0 0 0\n-0.5 0.5 0 1000 # mixed\n0 0 1 1000\n")
    original = grad.read_bytes()
    with pytest.raises(ValueError, match="geometry"):
        gradlint.recompute_bval(
            str(tmp_path / "x.bvec"), str(tmp_path / "x.bval"), grad=str(grad)
        )
    with pytest.raises(ValueError, match="geometry"):
        gradlint.recompute_bval(
            bvec=scheme[1], bval=scheme[3], out_grad=str(tmp_path / "x.b")
        )
    assert not list(tmp_path.glob("x.*"))
    out = tmp_path / "out.b"
    summary = gradlint.recompute_bval(grad=str(grad), out_grad=str(out))
    assert summary["outputs"] == [str(out)]
    assert out.read_text().splitlines()[1] == "-0.707107 0.707107 0.000000 500"
    assert grad.read_bytes() == original
    assert main(["recompute-bval", "--grad", str(grad), "--force"]) == 0
    assert grad.read_bytes() == out.read_bytes()
    assert (tmp_path / "in.b.bak").read_bytes() == original


def test_multishell_recovery_is_preview_only(tmp_path: Path, scheme: list[str]) -> None:
    Path(scheme[3]).write_bytes(b"0 1000 2000\n")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    summary = gradlint.recompute_bval(bvec=scheme[1], bval=scheme[3], dry_run=True)
    assert summary["outputs"] == []
    assert any("multishell" in note for note in summary["notes"])
    for flags in ([], ["--force"]):
        assert (
            main(
                [
                    "recompute-bval",
                    *scheme,
                    *flags,
                    "--provenance",
                    str(tmp_path / "log.json"),
                ]
            )
            == 1
        )
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_recovery_rounding_and_shell_boundary(tmp_path: Path) -> None:
    grad = tmp_path / "in.b"
    grad.write_bytes(b"1 0 0 1050\n0.02 0 0 1000\n0 0.022 0 1000\n")
    out = tmp_path / "out.b"
    summary = gradlint.recompute_bval(grad=str(grad), out_grad=str(out))
    assert summary["new_b0_count"] == 2
    assert summary["b_nominal"] == 1050
    assert out.read_text().splitlines()[1:] == [
        "0.000000 0.000000 0.000000 0",
        "0.000000 1.000000 0.000000 1",
    ]


@pytest.mark.parametrize(
    "row",
    [
        "# empty",
        "NaN 0 0 0",
        "1 0 0 NaN",
        "inf 0 0 1000",
        "1 0 0 -inf",
        "1 0 0 -1",
        "0 0 0 51",
        "1e-6 0 0 1000",
        "1e300 0 0 1000",
        "1 0 0 1000 42",
    ],
)
def test_invalid_gradient_has_no_report(tmp_path: Path, row: str) -> None:
    grad = tmp_path / "bad.b"
    grad.write_text(row)
    report = tmp_path / "report.json"
    assert main(["inspect", "--grad", str(grad), "--report", str(report)]) == 1
    with pytest.raises(ValueError, match=r"bad\.b"):
        gradlint.inspect(grad=str(grad))
    assert not report.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tolerance", -1.0),
        ("norm_tolerance", float("inf")),
        ("b0_threshold", float("nan")),
        ("shell", 50.0),
        ("step", 0.0),
        ("step", float("nan")),
        ("margin_threshold", 1.01),
    ],
)
def test_invalid_options(scheme: list[str], key: str, value: float) -> None:
    with pytest.raises(ValueError):
        gradlint.audit(scheme[1], scheme[3], **{key: value})


def test_in_place_relative_alias_allowed_and_hard_link_rejected(
    tmp_path: Path, scheme: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.chdir(tmp_path)
    original_vec = Path("in.bvec").read_bytes()
    original_val = Path("in.bval").read_bytes()
    os.link("in.bvec", "hard.bvec")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert (
        main(
            [
                "recompute-bval",
                "--bvec",
                "in.bvec",
                "--bval",
                "in.bval",
                "--force",
                "--out-bvec",
                "hard.bvec",
                "--out-bval",
                "in.bval",
            ]
        )
        == 1
    )
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    assert (
        main(
            [
                "recompute-bval",
                "--bvec",
                "in.bvec",
                "--bval",
                "in.bval",
                "--force",
                "--out-bvec",
                "./in.bvec",
                "--out-bval",
                "./in.bval",
            ]
        )
        == 0
    )
    assert Path("in.bvec.bak").read_bytes() == original_vec
    assert Path("in.bval.bak").read_bytes() == original_val


def test_invalid_option_fails_before_reading_dwi(
    tmp_path: Path, scheme: list[str]
) -> None:
    from gradlint import _gradlint

    missing = str(tmp_path / "missing.nii.gz")
    with pytest.raises(ValueError, match="step"):
        gradlint.audit(scheme[1], scheme[3], dwi=missing, step=0.0)
    with pytest.raises(ValueError, match="step"):
        gradlint.detect_flip(missing, bvec=scheme[1], bval=scheme[3], step=0.0)
    for kwargs in (
        {"step_mm": 0.0},
        {"step_mm": -1.0},
        {"step_mm": float("nan")},
        {"step": 1.0, "step_mm": 4.0},
    ):
        with pytest.raises(ValueError, match="step_mm"):
            gradlint.detect_flip(missing, bvec=scheme[1], bval=scheme[3], **kwargs)
        with pytest.raises(ValueError, match="step_mm"):
            _gradlint.detect_flip_with_glyphs(
                missing, bvec=scheme[1], bval=scheme[3], **kwargs
            )


def _write_header_only_nifti(
    path: Path,
    shape: tuple[int, ...] = (64, 64, 40, 3),
    *,
    sform_code: int = 1,
    srow: tuple[tuple[float, float, float, float], ...] = (
        (-2.0, 0.0, 0.0, 0.0),
        (0.0, 2.0, 0.0, 0.0),
        (0.0, 0.0, 2.0, 0.0),
    ),
    qform_code: int = 0,
    qfac: float = 1.0,
    pixdim: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> Path:
    import struct

    dim = ([len(shape)] + list(shape) + [1] * 7)[:8]
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, *dim)
    struct.pack_into("<h", hdr, 70, 16)
    struct.pack_into("<h", hdr, 72, 32)
    struct.pack_into("<8f", hdr, 76, qfac, *pixdim, 1.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<f", hdr, 112, 1.0)
    hdr[123] = 2
    struct.pack_into("<h", hdr, 252, qform_code)
    struct.pack_into("<h", hdr, 254, sform_code)
    for row, offset in zip(srow, (280, 296, 312), strict=True):
        struct.pack_into("<4f", hdr, offset, *row)
    hdr[344:348] = b"n+1\x00"
    path.write_bytes(hdr)
    return path


def test_recompute_bval_dwi_safety_and_f09_gates(
    tmp_path: Path, scheme: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    dwi = _write_header_only_nifti(tmp_path / "dwi.nii")
    no_orient = _write_header_only_nifti(
        tmp_path / "no_orient.nii", sform_code=0, qform_code=0
    )
    sheared = _write_header_only_nifti(
        tmp_path / "sheared.nii",
        srow=((2.0, 0.5, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0), (0.0, 0.0, 2.0, 0.0)),
    )
    conflict = _write_header_only_nifti(
        tmp_path / "conflict.nii", sform_code=1, qform_code=1, qfac=1.0
    )
    wrong_vols = _write_header_only_nifti(tmp_path / "wrong.nii", shape=(8, 8, 8, 5))

    # Invalid b0_threshold fails before reading a missing --dwi.
    with pytest.raises(ValueError, match="b0"):
        gradlint.recompute_bval(
            bvec=scheme[1],
            bval=scheme[3],
            dwi=str(tmp_path / "absent.nii"),
            out_grad=str(tmp_path / "out.b"),
            b0_threshold=float("nan"),
        )

    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    refused = [
        [*scheme, "--dwi", str(dwi), "--out-grad", str(dwi)],
        [*scheme, "--dwi", str(dwi), "--out-grad", "cross.b", "--provenance", str(dwi)],
        [
            "--grad",
            "in.b",
            "--dwi",
            str(dwi),
            "--out-bvec",
            str(dwi),
            "--out-bval",
            "out.bval",
        ],
        [*scheme, "--dwi", str(dwi), "--out-grad", "cross.b", "--force"],
        [
            "--grad",
            "in.b",
            "--dwi",
            str(dwi),
            "--out-bvec",
            "x.bvec",
            "--out-bval",
            "x.bval",
            "--force",
        ],
        [*scheme, "--dwi", str(no_orient), "--out-grad", "cross.b"],
        [*scheme, "--dwi", str(sheared), "--out-grad", "cross.b"],
        [*scheme, "--dwi", str(conflict), "--out-grad", "cross.b"],
        [*scheme, "--dwi", str(conflict), "--out-grad", "cross.b", "--dry-run"],
        [*scheme, "--dwi", str(wrong_vols), "--out-grad", "cross.b"],
    ]
    for args in refused:
        assert main(["recompute-bval", *args]) == 1
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    # Combined in-place + cross-format succeeds with backups and preserves --dwi.
    orig_vec = Path("in.bvec").read_bytes()
    orig_val = Path("in.bval").read_bytes()
    orig_grad = Path("in.b").read_bytes()
    assert (
        main(
            [
                "recompute-bval",
                "--bvec",
                "in.bvec",
                "--bval",
                "in.bval",
                "--dwi",
                str(dwi),
                "--out-bvec",
                "in.bvec",
                "--out-bval",
                "in.bval",
                "--out-grad",
                "from_fsl.b",
                "--force",
            ]
        )
        == 0
    )
    assert Path("in.bvec.bak").read_bytes() == orig_vec
    assert Path("in.bval.bak").read_bytes() == orig_val
    assert Path("from_fsl.b").is_file()
    assert dwi.read_bytes() == before[dwi]

    assert (
        main(
            [
                "recompute-bval",
                "--grad",
                "in.b",
                "--dwi",
                str(dwi),
                "--out-grad",
                "in.b",
                "--out-bvec",
                "from_world.bvec",
                "--out-bval",
                "from_world.bval",
                "--force",
            ]
        )
        == 0
    )
    assert Path("in.b.bak").read_bytes() == orig_grad
    assert Path("from_world.bvec").is_file() and Path("from_world.bval").is_file()
    assert dwi.read_bytes() == before[dwi]


@pytest.mark.parametrize(
    "extra",
    [
        ["--glyph-center", "1,2,3"],
        ["--glyph-roi", "both"],
        ["--figures", "fig", "--glyph-center", "1,2"],
        ["--figures", "fig", "--glyph-center=-1,2,3"],
        ["--figures", "fig", "--glyph-center", "1,-2,3"],
        ["--figures", "fig", "--glyph-center", "1,2.5,3"],
        ["--figures", "fig", "--glyph-center", "1,2,3", "--glyph-roi", "inferior"],
        ["--figures", "fig", "--glyph-center", "1,2,3", "--glyph-roi", "auto"],
    ],
)
def test_invalid_glyph_cli_options_fail_before_reading_dwi(
    tmp_path: Path, scheme: list[str], extra: list[str]
) -> None:
    missing = str(tmp_path / "missing.nii.gz")
    for cmd in ("audit", "detect-flip"):
        assert main([cmd, *scheme, "--dwi", missing, *extra]) == 1
    assert not (tmp_path / "fig").exists()
    assert (
        main(
            [
                "audit",
                *scheme,
                "--figures",
                str(tmp_path / "fig"),
                "--glyph-roi",
                "both",
            ]
        )
        == 1
    )
    assert main(["audit", "--bids", str(tmp_path), "--glyph-roi", "both"]) == 1
