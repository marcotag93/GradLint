from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gradlint import Report, load_report, render_html, render_markdown


def sample_glyphs() -> dict[str, Any]:
    shape = (9, 9, 9)
    grid = np.indices(shape, dtype=float)
    center = (np.asarray(shape, dtype=float) - 1.0)[:, None, None, None] / 2.0
    radius = np.sqrt(np.sum((grid - center) ** 2, axis=0))
    v1 = np.zeros((*shape, 3), dtype=np.float32)
    v1[..., 0] = 1.0
    fa = np.full(shape, 0.7, dtype=np.float32)
    s0 = np.maximum(0.0, 1000.0 - radius * 120.0).astype(np.float32)
    mask = (radius <= 3.5).astype(np.uint8)
    return {
        "shape": shape,
        "affine": np.diag([-2.0, 2.0, 2.0, 1.0]).tolist(),
        "voxel_sizes": [2.0, 2.0, 2.0],
        "frame_map": np.eye(3).tolist(),
        "v1": v1.tobytes(),
        "fa": fa.tobytes(),
        "s0": s0.tobytes(),
        "mask": mask.tobytes(),
    }


def sample_report() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tool": "gradlint",
        "tool_version": "0.1.0",
        "timestamp": "2026-06-13T12:00:00Z",
        "status": "FLAG",
        "inputs": [
            {"path": "dwi.bvec", "sha256": "a" * 64, "bytes": 128},
        ],
        "scheme": {
            "directions": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            "bvals": [0.0, 1000.0, 1000.0, 1000.0],
        },
        "shells": {
            "b0_threshold": 50.0,
            "tolerance": 0.05,
            "shells": [
                {
                    "nominal_b": 0.0,
                    "mean_b": 0.0,
                    "min_b": 0.0,
                    "max_b": 0.0,
                    "count": 1,
                    "indices": [0],
                    "is_b0": True,
                },
                {
                    "nominal_b": 1000.0,
                    "mean_b": 1000.0,
                    "min_b": 1000.0,
                    "max_b": 1000.0,
                    "count": 3,
                    "indices": [1, 2, 3],
                    "is_b0": False,
                },
            ],
            "b0": {"count": 1, "indices": [0], "spacings": []},
            "non_integer_bvals": [],
        },
        "b0_drift": {
            "indices": [0, 10, 20],
            "mean_signal": [100.0, 98.0, 96.0],
            "slope": -0.2,
            "relative_drift": 0.04,
        },
        "angular": {
            "duplicate_angle_deg": 5.0,
            "shells": [
                {
                    "nominal_b": 1000.0,
                    "count": 3,
                    "electrostatic_energy": 12.5,
                    "condition_number": 1.7,
                    "meets_dti_minimum": False,
                    "meets_dti_recommended": False,
                    "meets_csd_minimum": False,
                    "duplicates": [],
                }
            ],
        },
        "flip": {
            "working_b": 1000.0,
            "n_wm_voxels": 42,
            "ranking": [
                {
                    "label": "-x+y+z",
                    "matrix": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "is_identity": False,
                    "coherence": 0.91,
                    "n_samples": 80,
                },
                {
                    "label": "+x+y+z",
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "is_identity": True,
                    "coherence": 0.60,
                    "n_samples": 80,
                },
            ],
            "best": {
                "label": "-x+y+z",
                "matrix": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "is_identity": False,
                "coherence": 0.91,
                "n_samples": 80,
            },
            "runner_up": {
                "label": "+x+y+z",
                "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "is_identity": True,
                "coherence": 0.60,
                "n_samples": 80,
            },
            "identity_coherence": 0.60,
            "margin": 0.31,
            "relative_margin": 0.34,
            "decision": "FLAG",
            "recommended_transform": [
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            "recommended_label": "-x+y+z",
        },
        "repair": {
            "matrix": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "label": "-x+y+z",
            "outputs": ["dwi.repaired.bvec", "dwi.repaired.bval"],
        },
        "notes": ["auto-repaired from a clear flip"],
    }


def report_with_correction_state(
    decision: str, repair_outputs: list[str] | None
) -> Report:
    data = copy.deepcopy(sample_report())
    data["status"] = decision
    data["flip"]["decision"] = decision
    if decision == "PASS":
        data["flip"]["best"] = copy.deepcopy(data["flip"]["ranking"][1])
    if repair_outputs is None:
        data.pop("repair")
    else:
        data["repair"]["outputs"] = repair_outputs
    return Report.from_dict(data)


@pytest.mark.parametrize(
    ("decision", "outputs", "kind", "glyph_title", "summary"),
    [
        (
            "PASS",
            None,
            "unchanged",
            "CURRENT TABLE — no correction applied",
            "PASS — no signed axis permutation error detected.",
        ),
        (
            "WARN",
            None,
            "withheld",
            "BEST CANDIDATE PREVIEW — not applied",
            "WARN — correction withheld because confidence is below the threshold.",
        ),
        (
            "WARN",
            ["fixed.bvec", "fixed.bval"],
            "force_applied",
            "CORRECTED TABLE — force-applied",
            "WARN — correction applied explicitly with --force-repair; "
            "verdict remains WARN.",
        ),
        (
            "FLAG",
            ["fixed.bvec", "fixed.bval"],
            "applied",
            "CORRECTED TABLE — applied",
            "FLAG — correction applied.",
        ),
        (
            "FLAG",
            None,
            "recommended",
            "BEST CANDIDATE PREVIEW — not applied",
            "FLAG — correction recommended but not applied.",
        ),
        (
            "WARN",
            [],
            "dry_run",
            "PROPOSED CORRECTION — dry run, not written",
            "WARN — proposed correction computed in dry-run mode; no files written.",
        ),
        (
            "FLAG",
            [],
            "dry_run",
            "PROPOSED CORRECTION — dry run, not written",
            "FLAG — proposed correction computed in dry-run mode; no files written.",
        ),
    ],
)
def test_correction_presentation_states(
    decision: str,
    outputs: list[str] | None,
    kind: str,
    glyph_title: str,
    summary: str,
) -> None:
    from gradlint.report.model import correction_presentation

    report = report_with_correction_state(decision, outputs)
    original = copy.deepcopy(report)
    presentation = correction_presentation(report)
    md = render_markdown(report)
    assert summary in md
    assert summary in render_html(report, with_figures=False)
    assert ("## Applied repair" in md) == bool(outputs)
    assert report == original

    assert presentation is not None
    assert presentation.kind == kind
    assert presentation.glyph_title == glyph_title
    assert presentation.summary == summary


@pytest.mark.parametrize(
    ("decision", "outputs", "exit_code"),
    [
        ("PASS", None, 0),
        ("WARN", None, 3),  # withheld: pipeline halts
        ("WARN", ["fixed.bvec", "fixed.bval"], 0),  # force-applied: continues
        ("WARN", [], 3),  # force-repair dry-run: nothing written
        ("FLAG", ["fixed.bvec", "fixed.bval"], 0),
        ("FLAG", None, 0),
        ("FLAG", [], 0),
    ],
)
def test_report_exit_code(
    decision: str, outputs: list[str] | None, exit_code: int
) -> None:
    from gradlint.cli import _report_exit_code

    report = report_with_correction_state(decision, outputs)
    assert _report_exit_code(report) == exit_code


def test_scheme_warn_with_pass_flip_needs_no_gradient_correction() -> None:
    from gradlint.report.model import correction_presentation

    data = copy.deepcopy(sample_report())
    data["status"] = "WARN"
    data["flip"]["decision"] = "PASS"
    data["flip"]["best"] = copy.deepcopy(data["flip"]["ranking"][1])
    data.pop("repair")

    report = Report.from_dict(data)
    presentation = correction_presentation(report)

    assert presentation is not None
    assert presentation.kind == "unchanged"
    assert presentation.summary in render_html(report, with_figures=False)
    assert presentation.summary in render_markdown(report)
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import glyph_figure

    fig = glyph_figure(report, sample_glyphs())
    assert any(
        presentation.summary.rstrip(".") in text.get_text()
        for axis in fig.axes
        for text in axis.texts
    )
    plt.close(fig)
    assert presentation.summary == (
        "WARN — scheme QC warning. No signed axis permutation error detected."
    )


@pytest.mark.parametrize(
    ("status", "decision", "evidence", "outputs", "glyph_title", "summary"),
    [
        (
            "WARN",
            "FLAG",
            {},
            None,
            "BEST CANDIDATE PREVIEW — not applied",
            "WARN — correction withheld; --apply-repair is required after "
            "verifying volume-to-gradient pairing.",
        ),
        (
            "WARN",
            "WARN",
            {"inconclusive": True},
            None,
            "INCONCLUSIVE — repair disabled",
            "WARN — zero coherence or tied conventions. Repair disabled.",
        ),
        (
            "WARN",
            "FLAG",
            {"handedness_conflict": True},
            [],
            "BEST CANDIDATE PREVIEW — repair disabled",
            "Repair disabled because sform and qform disagree on handedness.",
        ),
        (
            "WARN",
            "FLAG",
            {"amplitude_blocked": True},
            None,
            "BEST CANDIDATE PREVIEW — repair withheld (non-unit norms)",
            "WARN — repair withheld because non-unit gradient norms suggest "
            "amplitude encoding; resolve b-values before applying orientation "
            "repairs.",
        ),
    ],
)
def test_disabled_and_withheld_states_align_across_renderers(
    status: str,
    decision: str,
    evidence: dict[str, Any],
    outputs: list[str] | None,
    glyph_title: str,
    summary: str,
) -> None:
    from gradlint.report.model import correction_presentation

    data = copy.deepcopy(sample_report())
    data["status"] = status
    data["flip"]["decision"] = decision
    data["flip"]["evidence"] = evidence
    data["notes"] = []
    if outputs is None:
        data.pop("repair")
    else:
        data["repair"]["outputs"] = outputs
    before = json.dumps(data, sort_keys=True)
    report = Report.from_dict(data)
    presentation = correction_presentation(report)
    assert presentation is not None
    assert presentation.kind == "withheld"
    assert presentation.glyph_title == glyph_title
    assert presentation.summary == summary
    md = render_markdown(report)
    html = render_html(report, with_figures=False)
    assert "## Applied repair" not in md
    assert summary in md and summary in html
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import glyph_figure

    fig = glyph_figure(report, sample_glyphs())
    text = "\n".join(
        [axis.get_title() for axis in fig.axes]
        + [item.get_text() for axis in fig.axes for item in axis.texts]
    )
    plt.close(fig)
    assert glyph_title in text
    assert summary.rstrip(".") in text
    assert json.dumps(data, sort_keys=True) == before


@pytest.mark.parametrize(
    ("decision", "outputs", "summary"),
    [
        ("PASS", None, "PASS — no signed axis permutation error detected."),
        (
            "WARN",
            None,
            "WARN — correction withheld because confidence is below the threshold.",
        ),
        (
            "WARN",
            ["fixed.bvec", "fixed.bval"],
            "WARN — correction applied explicitly with --force-repair; "
            "verdict remains WARN.",
        ),
        ("FLAG", ["fixed.bvec", "fixed.bval"], "FLAG — correction applied."),
        ("FLAG", None, "FLAG — correction recommended but not applied."),
        (
            "FLAG",
            [],
            "FLAG — proposed correction computed in dry-run mode; no files written.",
        ),
    ],
)
def test_html_reports_correction_action(
    decision: str, outputs: list[str] | None, summary: str
) -> None:
    html = render_html(
        report_with_correction_state(decision, outputs), with_figures=False
    )

    assert "Correction status" in html
    assert summary in html


def test_legacy_and_future_checks() -> None:
    data = sample_report()
    data["tool_version"] = "1.2.0"
    legacy = Report.from_json(json.dumps(data))
    assert legacy.checks is None
    assert legacy.angular.shells[0].l_max is None
    assert not legacy.angular.shells[0].angular_detail
    assert "## Checks" not in render_markdown(legacy)
    assert "<h2>Checks" not in render_html(legacy, with_figures=False)
    data["checks"] = {
        "scheme": {"state": "executed", "outcome": "PASS", "extra": 1},
        "future": {"state": "pending"},
        "metadata": 2,
    }
    data["bids"] = {
        "bvec": "dwi.bvec",
        "bval": "dwi.bval",
        "json": ["dwi.json"],
        "extra": 1,
    }
    data["signal_bvalue"] = {
        "foreground_samples": 12,
        "volume_medians": [1000, None],
        "shell_medians": [1000, 450],
        "findings": [{"code": "signal_collapse", "indices": [1], "extra": True}],
        "extra": 2,
    }
    parsed = Report.from_dict(data)
    checks = parsed.checks
    assert checks["scheme"].outcome == "PASS"
    assert checks["future"].state == "pending"
    assert parsed.bids is not None and parsed.bids.bvec == "dwi.bvec"
    assert parsed.signal_bvalue is not None
    assert parsed.signal_bvalue.volume_medians == [1000.0, None]
    assert parsed.signal_bvalue.findings[0].indices == [1]

    import gradlint as gg

    profile = gg.AuditProfile.from_dict(
        {
            "threads": 2.0,
            "decompress": 0.1,
            "convert": 0.2,
            "fit": 0.3,
            "coherence": 0.01,
            "other": 0.02,
            "total": 0.63,
            "extra": 9,
        }
    )
    assert profile.threads == 2
    summary = gg.BidsSummary.from_dict(
        {
            "run_id": "r1",
            "complete": True,
            "exit_code": 0,
            "n_detected": 1,
            "n_evaluated": 1,
            "n_skipped": 0,
            "n_failed": 0,
            "skipped": [],
            "failed": [],
            "tool": "gradlint",
            "bids_root": "/tmp",
            "n_datasets": 1,
            "status": "PASS",
            "results": [
                {
                    "name": "sub-01_dwi",
                    "dwi": "/tmp/sub-01_dwi.nii",
                    "status": "PASS",
                    "path": "sub-01/dwi/sub-01_dwi.nii",
                    "report": "sub-01_dwi_report.json",
                    "timestamp": "2026-12-17T00:00:00Z",
                    "b0_relative_drift": None,
                    "extra": 1,
                }
            ],
            "summary_path": "/tmp/dataset_summary.json",
            "extra": 2,
        }
    )
    assert summary.results[0].b0_relative_drift is None


def test_model_parses_full_report() -> None:
    report = Report.from_dict(sample_report())
    assert report.status == "FLAG"
    assert report.flip is not None
    assert report.flip.best.label == "-x+y+z"
    assert len(report.flip.ranking) == 2
    assert report.shells is not None
    assert report.shells.shells[1].count == 3
    assert report.repair is not None
    assert report.repair.outputs[0] == "dwi.repaired.bvec"


def test_load_report_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(sample_report()), encoding="utf-8")
    report = load_report(path)
    assert report.tool_version == "0.1.0"
    assert report.angular is not None
    assert report.angular.shells[0].condition_number == 1.7


def test_optional_sections_default_to_none() -> None:
    minimal = {
        "schema_version": 1,
        "tool": "gradlint",
        "tool_version": "0.1.0",
        "timestamp": "2026-06-13T12:00:00Z",
        "status": "PASS",
        "scheme": {"directions": [[1.0, 0.0, 0.0]], "bvals": [1000.0]},
    }
    report = Report.from_dict(minimal)
    assert report.flip is None
    assert report.shells is None
    assert report.inputs == []


@pytest.mark.parametrize("count", [0, 1, 2])
def test_drift_support_and_scheme_scope(count: int) -> None:
    data = sample_report()
    data.pop("flip")
    data.pop("repair")
    data["b0_drift"].update(
        indices=list(range(count)),
        mean_signal=[100.0] * count,
        slope=0,
        relative_drift=0,
    )
    report = Report.from_dict(data)
    for rendered in (render_markdown(report), render_html(report, with_figures=False)):
        assert "Scheme only" in rendered
        assert ("Not estimable" in rendered) == (count < 2)
        assert ("0.00%" in rendered) == (count == 2)


def test_markdown_contains_key_sections() -> None:
    md = render_markdown(Report.from_dict(sample_report()))
    assert "FLAG" in md
    assert "Flip / permutation detection" in md
    assert "`-x+y+z`" in md
    assert "Applied repair" in md
    assert "b-value / shell structure" in md
    assert "Angular scheme quality" in md


def test_html_without_figures_is_self_contained() -> None:
    html = render_html(Report.from_dict(sample_report()), with_figures=False)
    assert html.startswith("<!DOCTYPE html>")
    assert "gradlint · FLAG" in html
    assert "#c0271b" in html  # FLAG banner color
    assert "<table>" in html
    assert "data:image/png" not in html


def test_html_with_figures_embeds_base64_images() -> None:
    pytest.importorskip("matplotlib")
    html = render_html(Report.from_dict(sample_report()), with_figures=True)
    assert "data:image/png;base64," in html
    assert html.count("<img") >= 3


def test_build_figures_includes_margin_gauge() -> None:
    pytest.importorskip("matplotlib")
    from gradlint.report.figures import build_figures

    figures = build_figures(Report.from_dict(sample_report()))
    assert {"shells", "sphere", "drift", "coherence", "margin"} <= set(figures)
    assert all(uri.startswith("data:image/png;base64,") for uri in figures.values())


def test_margin_figure_uses_report_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    from gradlint.report import figures

    payload = sample_report()
    payload["flip"]["margin_threshold"] = 0.005
    report = Report.from_dict(payload)
    assert report.flip is not None
    assert report.flip.margin_threshold == 0.005
    assert "0.5%" in render_html(report, with_figures=False)
    assert "0.5%" in render_markdown(report)
    monkeypatch.setattr(figures, "_encode", lambda fig: fig)
    fig = figures.margin_gauge(report)
    assert "0.5% repair threshold" in [item.get_text() for item in fig.axes[0].texts]
    plt.close(fig)


def test_antipodal_identity_is_green(monkeypatch: pytest.MonkeyPatch) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from matplotlib.colors import to_hex

    from gradlint.report import figures

    data = sample_report()
    best = data["flip"]["ranking"][0]
    best.update(label="-x-y-z", matrix=[[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    data["flip"]["best"] = best
    monkeypatch.setattr(figures, "_encode", lambda fig: fig)
    fig = figures.coherence_bar(Report.from_dict(data))
    color = to_hex(fig.axes[0].patches[0].get_facecolor())
    assert color == figures.STATUS_COLORS["PASS"]
    plt.close(fig)


def test_glyph_figure_is_opt_in_and_embedded_in_html() -> None:
    pytest.importorskip("matplotlib")
    from gradlint.report.figures import build_figures

    report = Report.from_dict(sample_report())
    assert "glyphs" not in build_figures(report)
    figures = build_figures(report, glyphs=sample_glyphs())
    assert figures["glyphs"].startswith("data:image/png;base64,")
    html = render_html(report, glyphs=sample_glyphs())
    assert 'alt="tensor glyph orientation"' in html


@pytest.mark.parametrize(
    ("decision", "outputs", "expected"),
    [
        ("PASS", None, "CURRENT TABLE — no correction applied"),
        ("WARN", None, "BEST CANDIDATE PREVIEW — not applied"),
        (
            "WARN",
            ["fixed.bvec", "fixed.bval"],
            "CORRECTED TABLE — force-applied",
        ),
        ("FLAG", ["fixed.bvec", "fixed.bval"], "CORRECTED TABLE — applied"),
        ("FLAG", None, "BEST CANDIDATE PREVIEW — not applied"),
        ("FLAG", [], "PROPOSED CORRECTION — dry run, not written"),
    ],
)
def test_glyph_title_reports_correction_action(
    decision: str, outputs: list[str] | None, expected: str
) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import glyph_figure

    figure = glyph_figure(
        report_with_correction_state(decision, outputs), sample_glyphs()
    )
    text = "\n".join(
        [axis.get_title() for axis in figure.axes]
        + [item.get_text() for axis in figure.axes for item in axis.texts]
    )
    plt.close(figure)

    assert expected in text


def test_glyph_vectors_are_transformed_after_cropping() -> None:
    from gradlint.report.glyphs import canonical_vectors, transform_vectors

    values = np.arange(5 * 6 * 7 * 3, dtype=np.float32).reshape(5, 6, 7, 3)
    matrix = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    axes = (1, 0, 2)
    signs = (-1, 1, -1)
    crop = (slice(1, 4), slice(1, 5), slice(2, 6))

    expected = transform_vectors(values, matrix)
    expected = np.transpose(expected, axes=(*axes, 3))
    for axis, sign in enumerate(signs):
        if sign < 0:
            expected = np.flip(expected, axis=axis)
    expected = expected[..., list(axes)] * np.asarray(signs, dtype=float)

    np.testing.assert_allclose(
        canonical_vectors(values, matrix, axes, signs, crop), expected[crop]
    )


def test_repair_entry_points_are_removed() -> None:
    import gradlint
    from gradlint import _gradlint, api
    from gradlint.cli import build_parser

    for module in (gradlint, api, _gradlint):
        assert not hasattr(module, "repair")
        assert not hasattr(module, "repair_with_glyphs")
    assert "repair" not in gradlint.__all__
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["repair"])
    assert error.value.code == 2


def test_force_replaces_in_place_cli_flag() -> None:
    from gradlint.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "audit",
            "--dwi",
            "dwi.nii.gz",
            "--bvec",
            "dwi.bvec",
            "--bval",
            "dwi.bval",
            "--out-bvec",
            "out.bvec",
            "--out-bval",
            "out.bval",
            "--force",
        ]
    )
    assert args.force is True
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "audit",
                "--dwi",
                "dwi.nii.gz",
                "--out-bvec",
                "out.bvec",
                "--out-bval",
                "out.bval",
                "--in-place",
            ]
        )


def test_save_figures_writes_png_files(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from gradlint.report.figures import save_figures

    written = save_figures(Report.from_dict(sample_report()), tmp_path / "figs")
    assert written and (tmp_path / "figs" / "margin.png") in written
    for path in written:
        assert path.suffix == ".png"
        assert path.read_bytes().startswith(b"\x89PNG")


def test_render_failure_preserves_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from gradlint.report.figures import build_figures

    backend, figures = plt.get_backend(), plt.get_fignums()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("save failure")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(RuntimeError, match="save failure"):
        build_figures(Report.from_dict(sample_report()))
    assert (plt.get_backend(), plt.get_fignums()) == (backend, figures)

    code = (
        "import importlib.util, sys, matplotlib;"
        "matplotlib.use('svg');"
        "from gradlint.report.figures import build_figures;"
        "from gradlint.report.model import Report;"
        f"s = importlib.util.spec_from_file_location('tr', {__file__!r});"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m);"
        "r = Report.from_dict(m.sample_report());"
        "figs = build_figures(r, glyphs=m.sample_glyphs());"
        "assert 'glyphs' in figs and matplotlib.get_backend().lower() == 'svg';"
        "assert 'matplotlib.pyplot' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_glyph_crop_matches_double_precision() -> None:
    from gradlint.report.glyphs import brainstem_center, otsu_threshold

    contiguous = np.random.default_rng(42).random((42, 33, 17), dtype=np.float32)
    values = contiguous[::-1]
    threshold = otsu_threshold(values.astype(float))
    assert otsu_threshold(values) == threshold
    assert otsu_threshold(contiguous) == threshold
    foreground = values >= threshold
    foreground[:5, :, :] = False
    foreground[:, :, -4:] = False
    coords = np.argwhere(foreground)
    low, high = coords.min(axis=0), coords.max(axis=0)
    expected = np.rint(low + [0.5, 0.42, 0.28] * (high - low))
    np.testing.assert_array_equal(brainstem_center(foreground), expected)


def test_glyph_orientation_metadata_obliquity_and_counts() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import glyph_figure, orientation_summary

    theta = np.deg2rad(20.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    oblique = np.array(
        [
            [-2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0 * c, -2.0 * s, 0.0],
            [0.0, 2.0 * s, 2.0 * c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    info = orientation_summary(oblique)
    assert info.native_code == "LAS"
    assert info.ras_mapping == "(-i, +j, +k)"
    assert abs(info.obliquity_deg - 20.0) < 1e-6

    payload = sample_glyphs()
    payload["affine"] = oblique.tolist()
    report = Report.from_dict(sample_report())
    fig = glyph_figure(report, payload)
    try:
        all_text = "\n".join(
            [axis.get_title() for axis in fig.axes]
            + [item.get_text() for axis in fig.axes for item in axis.texts]
        )
        assert "native LAS → nearest RAS (-i, +j, +k)" in all_text
        assert "obliquity 20.0° (voxel grid, not resampled)" in all_text
        assert "display only; coherence scoring uses the full mask" in all_text
        assert "crossing fibers" in all_text
        assert "brainstem heuristic" not in all_text

        # Axes layout: [0]=title, [1]=footer, then 3 rows x 3 panel columns.
        panel_axes = fig.axes[2:]
        assert len(panel_axes) == 9
        for row in range(3):
            col0 = panel_axes[row * 3]
            col1 = panel_axes[row * 3 + 1]
            np.testing.assert_array_equal(
                col0.images[0].get_array(), col1.images[0].get_array()
            )
            assert col0.get_xlim() == col1.get_xlim()
            assert col0.get_ylim() == col1.get_ylim()
            for col in (col0, col1):
                drawn = sum(len(lc.get_segments()) for lc in col.collections)
                assert f"n={drawn} glyphs" in col.get_title()
    finally:
        plt.close(fig)


def test_glyph_roi_selection_custom_center_and_empty_warning() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.figures import build_figures
    from gradlint.report.glyphs import (
        canonical_to_native,
        glyph_figure,
        native_to_canonical,
        orientation_summary,
    )

    pir = np.array(
        [
            [0.0, 0.0, 2.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0],
            [0.0, -2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    orient = orientation_summary(pir)
    assert orient.native_code == "PIR"
    assert orient.ras_mapping == "(+k, -i, -j)"
    assert orient.obliquity_deg == 0.0

    native_pt = (2, 3, 5)
    shape = (9, 9, 9)
    canon = native_to_canonical(native_pt, shape, orient.axes, orient.signs)
    assert canonical_to_native(canon, shape, orient.axes, orient.signs) == native_pt

    report = Report.from_dict(sample_report())
    payload = sample_glyphs()
    payload["affine"] = pir.tolist()
    fig = glyph_figure(report, payload, center=native_pt)
    try:
        header = fig.axes[0].texts[0].get_text()
        assert "custom voxel center" in header
        assert "native (2, 3, 5)" in header
        assert f"nearest-RAS ({canon[0]}, {canon[1]}, {canon[2]})" in header
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="out of bounds"):
        glyph_figure(report, payload, center=(9, 0, 0))
    with pytest.raises(ValueError, match="combined"):
        glyph_figure(report, payload, center=(4, 4, 4), roi="inferior")

    empty_payload = dict(payload)
    empty_payload["fa"] = np.full(shape, 0.05, dtype=np.float32).tobytes()
    empty_fig = glyph_figure(report, empty_payload)
    try:
        text = "\n".join(
            [axis.get_title() for axis in empty_fig.axes]
            + [item.get_text() for axis in empty_fig.axes for item in axis.texts]
        )
        assert "Empty ROI (0 glyphs)" in text
        assert "n=0 glyphs" in text
    finally:
        plt.close(empty_fig)

    dual = build_figures(report, glyphs=payload, glyph_roi="both")
    assert {"glyphs", "glyphs_inferior"} <= set(dual)
    html = render_html(report, glyphs=payload, glyph_roi="both")
    assert 'alt="tensor glyph orientation"' in html
    assert 'alt="tensor glyph orientation (inferior ROI)"' in html


def test_glyph_cardinal_projections_and_orientation_labels() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import glyph_figure

    report = Report.from_dict(sample_report())
    payload = sample_glyphs()
    shape = payload["shape"]
    v1 = np.zeros((*shape, 3), dtype=np.float32)
    v1[..., 0] = 1.0  # pure R-L axis in LAS
    payload["v1"] = v1.tobytes()

    fig = glyph_figure(report, payload, center=(4, 4, 4))
    try:
        panel_axes = fig.axes[2:]
        expected_labels = [
            {"P", "A", "I", "S"},
            {"L", "R", "I", "S"},
            {"L", "R", "P", "A"},
        ]
        for row, labels in enumerate(expected_labels):
            ax = panel_axes[row * 3]
            texts = {item.get_text() for item in ax.texts}
            assert labels <= texts
        # Pure R-L vector is through-plane in Sagittal and horizontal in Coronal/Axial.
        sag_col0 = panel_axes[0]
        cor_col0 = panel_axes[3]
        ax_col0 = panel_axes[6]
        assert sum(len(lc.get_segments()) for lc in sag_col0.collections) == 0
        for col in (cor_col0, ax_col0):
            segs = col.collections[0].get_segments()
            assert len(segs) > 0
            for seg in segs:
                dx = abs(seg[1][0] - seg[0][0])
                dy = abs(seg[1][1] - seg[0][1])
                assert dx > 2.5 and dy < 1e-6
    finally:
        plt.close(fig)


def test_glyph_fa_proxy_uses_sqrt_otsu_display_foreground() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from gradlint.report.glyphs import (
        glyph_figure,
        otsu_threshold,
        sqrt_otsu_threshold,
    )

    shape = (20, 20, 20)
    s0 = np.zeros(shape, dtype=np.float32)
    fa = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    v1 = np.full((*shape, 3), 1.0 / np.sqrt(3.0), dtype=np.float32)
    # Deep WM (moderate b0=500, high FA) surrounded by bright CSF ventricles (b0=8000).
    s0[3:17, 3:17, 3:17] = 500.0
    fa[4:16, 4:16, 4:16] = 0.65
    s0[8:12, 8:12, 8:12] = 8000.0
    fa[8:12, 8:12, 8:12] = 0.05
    # Linear Otsu cuts above deep WM (500); simulated fa_proxy keeps only a tiny edge.
    assert otsu_threshold(s0) > 500.0
    assert 0.0 < sqrt_otsu_threshold(s0) < 500.0
    mask[7, 7, 7] = 1
    payload = {
        "shape": shape,
        "affine": np.diag([-2.0, 2.0, 2.0, 1.0]).tolist(),
        "voxel_sizes": [2.0, 2.0, 2.0],
        "frame_map": np.eye(3).tolist(),
        "v1": v1.tobytes(),
        "fa": fa.tobytes(),
        "s0": s0.tobytes(),
        "mask": mask.tobytes(),
    }

    def report_with_source(source: str) -> Report:
        data = copy.deepcopy(sample_report())
        data["image"] = {
            "dwi": {"identifier": "dwi.nii.gz", "bytes": 100, "sha256": None},
            "mask": None,
            "mask_source": source,
            "input_format": "fsl",
            "affine_source": "sform",
            "affine_determinant_sign": -1.0,
            "affine": payload["affine"],
            "shape": [*shape, 4],
            "voxel_sizes": [2.0, 2.0, 2.0],
            "spatial_unit": "mm",
            "step_voxels": 2.0,
            "margin_threshold": 0.02,
            "fa_threshold": 0.2 if source == "fa_proxy" else None,
        }
        return Report.from_dict(data)

    proxy_fig = glyph_figure(report_with_source("fa_proxy"), payload)
    supplied_fig = glyph_figure(report_with_source("supplied"), payload)
    try:
        proxy_counts = [
            sum(len(lc.get_segments()) for lc in proxy_fig.axes[2 + r * 3].collections)
            for r in range(3)
        ]
        supplied_counts = [
            sum(
                len(lc.get_segments())
                for lc in supplied_fig.axes[2 + r * 3].collections
            )
            for r in range(3)
        ]
        assert all(c > 40 for c in proxy_counts)
        assert sum(supplied_counts) == 3
        proxy_footer = proxy_fig.axes[1].texts[0].get_text()
        supplied_footer = supplied_fig.axes[1].texts[0].get_text()
        assert "sqrt-Otsu b0 foreground" in proxy_footer
        assert "coherence scored on auto FA-proxy mask" in proxy_footer
        assert "supplied coherence mask" in supplied_footer
    finally:
        plt.close(proxy_fig)
        plt.close(supplied_fig)
