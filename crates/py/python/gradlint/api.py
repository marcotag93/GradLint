"""Typed Python API over the native bindings.

Each function runs a Rust core pipeline and returns a parsed :class:`Report`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import _gradlint
from .report.model import Report


def inspect(
    bvec: str | None = None,
    bval: str | None = None,
    *,
    grad: str | None = None,
    tolerance: float = 0.05,
    b0_threshold: float = 50.0,
    shell: float | None = None,
    strict: bool = False,
    norm_tolerance: float = 0.05,
    threads: int | None = None,
    report_path: str | None = None,
) -> Report:
    """Scheme-only QC (shells + angular metrics); no image required."""
    return Report.from_json(
        _gradlint.inspect(
            bvec=bvec,
            bval=bval,
            grad=grad,
            tolerance=tolerance,
            b0_threshold=b0_threshold,
            shell=shell,
            strict=strict,
            norm_tolerance=norm_tolerance,
            threads=threads,
            report_path=report_path,
        )
    )


def audit(
    bvec: str | None = None,
    bval: str | None = None,
    *,
    grad: str | None = None,
    dwi: str | None = None,
    mask: str | None = None,
    tolerance: float = 0.05,
    b0_threshold: float = 50.0,
    shell: float | None = None,
    step: float | None = None,
    margin_threshold: float = 0.02,
    strict: bool = False,
    norm_tolerance: float = 0.05,
    threads: int | None = None,
    apply_repair: bool = False,
    force_repair: bool = False,
    dry_run: bool = False,
    in_place: bool = False,
    out_bvec: str | None = None,
    out_bval: str | None = None,
    out_grad: str | None = None,
    provenance: str | None = None,
    report_path: str | None = None,
) -> Report:
    """Audit, withholding nonidentity corrections unless explicitly authorized."""
    return Report.from_json(
        _gradlint.audit(
            bvec=bvec,
            bval=bval,
            grad=grad,
            dwi=dwi,
            mask=mask,
            tolerance=tolerance,
            b0_threshold=b0_threshold,
            shell=shell,
            step=step,
            margin_threshold=margin_threshold,
            strict=strict,
            norm_tolerance=norm_tolerance,
            threads=threads,
            report_path=report_path,
            apply_repair=apply_repair,
            force_repair=force_repair,
            dry_run=dry_run,
            in_place=in_place,
            out_bvec=out_bvec,
            out_bval=out_bval,
            out_grad=out_grad,
            provenance=provenance,
        )
    )


def detect_flip(
    dwi: str,
    bvec: str | None = None,
    bval: str | None = None,
    *,
    grad: str | None = None,
    mask: str | None = None,
    tolerance: float = 0.05,
    b0_threshold: float = 50.0,
    shell: float | None = None,
    step: float | None = None,
    step_mm: float | None = None,
    margin_threshold: float = 0.02,
    threads: int | None = None,
    report_path: str | None = None,
) -> Report:
    """Flip detection only (requires an image): a lean scheme + flip report."""
    return Report.from_json(
        _gradlint.detect_flip(
            dwi,
            bvec=bvec,
            bval=bval,
            grad=grad,
            mask=mask,
            tolerance=tolerance,
            b0_threshold=b0_threshold,
            shell=shell,
            step=step,
            step_mm=step_mm,
            margin_threshold=margin_threshold,
            threads=threads,
            report_path=report_path,
        )
    )


def recompute_bval(
    out_bvec: str | None = None,
    out_bval: str | None = None,
    bvec: str | None = None,
    bval: str | None = None,
    *,
    grad: str | None = None,
    dwi: str | None = None,
    out_grad: str | None = None,
    provenance: str | None = None,
    b0_threshold: float = 50.0,
    dry_run: bool = False,
    in_place: bool = False,
    threads: int | None = None,
) -> dict[str, Any]:
    """Opt-in b-value recovery from amplitude-encoded bvecs (never run from audit)."""
    return json.loads(
        _gradlint.recompute_bval(
            out_bvec,
            out_bval,
            bvec=bvec,
            bval=bval,
            grad=grad,
            dwi=dwi,
            out_grad=out_grad,
            provenance=provenance,
            b0_threshold=b0_threshold,
            dry_run=dry_run,
            in_place=in_place,
            threads=threads,
        )
    )


@dataclass(frozen=True)
class AuditProfile:
    threads: int
    decompress: float
    convert: float
    fit: float
    coherence: float
    other: float
    total: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuditProfile:
        return cls(
            threads=int(d["threads"]),
            decompress=float(d["decompress"]),
            convert=float(d["convert"]),
            fit=float(d["fit"]),
            coherence=float(d["coherence"]),
            other=float(d["other"]),
            total=float(d["total"]),
        )


def audit_profiled(
    dwi: str,
    bvec: str | None = None,
    bval: str | None = None,
    *,
    grad: str | None = None,
    mask: str | None = None,
    tolerance: float = 0.05,
    b0_threshold: float = 50.0,
    shell: float | None = None,
    step: float | None = None,
    margin_threshold: float = 0.02,
    strict: bool = False,
    norm_tolerance: float = 0.05,
    threads: int | None = None,
    report_path: str | None = None,
) -> tuple[Report, AuditProfile]:
    """Return the audit and its native stage timings in seconds."""
    text, profile = _gradlint.audit_profiled(
        dwi,
        bvec=bvec,
        bval=bval,
        grad=grad,
        mask=mask,
        tolerance=tolerance,
        b0_threshold=b0_threshold,
        shell=shell,
        step=step,
        margin_threshold=margin_threshold,
        strict=strict,
        norm_tolerance=norm_tolerance,
        threads=threads,
        report_path=report_path,
    )
    return Report.from_json(text), AuditProfile.from_dict(profile)


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class BidsRun:
    name: str
    dwi: str
    status: str
    path: str
    report: str
    timestamp: str
    flip_decision: str | None
    best_label: str | None
    relative_margin: float | None
    working_b: float | None
    mask_source: str | None
    mask_mean_fa: float | None
    b0_relative_drift: float | None
    non_unit_fraction: float | None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BidsRun:
        return cls(
            name=str(d["name"]),
            dwi=str(d["dwi"]),
            status=str(d["status"]),
            path=str(d["path"]),
            report=str(d["report"]),
            timestamp=str(d["timestamp"]),
            flip_decision=d.get("flip_decision"),
            best_label=d.get("best_label"),
            relative_margin=_opt_float(d.get("relative_margin")),
            working_b=_opt_float(d.get("working_b")),
            mask_source=d.get("mask_source"),
            mask_mean_fa=_opt_float(d.get("mask_mean_fa")),
            b0_relative_drift=_opt_float(d.get("b0_relative_drift")),
            non_unit_fraction=_opt_float(d.get("non_unit_fraction")),
        )


@dataclass(frozen=True)
class BidsIssue:
    path: str
    reason: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BidsIssue:
        return cls(path=str(d["path"]), reason=str(d["reason"]))


@dataclass(frozen=True)
class BidsSummary:
    run_id: str
    complete: bool
    exit_code: int
    n_detected: int
    n_evaluated: int
    n_skipped: int
    n_failed: int
    skipped: list[BidsIssue]
    failed: list[BidsIssue]
    tool: str
    bids_root: str
    n_datasets: int
    status: str | None
    results: list[BidsRun]
    summary_path: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BidsSummary:
        return cls(
            run_id=str(d["run_id"]),
            complete=bool(d["complete"]),
            exit_code=int(d["exit_code"]),
            n_detected=int(d["n_detected"]),
            n_evaluated=int(d["n_evaluated"]),
            n_skipped=int(d["n_skipped"]),
            n_failed=int(d["n_failed"]),
            skipped=[BidsIssue.from_dict(item) for item in d.get("skipped", [])],
            failed=[BidsIssue.from_dict(item) for item in d.get("failed", [])],
            tool=str(d["tool"]),
            bids_root=str(d["bids_root"]),
            n_datasets=int(d["n_datasets"]),
            status=d.get("status"),
            results=[BidsRun.from_dict(item) for item in d.get("results", [])],
            summary_path=str(d["summary_path"]),
        )


def audit_bids(
    root: str,
    *,
    tolerance: float = 0.05,
    b0_threshold: float = 50.0,
    shell: float | None = None,
    step: float | None = None,
    margin_threshold: float = 0.02,
    strict: bool = False,
    norm_tolerance: float = 0.05,
    threads: int | None = None,
    tsv: bool = False,
) -> BidsSummary:
    """Audit a BIDS tree and write reports without applying repairs."""
    result = json.loads(
        _gradlint.audit_bids(
            root,
            tolerance=tolerance,
            b0_threshold=b0_threshold,
            shell=shell,
            step=step,
            margin_threshold=margin_threshold,
            strict=strict,
            norm_tolerance=norm_tolerance,
            threads=threads,
            tsv=tsv,
        )
    )
    return BidsSummary.from_dict(result)
