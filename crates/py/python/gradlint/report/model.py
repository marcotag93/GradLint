"""Typed, parse-only view of the canonical ``report.json`` emitted by the core."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Matrix = list[list[float]]
Vec3 = list[float]


@dataclass(frozen=True)
class InputFile:
    path: str
    sha256: str
    bytes: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InputFile:
        return cls(path=d["path"], sha256=d["sha256"], bytes=int(d["bytes"]))


@dataclass(frozen=True)
class ImageFile:
    identifier: str
    bytes: int | None
    sha256: str | None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ImageFile:
        size = d.get("bytes")
        return cls(
            identifier=d["identifier"],
            bytes=None if size is None else int(size),
            sha256=d.get("sha256"),
        )


@dataclass(frozen=True)
class ImageContext:
    dwi: ImageFile
    mask: ImageFile | None
    mask_source: str
    input_format: str
    affine_source: str
    affine_determinant_sign: float
    affine: Matrix
    shape: list[int]
    voxel_sizes: Vec3
    spatial_unit: str
    step_voxels: float | None
    margin_threshold: float
    fa_threshold: float | None
    step_mm: float | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ImageContext:
        fa = d.get("fa_threshold")
        return cls(
            dwi=ImageFile.from_dict(d["dwi"]),
            mask=_opt(d.get("mask"), ImageFile.from_dict),
            mask_source=d["mask_source"],
            input_format=d["input_format"],
            affine_source=d["affine_source"],
            affine_determinant_sign=float(d["affine_determinant_sign"]),
            affine=[[float(c) for c in row] for row in d["affine"]],
            shape=[int(n) for n in d["shape"]],
            voxel_sizes=[float(v) for v in d["voxel_sizes"]],
            spatial_unit=d["spatial_unit"],
            step_voxels=_opt(d.get("step_voxels"), float),
            step_mm=_opt(d.get("step_mm"), float),
            margin_threshold=float(d["margin_threshold"]),
            fa_threshold=None if fa is None else float(fa),
        )


@dataclass(frozen=True)
class SchemeTable:
    directions: list[Vec3]
    bvals: list[float]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SchemeTable:
        return cls(
            directions=[[float(c) for c in v] for v in d["directions"]],
            bvals=[float(b) for b in d["bvals"]],
        )


@dataclass(frozen=True)
class Shell:
    nominal_b: float
    mean_b: float
    min_b: float
    max_b: float
    count: int
    indices: list[int]
    is_b0: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Shell:
        return cls(
            nominal_b=float(d["nominal_b"]),
            mean_b=float(d["mean_b"]),
            min_b=float(d["min_b"]),
            max_b=float(d["max_b"]),
            count=int(d["count"]),
            indices=[int(i) for i in d["indices"]],
            is_b0=bool(d["is_b0"]),
        )


@dataclass(frozen=True)
class B0Summary:
    count: int
    indices: list[int]
    spacings: list[int]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> B0Summary:
        return cls(
            count=int(d["count"]),
            indices=[int(i) for i in d["indices"]],
            spacings=[int(s) for s in d["spacings"]],
        )


@dataclass(frozen=True)
class ShellSummary:
    b0_threshold: float
    tolerance: float
    shells: list[Shell]
    b0: B0Summary
    non_integer_bvals: list[int]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ShellSummary:
        return cls(
            b0_threshold=float(d["b0_threshold"]),
            tolerance=float(d["tolerance"]),
            shells=[Shell.from_dict(s) for s in d["shells"]],
            b0=B0Summary.from_dict(d["b0"]),
            non_integer_bvals=[int(i) for i in d["non_integer_bvals"]],
        )


@dataclass(frozen=True)
class B0Drift:
    indices: list[int]
    mean_signal: list[float]
    slope: float
    relative_drift: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> B0Drift:
        return cls(
            indices=[int(i) for i in d["indices"]],
            mean_signal=[float(s) for s in d["mean_signal"]],
            slope=float(d["slope"]),
            relative_drift=float(d["relative_drift"]),
        )


@dataclass(frozen=True)
class DuplicatePair:
    i: int
    j: int
    angle_deg: float
    antipodal: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DuplicatePair:
        return cls(
            i=int(d["i"]),
            j=int(d["j"]),
            angle_deg=float(d["angle_deg"]),
            antipodal=bool(d["antipodal"]),
        )


@dataclass(frozen=True)
class ShellAngular:
    nominal_b: float
    count: int
    electrostatic_energy: float
    condition_number: float | None
    meets_dti_minimum: bool
    meets_dti_recommended: bool
    meets_csd_minimum: bool
    duplicates: list[DuplicatePair]
    mean_resultant_length: float | None = None
    sampling: str | None = None
    unique_directions: int | None = None
    l_max: int | None = None
    sh_condition_number: float | None = None

    @property
    def angular_detail(self) -> str:
        fields = []
        if self.sampling:
            fields.append(self.sampling)
        if self.mean_resultant_length is not None:
            fields.append(f"R = {self.mean_resultant_length:.3f}")
        if self.unique_directions is not None:
            fields.append(f"{self.unique_directions} unique axes")
        if self.l_max is not None:
            fields.append(f"l_max = {self.l_max}")
        if self.sh_condition_number is not None:
            fields.append(f"SH condition = {self.sh_condition_number:.2f}")
        return ", ".join(fields)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ShellAngular:
        kappa = d.get("condition_number")
        return cls(
            nominal_b=float(d["nominal_b"]),
            count=int(d["count"]),
            electrostatic_energy=float(d["electrostatic_energy"]),
            condition_number=None if kappa is None else float(kappa),
            meets_dti_minimum=bool(d["meets_dti_minimum"]),
            meets_dti_recommended=bool(d["meets_dti_recommended"]),
            meets_csd_minimum=bool(d["meets_csd_minimum"]),
            duplicates=[DuplicatePair.from_dict(p) for p in d["duplicates"]],
            mean_resultant_length=_opt(d.get("mean_resultant_length"), float),
            sampling=d.get("sampling"),
            unique_directions=_opt(d.get("unique_directions"), int),
            l_max=_opt(d.get("l_max"), int),
            sh_condition_number=_opt(d.get("sh_condition_number"), float),
        )


@dataclass(frozen=True)
class AngularSummary:
    duplicate_angle_deg: float
    shells: list[ShellAngular]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AngularSummary:
        return cls(
            duplicate_angle_deg=float(d["duplicate_angle_deg"]),
            shells=[ShellAngular.from_dict(s) for s in d["shells"]],
        )


@dataclass(frozen=True)
class CandidateScore:
    label: str
    matrix: Matrix
    is_identity: bool
    coherence: float
    n_samples: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateScore:
        return cls(
            label=d["label"],
            matrix=[[float(c) for c in row] for row in d["matrix"]],
            is_identity=bool(d["is_identity"]),
            coherence=float(d["coherence"]),
            n_samples=int(d["n_samples"]),
        )


@dataclass(frozen=True)
class FlipResult:
    working_b: float
    n_wm_voxels: int
    ranking: list[CandidateScore]
    best: CandidateScore
    runner_up: CandidateScore
    identity_coherence: float
    margin: float
    relative_margin: float
    decision: str
    recommended_transform: Matrix | None
    recommended_label: str | None
    mask_mean_fa: float = 0.0
    margin_threshold: float = 0.02
    n_usable: int | None = None
    n_nonfinite: int = 0
    inconclusive: bool = False
    handedness_conflict: bool = False
    amplitude_blocked: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FlipResult:
        transform = d.get("recommended_transform")
        evidence = d.get("evidence", {})
        return cls(
            working_b=float(d["working_b"]),
            n_usable=evidence.get("n_usable"),
            n_nonfinite=evidence.get("n_nonfinite", 0),
            handedness_conflict=evidence.get("handedness_conflict", False),
            inconclusive=evidence.get("inconclusive", False),
            amplitude_blocked=evidence.get("amplitude_blocked", False),
            n_wm_voxels=int(d["n_wm_voxels"]),
            mask_mean_fa=float(d.get("mask_mean_fa", 0.0)),
            margin_threshold=float(d.get("margin_threshold", 0.02)),
            ranking=[CandidateScore.from_dict(c) for c in d["ranking"]],
            best=CandidateScore.from_dict(d["best"]),
            runner_up=CandidateScore.from_dict(d["runner_up"]),
            identity_coherence=float(d["identity_coherence"]),
            margin=float(d["margin"]),
            relative_margin=float(d["relative_margin"]),
            decision=d["decision"],
            recommended_transform=(
                None
                if transform is None
                else [[float(c) for c in row] for row in transform]
            ),
            recommended_label=d.get("recommended_label"),
        )


@dataclass(frozen=True)
class RepairInfo:
    matrix: Matrix
    label: str
    outputs: list[str]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RepairInfo:
        return cls(
            matrix=[[float(c) for c in row] for row in d["matrix"]],
            label=d["label"],
            outputs=list(d["outputs"]),
        )


@dataclass(frozen=True)
class NormStats:
    non_b0_count: int
    non_unit_count: int
    non_unit_fraction: float
    norm_min: float
    norm_max: float
    norm_mean: float
    tolerance: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NormStats:
        return cls(
            non_b0_count=int(d["non_b0_count"]),
            non_unit_count=int(d["non_unit_count"]),
            non_unit_fraction=float(d["non_unit_fraction"]),
            norm_min=float(d["norm_min"]),
            norm_max=float(d["norm_max"]),
            norm_mean=float(d["norm_mean"]),
            tolerance=float(d["tolerance"]),
        )


@dataclass(frozen=True)
class Check:
    state: str
    outcome: str | None = None

    @property
    def label(self) -> str:
        return self.outcome or self.state


@dataclass(frozen=True)
class BidsSources:
    bvec: str
    bval: str
    json: list[str]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BidsSources:
        return cls(
            bvec=str(d["bvec"]),
            bval=str(d["bval"]),
            json=[str(p) for p in d.get("json", [])],
        )


@dataclass(frozen=True)
class SignalFinding:
    code: str
    indices: list[int]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SignalFinding:
        return cls(
            code=str(d["code"]),
            indices=[int(i) for i in d.get("indices", [])],
        )


@dataclass(frozen=True)
class SignalSummary:
    foreground_samples: int
    volume_medians: list[float | None]
    shell_medians: list[float | None]
    findings: list[SignalFinding]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignalSummary:
        return cls(
            foreground_samples=int(data["foreground_samples"]),
            volume_medians=[
                None if v is None else float(v) for v in data["volume_medians"]
            ],
            shell_medians=[
                None if v is None else float(v) for v in data["shell_medians"]
            ],
            findings=[
                SignalFinding.from_dict(item) for item in data.get("findings", [])
            ],
        )


@dataclass(frozen=True)
class Report:
    schema_version: int
    tool: str
    tool_version: str
    timestamp: str
    status: str
    scheme: SchemeTable
    inputs: list[InputFile] = field(default_factory=list)
    shells: ShellSummary | None = None
    b0_drift: B0Drift | None = None
    angular: AngularSummary | None = None
    flip: FlipResult | None = None
    repair: RepairInfo | None = None
    norm_stats: NormStats | None = None
    notes: list[str] = field(default_factory=list)
    image: ImageContext | None = None
    checks: dict[str, Check] | None = None
    signal_bvalue: SignalSummary | None = None
    bids: BidsSources | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Report:
        return cls(
            schema_version=int(d["schema_version"]),
            tool=d["tool"],
            tool_version=d["tool_version"],
            timestamp=d["timestamp"],
            status=d["status"],
            scheme=SchemeTable.from_dict(d["scheme"]),
            image=_opt(d.get("image"), ImageContext.from_dict),
            signal_bvalue=_opt(d.get("signal_bvalue"), SignalSummary.from_dict),
            bids=_opt(d.get("bids"), BidsSources.from_dict),
            checks=_opt(
                d.get("checks"),
                lambda checks: {
                    name: Check(item["state"], item.get("outcome"))
                    for name, item in checks.items()
                    if isinstance(item, dict) and "state" in item
                },
            ),
            inputs=[InputFile.from_dict(i) for i in d.get("inputs", [])],
            shells=_opt(d.get("shells"), ShellSummary.from_dict),
            b0_drift=_opt(d.get("b0_drift"), B0Drift.from_dict),
            angular=_opt(d.get("angular"), AngularSummary.from_dict),
            flip=_opt(d.get("flip"), FlipResult.from_dict),
            repair=_opt(d.get("repair"), RepairInfo.from_dict),
            norm_stats=_opt(d.get("norm_stats"), NormStats.from_dict),
            notes=list(d.get("notes", [])),
        )

    @classmethod
    def from_json(cls, text: str) -> Report:
        return cls.from_dict(json.loads(text))


def figure_slugs(
    report: Report, with_glyphs: bool, *, glyph_roi: str = "auto"
) -> list[str]:
    slugs: list[str] = []
    if report.shells is not None:
        slugs.append("shells")
    if report.scheme.directions:
        slugs.append("sphere")
    if report.b0_drift and len(report.b0_drift.indices) > 1:
        slugs.append("drift")
    if report.flip:
        if report.flip.ranking:
            slugs.append("coherence")
        slugs.append("margin")
        if with_glyphs:
            slugs.append("glyphs")
            if glyph_roi == "both":
                slugs.append("glyphs_inferior")
    return slugs


@dataclass(frozen=True)
class CorrectionPresentation:
    kind: str
    glyph_title: str
    summary: str


def correction_presentation(report: Report) -> CorrectionPresentation | None:
    if report.flip is None:
        return None

    decision = report.flip.decision
    repair = report.repair
    if decision == "PASS":
        summary = "PASS — no signed axis permutation error detected."
        if report.status == "WARN":
            summary = (
                "WARN — scheme QC warning. No signed axis permutation error detected."
            )
        return CorrectionPresentation(
            kind="unchanged",
            glyph_title="CURRENT TABLE — no correction applied",
            summary=summary,
        )
    if report.flip.inconclusive:
        return CorrectionPresentation(
            kind="withheld",
            glyph_title="INCONCLUSIVE — repair disabled",
            summary="WARN — zero coherence or tied conventions. Repair disabled.",
        )
    if report.flip.handedness_conflict and (repair is None or not repair.outputs):
        return CorrectionPresentation(
            kind="withheld",
            glyph_title="BEST CANDIDATE PREVIEW — repair disabled",
            summary="Repair disabled because sform and qform disagree on handedness.",
        )
    if report.flip.amplitude_blocked and (repair is None or not repair.outputs):
        return CorrectionPresentation(
            kind="withheld",
            glyph_title="BEST CANDIDATE PREVIEW — repair withheld (non-unit norms)",
            summary=(
                "WARN — repair withheld because non-unit gradient norms suggest "
                "amplitude encoding; resolve b-values before applying orientation "
                "repairs."
            ),
        )
    if repair is not None and not repair.outputs:
        return CorrectionPresentation(
            kind="dry_run",
            glyph_title="PROPOSED CORRECTION — dry run, not written",
            summary=(
                f"{decision} — proposed correction computed in dry-run mode; "
                "no files written."
            ),
        )
    if repair is not None and decision == "WARN":
        return CorrectionPresentation(
            kind="force_applied",
            glyph_title="CORRECTED TABLE — force-applied",
            summary=(
                "WARN — correction applied explicitly with --force-repair; "
                "verdict remains WARN."
            ),
        )
    if repair is not None:
        return CorrectionPresentation(
            kind="applied",
            glyph_title="CORRECTED TABLE — applied",
            summary="FLAG — correction applied.",
        )
    if decision == "FLAG" and report.status == "WARN":
        return CorrectionPresentation(
            kind="withheld",
            glyph_title="BEST CANDIDATE PREVIEW — not applied",
            summary=(
                "WARN — correction withheld; --apply-repair is required after "
                "verifying volume-to-gradient pairing."
            ),
        )
    if decision == "WARN":
        return CorrectionPresentation(
            kind="withheld",
            glyph_title="BEST CANDIDATE PREVIEW — not applied",
            summary=(
                "WARN — correction withheld because confidence is below the threshold."
            ),
        )
    return CorrectionPresentation(
        kind="recommended",
        glyph_title="BEST CANDIDATE PREVIEW — not applied",
        summary="FLAG — correction recommended but not applied.",
    )


def load_report(path: str | Path) -> Report:
    """Load and parse a canonical ``report.json`` from disk."""
    return Report.from_json(Path(path).read_text(encoding="utf-8"))


def _opt(value: Any, parse: Any) -> Any:
    return None if value is None else parse(value)
