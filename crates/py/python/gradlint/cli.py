"""Command-line interface for the ``gradlint`` Python package.

The single user-facing front-end: a thin wrapper over the native bindings
exposing every subcommand and flag behind the ``gradlint`` command.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
from typing import Any

from . import __version__, _gradlint
from .report.model import Report, figure_slugs

_EXIT = {"PASS": 0, "WARN": 3, "FLAG": 0}

# Pastel xterm-256 verdict palette, shared with the Rust CLI.
_VERDICT_COLOR = {"PASS": 151, "WARN": 222, "FLAG": 210}
_REPAIR_COLOR = 117

_EPILOG = """\
flags (see `gradlint <command> -h` for the per-command list):
  gradients  --bvec FILE  --bval FILE  --grad FILE (MRtrix .b)
  image      --dwi FILE  --mask FILE   [audit/detect-flip]
  scheme     --tolerance F  --b0-threshold F  --shell B  --step VOXELS
             --margin-threshold F  --strict
  output     --report FILE  --figures DIR (HTML report + figure PNGs)
             --glyph-center I,J,K  --glyph-roi {auto,inferior,both} [audit/detect-flip]
  batch      --bids DIR (audit a whole BIDS tree)  --profile (per-stage timing) [audit]
  audit fix  --out-bvec FILE  --out-bval FILE  --out-grad FILE  --provenance FILE
             --dry-run  --apply-repair  --force  --force-repair
  global     --nthreads N  -h/--help  -v/--version

exit codes: 0 PASS/FLAG/repaired-WARN, 3 unrepaired WARN
"""

# Author / contact for `-v`/`--version`. Name mirrors pyproject authors;
# affiliation + institutional email aren't standard package-metadata fields.
_AUTHOR = "Marco Tagliaferri"
_AFFILIATION = "Center for Mind/Brain Sciences (CIMeC), University of Trento, Italy"
_EMAILS = ("marco.tagliaferri@unitn.it", "marco.tagliaferri93@gmail.com")


def _version_text() -> str:
    libdeflate = "on" if "libdeflate" in _gradlint.build_features() else "off"
    emails = "  ".join(f"<{e}>" for e in _EMAILS)
    separator = "=" * 60
    return (
        f"{separator}\n"
        "GradLint\n"
        f"Version: {__version__} (core {_gradlint.version()}, "
        f"libdeflate: {libdeflate})\n"
        f"Author: {_AUTHOR}, PhD\n"
        f"{_AFFILIATION}\n"
        "https://github.com/marcotag93/GradLint\n"
        f"{emails}\n"
        f"{separator}"
    )


@functools.lru_cache(maxsize=1)
def _color_enabled() -> bool:
    if os.environ.get("CLICOLOR_FORCE"):
        return True
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _paint(text: str, code: int) -> str:
    if _color_enabled():
        return f"\x1b[38;5;{code}m{text}\x1b[0m"
    return text


def _add_gradients(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bvec", help="FSL bvec file")
    p.add_argument("--bval", help="FSL bval file")
    p.add_argument("--grad", help="MRtrix .b table, instead of --bvec/--bval")


def _add_scheme_opts(
    p: argparse.ArgumentParser, *, step: bool = True, norm_tol: bool = True
) -> None:
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="relative b-value tolerance for shell clustering (default 0.05)",
    )
    p.add_argument(
        "--b0-threshold",
        type=float,
        default=50.0,
        help="b-values at or below this are treated as b0 (default 50)",
    )
    p.add_argument(
        "--shell",
        type=float,
        default=None,
        help="working-shell b-value for flip detection (auto if omitted)",
    )
    # --step only affects flip detection, which needs an image; omit it for inspect.
    if step:
        p.add_argument(
            "--step",
            type=float,
            default=None,
            help="coherence step in voxels (default scales ~4 mm with voxel size)",
        )
        p.add_argument(
            "--margin-threshold",
            type=float,
            default=0.02,
            help="relative margin for a FLAG decision (default 0.02 = 2%%)",
        )
    # --norm-tolerance drives the amplitude-encoded bvec check; detect-flip skips it.
    if norm_tol:
        p.add_argument(
            "--norm-tolerance",
            type=float,
            default=0.05,
            help="unit-norm tolerance for amplitude-encoded bvec check (default 0.05)",
        )
    p.add_argument("--report", help="write the canonical report.json here")
    p.add_argument(
        "--figures",
        metavar="DIR",
        help="write a self-contained HTML report and the figure PNGs to this directory",
    )


def _add_glyph_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--glyph-center",
        metavar="I,J,K",
        default=None,
        help="explicit 0-based native NIfTI voxel center i,j,k for glyph ROI "
        "(requires --figures and --dwi)",
    )
    p.add_argument(
        "--glyph-roi",
        choices=("auto", "inferior", "both"),
        default=None,
        help="glyph ROI mode: auto (default, central/supratentorial WM density), "
        "inferior, or both (requires --figures and --dwi)",
    )


def _parse_glyph_center(raw: str) -> tuple[int, int, int]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(
            f"invalid --glyph-center {raw!r}: "
            "expected three non-negative integers i,j,k"
        )
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(
                f"invalid --glyph-center {raw!r}: "
                "expected three non-negative integers i,j,k"
            ) from exc
        if value < 0:
            raise ValueError(
                f"invalid --glyph-center {raw!r}: "
                "expected three non-negative integers i,j,k"
            )
        values.append(value)
    return (values[0], values[1], values[2])


def _add_strict(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--strict",
        action="store_true",
        help="promote severe scheme-quality issues to WARN (notes emitted regardless)",
    )


def _add_repair_opts(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-bvec", help="corrected bvec output")
    parser.add_argument("--out-bval", help="corrected bval output")
    parser.add_argument("--out-grad", help="also write a corrected MRtrix .b table")
    parser.add_argument("--provenance", help="write a provenance log here")
    parser.add_argument(
        "--dry-run", action="store_true", help="compute the repair but write nothing"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow existing output files to be overwritten (keeps .bak backups)",
    )
    parser.add_argument(
        "--apply-repair",
        action="store_true",
        help="authorize writing after verifying volume-to-gradient pairing; "
        "without this option nonidentity corrections are withheld (exit 3)",
    )
    parser.add_argument(
        "--force-repair",
        action="store_true",
        help="apply the correction on a WARN (thin-margin) decision too "
        "(requires --apply-repair; verdict stays WARN)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gradlint",
        description="Gradient-scheme QC and b-vector flip detection for diffusion MRI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
        allow_abbrev=False,
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=_version_text(),
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_inspect = sub.add_parser(
        "inspect",
        help="scheme QC only (shells + angular metrics); no image needed",
        allow_abbrev=False,
    )
    _add_gradients(p_inspect)
    _add_scheme_opts(p_inspect, step=False)
    _add_strict(p_inspect)

    p_audit = sub.add_parser(
        "audit", help="scheme QC plus b-vector flip detection", allow_abbrev=False
    )
    _add_gradients(p_audit)
    p_audit.add_argument("--dwi", help="DWI NIfTI (required for flip detection)")
    p_audit.add_argument("--mask", help="white-matter / brain mask NIfTI")
    p_audit.add_argument(
        "--bids",
        metavar="DIR",
        help="audit every *_dwi under a BIDS dataset root and write derivatives",
    )
    p_audit.add_argument(
        "--tsv", action="store_true", help="also write dataset_summary.tsv with --bids"
    )
    p_audit.add_argument(
        "--profile",
        action="store_true",
        help="print a per-stage timing breakdown (decompress/convert/fit/coherence; "
        "requires --dwi)",
    )
    _add_scheme_opts(p_audit)
    _add_glyph_opts(p_audit)
    _add_strict(p_audit)
    _add_repair_opts(p_audit)

    p_flip = sub.add_parser(
        "detect-flip",
        help="flip detection only (requires an image)",
        allow_abbrev=False,
    )
    p_flip.add_argument("--dwi", required=True, help="DWI NIfTI")
    _add_gradients(p_flip)
    p_flip.add_argument("--mask", help="white-matter / brain mask NIfTI")
    _add_scheme_opts(p_flip, norm_tol=False)
    _add_glyph_opts(p_flip)
    p_flip.add_argument(
        "--step-mm",
        type=float,
        metavar="MM",
        help="experimental physical step in mm, mutually exclusive with --step",
    )

    p_recompute = sub.add_parser(
        "recompute-bval",
        help="recover amplitude-encoded b-values into a corrected bval + unit bvec",
        allow_abbrev=False,
    )
    _add_gradients(p_recompute)
    p_recompute.add_argument(
        "--dwi",
        help="DWI NIfTI header for cross-format conversion (header-only)",
    )
    p_recompute.add_argument(
        "--b0-threshold",
        type=float,
        default=50.0,
        help="b-values at or below this are treated as b0 (default 50)",
    )
    p_recompute.add_argument("--out-bvec", help="corrected bvec output")
    p_recompute.add_argument("--out-bval", help="corrected bval output")
    p_recompute.add_argument(
        "--out-grad",
        help="corrected MRtrix .b output (needs --dwi when converting from FSL)",
    )
    p_recompute.add_argument("--provenance", help="write a provenance log here")
    p_recompute.add_argument(
        "--dry-run", action="store_true", help="compute the recovery but write nothing"
    )
    p_recompute.add_argument(
        "--force",
        action="store_true",
        help="overwrite the inputs (keeps .bak backups)",
    )

    for command_parser in (parser, p_inspect, p_audit, p_flip, p_recompute):
        command_parser.add_argument(
            "--nthreads",
            type=int,
            default=None if command_parser is parser else argparse.SUPPRESS,
            metavar="N",
            help="worker threads (positive integer; default: environment/automatic)",
        )
    return parser


def _print_summary(report: Report) -> None:
    status = _paint(report.status, _VERDICT_COLOR.get(report.status, 245))
    print(f"status: {status}")
    if report.shells is not None:
        dwi = sum(s.count for s in report.shells.shells if not s.is_b0)
        print(
            f"scheme: {len(report.shells.shells)} shells, "
            f"{report.shells.b0.count} b0 + {dwi} DWI volumes"
        )
    if report.flip is not None:
        f = report.flip
        verdict = _paint(f.decision, _VERDICT_COLOR.get(f.decision, 245))
        print(
            f"flip: {verdict} — best {f.best.label} "
            f"(margin {f.relative_margin * 100:.2f}%, "
            f"threshold {f.margin_threshold * 100:g}%, {f.n_wm_voxels} mask voxels)"
        )
    else:
        print("Scheme only. Gradient orientation was not tested.")
    if report.repair is not None:
        out = ", ".join(report.repair.outputs) or "(dry-run, not written)"
        print(f"repair: {_paint(report.repair.label, _REPAIR_COLOR)} -> {out}")
    if report.angular:
        for shell in report.angular.shells:
            if detail := shell.angular_detail:
                print(f"b={shell.nominal_b:g} — {detail}")
    if report.checks:
        labels = (f"{k}={v.label}" for k, v in report.checks.items())
        print("checks: " + ", ".join(labels))
    for note in report.notes:
        print(f"note: {note}")


def _write_figures(
    report: Report,
    out_dir: str,
    glyphs: dict[str, Any] | None = None,
    *,
    glyph_center: tuple[int, int, int] | None = None,
    glyph_roi: str = "auto",
) -> None:
    # Lazy import: matplotlib/jinja2 load only when --figures is used.
    from pathlib import Path

    dest = Path(out_dir)
    written: list[str] = []
    try:
        from .report.figures import build_figures, save_figure_data
        from .report.html import render_html

        figures = build_figures(
            report,
            glyphs=glyphs,
            glyph_center=glyph_center,
            glyph_roi=glyph_roi,
        )
        html = render_html(report, figure_data=figures)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "report.html").write_text(html, encoding="utf-8")
        written.append("report.html")
        for slug, uri in figures.items():
            written.extend(p.name for p in save_figure_data({slug: uri}, dest))
    except Exception as exc:
        expected = ["report.html"]
        slugs = figure_slugs(report, glyphs is not None, glyph_roi=glyph_roi)
        expected.extend(f"{slug}.png" for slug in slugs)
        missing = ", ".join(name for name in expected if name not in written)
        print(
            f"warning: figures {dest}: {exc}; not generated: {missing}", file=sys.stderr
        )
    print(f"figures: {dest} (generated this run: {', '.join(written) or 'none'})")


def _print_profile(profile: dict[str, float]) -> None:
    print(f"threads: {int(profile['threads'])}")
    print("profile (seconds):")
    for stage in ("decompress", "convert", "fit", "coherence", "other", "total"):
        print(f"  {stage:<10} {profile[stage]:8.3f}")


def _emit_bids(summary_json: str) -> int:
    import json

    summary = json.loads(summary_json)
    for entry in summary["results"]:
        status = _paint(entry["status"], _VERDICT_COLOR.get(entry["status"], 245))
        print(f"{entry['name']}: {status}")
    print(f"summary: {summary['summary_path']}")
    if not summary["n_evaluated"]:
        print("error: no evaluable DWI runs", file=sys.stderr)
    elif not summary["complete"]:
        print("warning: incomplete BIDS coverage", file=sys.stderr)
    return int(summary["exit_code"])


def _emit_recovery(summary: dict[str, Any], dry_run: bool) -> None:
    tag = " (dry-run, nothing written)" if dry_run else ""
    print(
        f"recompute-bval{tag}: b_nominal={summary['b_nominal']:.0f}, "
        f"max |g|={summary['max_norm']:.4f}"
    )

    def fmt(shells: list[dict[str, Any]]) -> str:
        return ", ".join(f"b{s['nominal_b']:.0f}×{s['count']}" for s in shells)

    print(f"  shells before: {fmt(summary['before'])}")
    print(f"  shells after:  {fmt(summary['after'])}")
    print(f"  recovered non-b0 b-values: {summary['b_min']:.0f}–{summary['b_max']:.0f}")
    print(f"  newly classified b0: {summary['new_b0_count']}")
    for note in summary["notes"]:
        print(f"  note: {note}")
    for path in summary["outputs"]:
        print(f"  wrote: {path}")


def _run_recompute(args: argparse.Namespace) -> int:
    import json

    try:
        summary = _gradlint.recompute_bval(
            args.out_bvec,
            args.out_bval,
            bvec=args.bvec,
            threads=args.nthreads,
            bval=args.bval,
            grad=args.grad,
            dwi=args.dwi,
            out_grad=args.out_grad,
            provenance=args.provenance,
            b0_threshold=args.b0_threshold,
            dry_run=args.dry_run,
            in_place=args.force,
        )
    except Exception as exc:  # native bindings raise on bad input / IO
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _emit_recovery(json.loads(summary), args.dry_run)
    return 0


def _emit(
    text: str,
    report_path: str | None,
    figures_dir: str | None,
    glyphs: dict[str, Any] | None = None,
    *,
    glyph_center: tuple[int, int, int] | None = None,
    glyph_roi: str = "auto",
) -> int:
    report = Report.from_json(text)
    _print_summary(report)
    if report_path:
        print(f"report: {report_path}")
    if figures_dir:
        _write_figures(
            report,
            figures_dir,
            glyphs,
            glyph_center=glyph_center,
            glyph_roi=glyph_roi,
        )
    return _report_exit_code(report)


def _report_exit_code(report: Report) -> int:
    if report.status == "WARN":
        # Unrepaired WARN halts the pipeline (exit 3); a WARN whose correction
        # was force-applied to disk continues (exit 0)
        applied = report.repair is not None and bool(report.repair.outputs)
        return _EXIT["PASS"] if applied else _EXIT["WARN"]
    return _EXIT.get(report.status, 1)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "audit":
        if args.tsv and args.bids is None:
            print("error: --tsv requires --bids", file=sys.stderr)
            return 1
        if args.bids is not None:
            for name in (
                "bvec",
                "bval",
                "grad",
                "dwi",
                "mask",
                "report",
                "figures",
                "glyph_center",
                "glyph_roi",
            ):
                if getattr(args, name) is not None:
                    flag = name.replace("_", "-")
                    print(f"error: --{flag} conflicts with --bids", file=sys.stderr)
                    return 1
            if not args.bids:
                print("error: --bids requires a directory", file=sys.stderr)
                return 1
        if args.mask is not None and not args.dwi:
            print("error: --mask requires --dwi", file=sys.stderr)
            return 1
        repair_options = (
            args.apply_repair
            or args.force_repair
            or args.dry_run
            or args.force
            or args.out_bvec is not None
            or args.out_bval is not None
            or args.out_grad is not None
            or args.provenance is not None
        )
        if repair_options and (args.bids or args.profile):
            print(
                "error: repair options are not supported with --bids or --profile",
                file=sys.stderr,
            )
            return 1
        if args.bids and args.profile:
            print("error: --profile is not supported with --bids", file=sys.stderr)
            return 1

    glyph_center: tuple[int, int, int] | None = None
    glyph_roi = "auto"
    if args.command in {"audit", "detect-flip"}:
        if args.glyph_center is not None and args.glyph_roi is not None:
            print(
                "error: --glyph-center cannot be combined with --glyph-roi",
                file=sys.stderr,
            )
            return 1
        if args.glyph_center is not None:
            try:
                glyph_center = _parse_glyph_center(args.glyph_center)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
        if args.glyph_center is not None or args.glyph_roi is not None:
            if not args.figures:
                print(
                    "error: --glyph-center/--glyph-roi requires --figures",
                    file=sys.stderr,
                )
                return 1
            if not args.dwi:
                print(
                    "error: --glyph-center/--glyph-roi requires --dwi",
                    file=sys.stderr,
                )
                return 1
        if args.glyph_roi is not None:
            glyph_roi = args.glyph_roi

    glyphs: dict[str, Any] | None = None
    try:
        if args.command == "recompute-bval":
            return _run_recompute(args)
        if args.command == "inspect":
            text = _gradlint.inspect(
                bvec=args.bvec,
                report_path=args.report,
                figures=args.figures,
                threads=args.nthreads,
                bval=args.bval,
                grad=args.grad,
                tolerance=args.tolerance,
                b0_threshold=args.b0_threshold,
                shell=args.shell,
                strict=args.strict,
                norm_tolerance=args.norm_tolerance,
            )
        elif args.command == "audit":
            if args.bids:
                summary = _gradlint.audit_bids(
                    args.bids,
                    tsv=args.tsv,
                    threads=args.nthreads,
                    tolerance=args.tolerance,
                    b0_threshold=args.b0_threshold,
                    shell=args.shell,
                    step=args.step,
                    margin_threshold=args.margin_threshold,
                    strict=args.strict,
                    norm_tolerance=args.norm_tolerance,
                )
                return _emit_bids(summary)
            if args.profile:
                if not args.dwi:
                    print("error: --profile requires --dwi", file=sys.stderr)
                    return 1
                audit_profiled = (
                    _gradlint.audit_profiled_with_glyphs
                    if args.figures
                    else _gradlint.audit_profiled
                )
                result = audit_profiled(
                    args.dwi,
                    bvec=args.bvec,
                    report_path=args.report,
                    figures=args.figures,
                    threads=args.nthreads,
                    bval=args.bval,
                    grad=args.grad,
                    mask=args.mask,
                    tolerance=args.tolerance,
                    b0_threshold=args.b0_threshold,
                    shell=args.shell,
                    step=args.step,
                    margin_threshold=args.margin_threshold,
                    strict=args.strict,
                    norm_tolerance=args.norm_tolerance,
                )
                if args.figures:
                    text, profile, glyphs = result
                else:
                    text, profile = result
                rc = _emit(
                    text,
                    args.report,
                    args.figures,
                    glyphs,
                    glyph_center=glyph_center,
                    glyph_roi=glyph_roi,
                )
                _print_profile(profile)
                return rc
            if args.figures and args.dwi:
                text, glyphs = _gradlint.audit_with_glyphs(
                    args.dwi,
                    bvec=args.bvec,
                    report_path=args.report,
                    figures=args.figures,
                    threads=args.nthreads,
                    bval=args.bval,
                    grad=args.grad,
                    mask=args.mask,
                    tolerance=args.tolerance,
                    b0_threshold=args.b0_threshold,
                    shell=args.shell,
                    step=args.step,
                    margin_threshold=args.margin_threshold,
                    strict=args.strict,
                    norm_tolerance=args.norm_tolerance,
                    apply_repair=args.apply_repair,
                    force_repair=args.force_repair,
                    dry_run=args.dry_run,
                    in_place=args.force,
                    out_bvec=args.out_bvec,
                    out_bval=args.out_bval,
                    out_grad=args.out_grad,
                    provenance=args.provenance,
                )
            else:
                text = _gradlint.audit(
                    bvec=args.bvec,
                    report_path=args.report,
                    figures=args.figures,
                    threads=args.nthreads,
                    bval=args.bval,
                    grad=args.grad,
                    dwi=args.dwi,
                    mask=args.mask,
                    tolerance=args.tolerance,
                    b0_threshold=args.b0_threshold,
                    shell=args.shell,
                    step=args.step,
                    margin_threshold=args.margin_threshold,
                    strict=args.strict,
                    norm_tolerance=args.norm_tolerance,
                    apply_repair=args.apply_repair,
                    force_repair=args.force_repair,
                    dry_run=args.dry_run,
                    in_place=args.force,
                    out_bvec=args.out_bvec,
                    out_bval=args.out_bval,
                    out_grad=args.out_grad,
                    provenance=args.provenance,
                )
        elif args.command == "detect-flip":
            detect_flip = (
                _gradlint.detect_flip_with_glyphs
                if args.figures
                else _gradlint.detect_flip
            )
            result = detect_flip(
                args.dwi,
                bvec=args.bvec,
                report_path=args.report,
                figures=args.figures,
                threads=args.nthreads,
                bval=args.bval,
                grad=args.grad,
                mask=args.mask,
                tolerance=args.tolerance,
                b0_threshold=args.b0_threshold,
                shell=args.shell,
                step=args.step,
                step_mm=args.step_mm,
                margin_threshold=args.margin_threshold,
            )
            if args.figures:
                text, glyphs = result
            else:
                text = result
        return _emit(
            text,
            args.report,
            args.figures,
            glyphs,
            glyph_center=glyph_center,
            glyph_roi=glyph_roi,
        )
    except Exception as exc:  # native bindings raise on bad input / IO
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
