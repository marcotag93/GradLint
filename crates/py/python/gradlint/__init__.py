"""gradlint: gradient-scheme QC and b-vector repair for diffusion MRI."""

from __future__ import annotations

from importlib.metadata import version as _pkg_version

from ._gradlint import version as _core_version
from .api import (
    AuditProfile,
    BidsIssue,
    BidsRun,
    BidsSummary,
    audit,
    audit_bids,
    audit_profiled,
    detect_flip,
    inspect,
    recompute_bval,
)
from .report import Report, load_report, render_html, render_markdown

__version__ = _pkg_version("gradlint")

__all__ = [
    "__version__",
    "core_version",
    "Report",
    "AuditProfile",
    "BidsIssue",
    "BidsRun",
    "BidsSummary",
    "load_report",
    "render_markdown",
    "render_html",
    "inspect",
    "audit",
    "audit_bids",
    "audit_profiled",
    "detect_flip",
    "recompute_bval",
]


def core_version() -> str:
    return _core_version()
