from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .model import Report, correction_presentation

RADIUS_MM = 28.0
STRIDE_MM = 2.5
GLYPH_LENGTH_MM = 3.2
FA_THRESHOLD = 0.2
SPARSE_GLYPH_THRESHOLD = 15
OBLIQUE_NOTE_DEG = 0.5
LAYOUT_GAP = 0.08
TITLE_GAP = 0.07
ROW_GAP = 0.12
TITLE_HEIGHT = 0.24
FOOTER_GAP = 0.05
FOOTER_HEIGHT = 0.15


@dataclass(frozen=True)
class OrientationInfo:
    axes: tuple[int, int, int]
    signs: tuple[int, int, int]
    native_code: str
    ras_mapping: str
    obliquity_deg: float


def glyph_figure(
    report: Report,
    payload: dict[str, Any],
    *,
    center: Sequence[int] | None = None,
    roi: str = "auto",
) -> Figure:
    if report.flip is None:
        raise ValueError("glyph rendering requires a flip result")
    if roi not in {"auto", "inferior"}:
        raise ValueError(f"invalid glyph roi {roi!r}: expected 'auto' or 'inferior'")
    if center is not None and roi != "auto":
        raise ValueError("explicit glyph center cannot be combined with roi")

    shape = tuple(int(value) for value in payload["shape"])
    affine = np.asarray(payload["affine"], dtype=float)
    voxel_sizes = np.asarray(payload["voxel_sizes"], dtype=float)
    frame_map = np.asarray(payload["frame_map"], dtype=float)
    v1 = np.frombuffer(payload["v1"], dtype=np.float32).reshape((*shape, 3))
    fa = np.frombuffer(payload["fa"], dtype=np.float32).reshape(shape)
    s0 = np.frombuffer(payload["s0"], dtype=np.float32).reshape(shape)
    mask = np.frombuffer(payload["mask"], dtype=np.uint8).reshape(shape).astype(bool)

    orientation = orientation_summary(affine)
    axes, signs = orientation.axes, orientation.signs
    canonical_voxels = voxel_sizes[list(axes)]
    background = canonical_scalar(s0, axes, signs)
    canonical_fa = canonical_scalar(fa, axes, signs)
    canonical_mask = canonical_scalar(mask, axes, signs)
    use_display_fg = report.image is not None and report.image.mask_source == "fa_proxy"
    if use_display_fg:
        display_support = canonical_mask | (
            np.isfinite(background)
            & (background > 0.0)
            & (background >= sqrt_otsu_threshold(s0))
        )
    else:
        display_support = canonical_mask
    wm = display_support & np.isfinite(canonical_fa) & (canonical_fa >= FA_THRESHOLD)

    if center is not None:
        native_center = validate_glyph_center(center, shape)
        canonical_center = native_to_canonical(native_center, shape, axes, signs)
        roi_label = "custom voxel center"
    else:
        selected = wm_density_center(wm, canonical_voxels, roi=roi)
        if selected is not None:
            canonical_center = selected
            roi_label = (
                "auto WM density (central/supratentorial)"
                if roi == "auto"
                else "auto WM density (inferior)"
            )
        else:
            foreground = background >= otsu_threshold(s0)
            canonical_center = fallback_center(foreground, background.shape)
            roi_label = "fallback center (empty WM display mask)"
        native_center = canonical_to_native(
            canonical_center, background.shape, axes, signs
        )

    crop, crop_center = crop_bounds(
        canonical_center, canonical_voxels, background.shape
    )
    glyph_mask = wm[crop]
    current = canonical_vectors(v1, frame_map, axes, signs, crop)
    best_map = frame_map @ np.asarray(report.flip.best.matrix, dtype=float)
    best = canonical_vectors(v1, best_map, axes, signs, crop)
    return render_figure(
        report,
        background,
        crop,
        current,
        best,
        glyph_mask,
        canonical_center,
        native_center,
        crop_center,
        canonical_voxels,
        orientation,
        roi_label,
        use_display_fg=use_display_fg,
    )


def orientation_summary(affine: np.ndarray) -> OrientationInfo:
    spatial = affine[:3, :3]
    norms = np.linalg.norm(spatial, axis=0)
    rotation = spatial / norms
    axes, signs = canonical_orientation(affine)
    pos = ("R", "A", "S")
    neg = ("L", "P", "I")
    native_letters: list[str] = []
    for native_axis in range(3):
        world_axis = axes.index(native_axis)
        native_letters.append(
            pos[world_axis] if signs[world_axis] > 0 else neg[world_axis]
        )
    native_names = ("i", "j", "k")
    ras_terms = [
        f"{'+' if signs[w] > 0 else '-'}{native_names[axes[w]]}" for w in range(3)
    ]
    min_cos = min(abs(float(rotation[w, axes[w]])) for w in range(3))
    obliquity = float(np.degrees(np.arccos(np.clip(min_cos, 0.0, 1.0))))
    if obliquity < 1e-6:
        obliquity = 0.0
    return OrientationInfo(
        axes=(axes[0], axes[1], axes[2]),
        signs=(signs[0], signs[1], signs[2]),
        native_code="".join(native_letters),
        ras_mapping=f"({', '.join(ras_terms)})",
        obliquity_deg=obliquity,
    )


def validate_glyph_center(
    center: Sequence[int], shape: tuple[int, ...]
) -> tuple[int, int, int]:
    if len(center) != 3:
        raise ValueError(
            f"glyph center must contain 3 integer voxel indices, got {len(center)}"
        )
    parsed: list[int] = []
    for axis, (raw, limit) in enumerate(zip(center, shape, strict=True)):
        if isinstance(raw, bool) or not isinstance(raw, int | np.integer):
            raise ValueError(
                f"glyph center axis {axis} must be an integer, got {raw!r}"
            )
        value = int(raw)
        if value < 0 or value >= limit:
            raise ValueError(
                f"glyph center {tuple(int(v) for v in center)} out of bounds for "
                f"volume shape {shape}"
            )
        parsed.append(value)
    return (parsed[0], parsed[1], parsed[2])


def native_to_canonical(
    native: tuple[int, int, int],
    native_shape: tuple[int, ...],
    axes: tuple[int, ...],
    signs: tuple[int, ...],
) -> np.ndarray:
    coords = [
        native[axes[w]] if signs[w] > 0 else native_shape[axes[w]] - 1 - native[axes[w]]
        for w in range(3)
    ]
    return np.asarray(coords, dtype=int)


def canonical_to_native(
    canonical: np.ndarray,
    canonical_shape: tuple[int, ...],
    axes: tuple[int, ...],
    signs: tuple[int, ...],
) -> tuple[int, int, int]:
    native = [0, 0, 0]
    for w in range(3):
        val = int(canonical[w])
        native[axes[w]] = val if signs[w] > 0 else canonical_shape[w] - 1 - val
    return (native[0], native[1], native[2])


def _window_sum_1d(values: np.ndarray, radius: int, axis: int) -> np.ndarray:
    if axis == 1:
        rows, cols = values.shape
        cs = np.zeros((rows, cols + 1), dtype=np.int32)
        np.cumsum(values, axis=1, out=cs[:, 1:])
        idx = np.arange(cols)
        lo = np.maximum(0, idx - radius)
        hi = np.minimum(cols, idx + radius + 1)
        return cs[:, hi] - cs[:, lo]
    rows, cols = values.shape
    cs = np.zeros((rows + 1, cols), dtype=np.int32)
    np.cumsum(values, axis=0, out=cs[1:, :])
    idx = np.arange(rows)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(rows, idx + radius + 1)
    return cs[hi, :] - cs[lo, :]


def wm_density_center(
    wm: np.ndarray, voxel_sizes: np.ndarray, *, roi: str = "auto"
) -> np.ndarray | None:
    s_counts = wm.sum(axis=(0, 1), dtype=np.int64)
    total = int(s_counts.sum())
    if total == 0:
        return None
    n_r, n_a, n_s = wm.shape
    cdf = np.cumsum(s_counts) / float(total)
    s_p05 = min(n_s - 1, int(np.searchsorted(cdf, 0.05)))
    s_p95 = max(s_p05, min(n_s - 1, int(np.searchsorted(cdf, 0.95))))
    s_span = s_p95 - s_p05
    if roi == "auto":
        band_lo = int(math.floor(s_p05 + 0.45 * s_span))
        band_hi = int(math.ceil(s_p05 + 0.75 * s_span))
    else:
        band_lo = int(math.floor(s_p05 + 0.10 * s_span))
        band_hi = int(math.floor(s_p05 + 0.35 * s_span))
    band_lo = max(0, min(n_s - 1, band_lo))
    band_hi = max(band_lo, min(n_s - 1, band_hi))
    band_mid = 0.5 * (band_lo + band_hi)

    candidates = [k for k in range(band_lo, band_hi + 1) if s_counts[k] > 0]
    if not candidates:
        candidates = [int(k) for k in np.flatnonzero(s_counts)]
    s_best = max(candidates, key=lambda k: (int(s_counts[k]), -abs(k - band_mid)))

    rad = np.maximum(1, np.ceil(RADIUS_MM / voxel_sizes).astype(int))
    s0_crop = max(0, s_best - int(rad[2]))
    s1_crop = min(n_s, s_best + int(rad[2]) + 1)
    slab_sum = wm[:, :, s0_crop:s1_crop].sum(axis=2, dtype=np.int32)
    axial_slice = wm[:, :, s_best].astype(np.int32)

    area_sag = _window_sum_1d(slab_sum, int(rad[1]), axis=1).astype(np.float64) * (
        voxel_sizes[1] * voxel_sizes[2]
    )
    area_cor = _window_sum_1d(slab_sum, int(rad[0]), axis=0).astype(np.float64) * (
        voxel_sizes[0] * voxel_sizes[2]
    )
    area_ax = _window_sum_1d(
        _window_sum_1d(axial_slice, int(rad[0]), axis=0), int(rad[1]), axis=1
    ).astype(np.float64) * (voxel_sizes[0] * voxel_sizes[1])

    slab_total = float(slab_sum.sum())
    r_grid = np.arange(n_r, dtype=np.float64)
    a_grid = np.arange(n_a, dtype=np.float64)
    r_bar = float((slab_sum.sum(axis=1) * r_grid).sum()) / slab_total
    a_bar = float((slab_sum.sum(axis=0) * a_grid).sum()) / slab_total
    dist_sq = ((r_grid[:, None] - r_bar) * voxel_sizes[0]) ** 2 + (
        (a_grid[None, :] - a_bar) * voxel_sizes[1]
    ) ** 2
    score = (
        np.cbrt(area_sag * area_cor * area_ax)
        + 1e-4 * (area_sag + area_cor + area_ax)
        - 1e-6 * dist_sq
    )
    best_flat = int(np.argmax(score))
    r_best, a_best = divmod(best_flat, n_a)
    return np.asarray([r_best, a_best, s_best], dtype=int)


def fallback_center(foreground: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    projections = [
        np.flatnonzero(foreground.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))
    ]
    if not projections[0].size:
        return np.asarray([size // 2 for size in shape], dtype=int)
    low = np.array([axis[0] for axis in projections])
    high = np.array([axis[-1] for axis in projections])
    return np.rint(0.5 * (low + high)).astype(int)


def canonical_orientation(
    affine: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    spatial = affine[:3, :3]
    norms = np.linalg.norm(spatial, axis=0)
    rotation = spatial / norms
    axes = max(
        itertools.permutations(range(3)),
        key=lambda permutation: sum(
            abs(rotation[world_axis, native_axis])
            for world_axis, native_axis in enumerate(permutation)
        ),
    )
    signs = tuple(
        1 if rotation[world_axis, native_axis] >= 0.0 else -1
        for world_axis, native_axis in enumerate(axes)
    )
    return axes, signs


def canonical_scalar(
    values: np.ndarray, axes: tuple[int, ...], signs: tuple[int, ...]
) -> np.ndarray:
    canonical = np.transpose(values, axes=axes)
    for axis, sign in enumerate(signs):
        if sign < 0:
            canonical = np.flip(canonical, axis=axis)
    return canonical


def canonical_vectors(
    values: np.ndarray,
    matrix: np.ndarray,
    axes: tuple[int, ...],
    signs: tuple[int, ...],
    crop: tuple[slice, slice, slice],
) -> np.ndarray:
    canonical = np.transpose(values, axes=(*axes, 3))
    for axis, sign in enumerate(signs):
        if sign < 0:
            canonical = np.flip(canonical, axis=axis)
    transformed = transform_vectors(canonical[crop], matrix)
    return transformed[..., list(axes)] * np.asarray(signs, dtype=float)


def transform_vectors(values: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    transformed = values @ matrix.T
    norms = np.linalg.norm(transformed, axis=-1)
    np.divide(
        transformed,
        norms[..., None],
        out=transformed,
        where=norms[..., None] > 1e-9,
    )
    return transformed


def otsu_threshold(values: np.ndarray) -> float:
    flat = np.asarray(values).ravel(order="K")
    low = float(np.min(flat))
    high = float(np.max(flat))
    if high <= low:
        return low
    # Keep double-precision bin boundaries without upcasting the volume.
    histogram, edges = np.histogram(flat, bins=np.linspace(low, high, 257))
    weights = histogram.astype(float)
    indices = np.arange(256, dtype=float)
    background = np.cumsum(weights)
    foreground = flat.size - background
    background_sum = np.cumsum(weights * indices)
    total_sum = background_sum[-1]
    valid = (background > 0.0) & (foreground > 0.0)
    variance = np.full(256, -1.0)
    difference = np.zeros(256)
    difference[valid] = (
        background_sum[valid] / background[valid]
        - (total_sum - background_sum[valid]) / foreground[valid]
    )
    variance[valid] = background[valid] * foreground[valid] * difference[valid] ** 2
    index = int(np.argmax(variance))
    return float((edges[index] + edges[index + 1]) / 2.0)


def sqrt_otsu_threshold(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float32).ravel(order="K")
    finite = flat[np.isfinite(flat)]
    if not finite.size:
        return 0.0
    nonneg = np.maximum(finite, np.float32(0.0))
    low = float(np.min(nonneg))
    high = float(np.max(nonneg))
    if high <= low:
        return low
    # Square-root compression reduces bright CSF pull without lifting Rician air noise.
    threshold = otsu_threshold(np.sqrt(nonneg))
    return float(threshold * threshold)


def brainstem_center(foreground: np.ndarray) -> np.ndarray:
    projections = [
        np.flatnonzero(foreground.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))
    ]
    if not projections[0].size:
        raise ValueError("the b0 foreground mask is empty")
    low = np.array([axis[0] for axis in projections])
    high = np.array([axis[-1] for axis in projections])
    return np.rint(low + np.asarray([0.5, 0.42, 0.28]) * (high - low)).astype(int)


def crop_bounds(
    center: np.ndarray, voxel_sizes: np.ndarray, shape: tuple[int, ...]
) -> tuple[tuple[slice, slice, slice], np.ndarray]:
    radius = np.maximum(1, np.ceil(RADIUS_MM / voxel_sizes).astype(int))
    start = np.maximum(0, center - radius)
    stop = np.minimum(np.asarray(shape), center + radius + 1)
    crop = tuple(
        slice(int(first), int(last)) for first, last in zip(start, stop, strict=True)
    )
    return crop, center - start


def layout_ratios() -> tuple[tuple[float, ...], tuple[float, ...]]:
    widths = (LAYOUT_GAP, 1.0, LAYOUT_GAP, 1.0, LAYOUT_GAP, 1.0, LAYOUT_GAP)
    heights = (
        TITLE_GAP,
        TITLE_HEIGHT,
        TITLE_GAP,
        1.0,
        ROW_GAP,
        1.0,
        ROW_GAP,
        1.0,
        FOOTER_GAP,
        FOOTER_HEIGHT,
        FOOTER_GAP,
    )
    return widths, heights


def _mask_source_label(report: Report) -> str:
    source = report.image.mask_source if report.image is not None else None
    labels = {
        "fa_proxy": "auto FA-proxy coherence mask",
        "supplied": "supplied coherence mask",
        "bids": "BIDS coherence mask",
    }
    return labels.get(source or "", "coherence mask")


def render_figure(
    report: Report,
    background: np.ndarray,
    crop: tuple[slice, slice, slice],
    current: np.ndarray,
    best: np.ndarray,
    glyph_mask: np.ndarray,
    center: np.ndarray,
    native_center: tuple[int, int, int],
    crop_center: np.ndarray,
    voxel_sizes: np.ndarray,
    orientation: OrientationInfo,
    roi_label: str,
    *,
    use_display_fg: bool = False,
) -> Figure:
    assert report.flip is not None
    correction = correction_presentation(report)
    assert correction is not None
    views = (
        ("Sagittal", 0, 1, 2),
        ("Coronal", 1, 0, 2),
        ("Axial", 2, 0, 1),
    )
    positive = background[np.isfinite(background) & (background > 0.0)]
    limits = (
        float(np.percentile(positive, 2.0)) if positive.size else 0.0,
        float(np.percentile(positive, 98.0)) if positive.size else 1.0,
    )
    widths, heights = layout_ratios()
    width = 13.0
    figure = Figure(
        figsize=(width, width * sum(heights) / sum(widths)), facecolor="white"
    )
    grid = figure.add_gridspec(
        len(heights),
        len(widths),
        width_ratios=widths,
        height_ratios=heights,
        hspace=0.0,
        wspace=0.0,
        left=0.0,
        right=1.0,
        bottom=0.0,
        top=1.0,
    )
    title_axis = figure.add_subplot(grid[1, 1:6])
    title_axis.set_axis_off()
    footer_axis = figure.add_subplot(grid[9, 1:6])
    footer_axis.set_axis_off()
    panel_rows = (3, 5, 7)
    panel_columns = (1, 3, 5)
    panels = [
        [figure.add_subplot(grid[row, column]) for column in panel_columns]
        for row in panel_rows
    ]
    titles = (
        "INPUT TABLE — current convention",
        correction.glyph_title,
        "ANATOMICAL LOCATION",
    )
    cropped_background = background[crop]
    for row, (view, fixed, horizontal, vertical) in enumerate(views):
        slice_index = int(center[fixed])
        for column, (title, vectors) in enumerate(
            zip(titles[:2], (current, best), strict=True)
        ):
            drawn = add_glyph_panel(
                panels[row][column],
                cropped_background,
                vectors,
                glyph_mask,
                fixed,
                horizontal,
                vertical,
                int(crop_center[fixed]),
                voxel_sizes,
                limits,
            )
            detail = f"nearest-RAS slice {slice_index} | n={drawn} glyphs"
            if column == 1:
                detail = f"GradLint best: {report.flip.best.label} | {detail}"
            panels[row][column].set_title(
                f"{view} — {title}\n{detail}", fontsize=8.6, pad=4.0
            )
        add_locator_panel(
            panels[row][2],
            background,
            center,
            crop,
            fixed,
            horizontal,
            vertical,
            voxel_sizes,
            limits,
        )
        panels[row][2].set_title(
            f"{view} — {titles[2]}\n"
            f"crop ±{RADIUS_MM:g} mm | nearest-RAS slice {slice_index}",
            fontsize=8.6,
            pad=4.0,
        )
    oblique_note = (
        " (voxel grid, not resampled)"
        if orientation.obliquity_deg >= OBLIQUE_NOTE_DEG
        else ""
    )
    ni, nj, nk = native_center
    cr, ca, cs = (int(center[0]), int(center[1]), int(center[2]))
    title_axis.text(
        0.5,
        0.5,
        "DTI principal-direction glyph QC | "
        f"margin {report.flip.relative_margin * 100.0:.2f}% | "
        f"b≈{report.flip.working_b:g}\n"
        f"{correction.summary.rstrip('.')}\n"
        f"ROI: {roi_label} | native ({ni}, {nj}, {nk}) / "
        f"nearest-RAS ({cr}, {ca}, {cs})\n"
        f"native {orientation.native_code} → nearest RAS {orientation.ras_mapping} | "
        f"obliquity {orientation.obliquity_deg:.1f}°{oblique_note} | "
        "color = |R|, |A|, |S| (nearest-RAS grid)",
        fontsize=9.3,
        linespacing=1.32,
        ha="center",
        va="center",
    )
    if use_display_fg:
        filter_note = (
            f"Display filter: sqrt-Otsu b0 foreground ∩ FA ≥ {FA_THRESHOLD:.2f} "
            "(visual only; coherence scored on auto FA-proxy mask)"
        )
    else:
        filter_note = (
            f"Display filter: {_mask_source_label(report)} ∩ FA ≥ {FA_THRESHOLD:.2f} "
            "(display only; coherence scoring uses the full mask)"
        )
    footer_axis.text(
        0.5,
        0.5,
        f"{filter_note} | stride ~{STRIDE_MM:g} mm, |v_in-plane| ≥ 0.05\n"
        "Caveat: verify oblique/curved tracts (callosal curves, internal capsule, "
        "cingulum); pure cardinal tracts are flip-invariant (v1 ≡ −v1).\n"
        "Single-tensor glyphs are ambiguous in crossing fibers (centrum semiovale), "
        "lesions, or partial-volume borders.",
        fontsize=8.0,
        color="#444444",
        linespacing=1.35,
        ha="center",
        va="center",
    )
    return figure


def add_glyph_panel(
    axis: Axes,
    background: np.ndarray,
    vectors: np.ndarray,
    glyph_mask: np.ndarray,
    fixed_axis: int,
    horizontal_axis: int,
    vertical_axis: int,
    fixed_index: int,
    voxel_sizes: np.ndarray,
    limits: tuple[float, float],
) -> int:
    background_2d = np.take(background, fixed_index, axis=fixed_axis)
    vectors_2d = np.take(vectors, fixed_index, axis=fixed_axis)
    mask_2d = np.take(glyph_mask, fixed_index, axis=fixed_axis)
    width, height = background_2d.shape
    extent = panel_extent(width, height, horizontal_axis, vertical_axis, voxel_sizes)
    axis.imshow(
        background_2d.T,
        origin="lower",
        cmap="gray",
        vmin=limits[0],
        vmax=limits[1],
        extent=extent,
        interpolation="nearest",
    )
    strides = [
        max(1, math.floor(STRIDE_MM / voxel_sizes[index] + 0.5))
        for index in (horizontal_axis, vertical_axis)
    ]
    segments: list[list[tuple[float, float]]] = []
    colors: list[np.ndarray] = []
    for horizontal in range(0, width, strides[0]):
        for vertical in range(0, height, strides[1]):
            if not mask_2d[horizontal, vertical]:
                continue
            vector = vectors_2d[horizontal, vertical]
            if not np.all(np.isfinite(vector)):
                continue
            projected = np.asarray(
                [vector[horizontal_axis], vector[vertical_axis]], dtype=float
            )
            if np.linalg.norm(projected) < 0.05:
                continue
            point = np.asarray(
                [
                    (horizontal + 0.5) * voxel_sizes[horizontal_axis],
                    (vertical + 0.5) * voxel_sizes[vertical_axis],
                ]
            )
            delta = 0.5 * GLYPH_LENGTH_MM * projected
            segments.append([tuple(point - delta), tuple(point + delta)])
            colors.append(np.clip(np.abs(vector), 0.0, 1.0))
    if segments:
        axis.add_collection(LineCollection(segments, colors=colors, linewidths=0.9))
    finish_panel(axis, fixed_axis, extent)
    drawn = len(segments)
    if drawn == 0:
        axis.text(
            0.5,
            0.5,
            f"Empty ROI (0 glyphs)\nFA ≥ {FA_THRESHOLD:.2f} & |v_in-plane| ≥ 0.05\n"
            "Try --glyph-center i,j,k",
            color="#ffd166",
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "facecolor": "black",
                "alpha": 0.78,
                "edgecolor": "#ffd166",
                "linewidth": 0.8,
                "pad": 4.0,
            },
            transform=axis.transAxes,
            zorder=6,
        )
    elif drawn < SPARSE_GLYPH_THRESHOLD:
        axis.text(
            0.03,
            0.97,
            f"Sparse ROI (n={drawn})",
            color="#ffd166",
            fontsize=7.5,
            fontweight="bold",
            ha="left",
            va="top",
            bbox={
                "facecolor": "black",
                "alpha": 0.72,
                "edgecolor": "none",
                "pad": 2.0,
            },
            transform=axis.transAxes,
            zorder=6,
        )
    return drawn


def add_locator_panel(
    axis: Axes,
    background: np.ndarray,
    center: np.ndarray,
    crop: tuple[slice, slice, slice],
    fixed_axis: int,
    horizontal_axis: int,
    vertical_axis: int,
    voxel_sizes: np.ndarray,
    limits: tuple[float, float],
) -> None:
    image = np.take(background, int(center[fixed_axis]), axis=fixed_axis)
    width, height = image.shape
    extent = panel_extent(width, height, horizontal_axis, vertical_axis, voxel_sizes)
    axis.imshow(
        image.T,
        origin="lower",
        cmap="gray",
        vmin=limits[0],
        vmax=limits[1],
        extent=extent,
        interpolation="bilinear",
    )
    horizontal_crop = crop[horizontal_axis]
    vertical_crop = crop[vertical_axis]
    axis.add_patch(
        Rectangle(
            (
                horizontal_crop.start * voxel_sizes[horizontal_axis],
                vertical_crop.start * voxel_sizes[vertical_axis],
            ),
            (horizontal_crop.stop - horizontal_crop.start)
            * voxel_sizes[horizontal_axis],
            (vertical_crop.stop - vertical_crop.start) * voxel_sizes[vertical_axis],
            edgecolor="#ffcc33",
            facecolor="none",
            linewidth=1.5,
        )
    )
    axis.plot(
        (center[horizontal_axis] + 0.5) * voxel_sizes[horizontal_axis],
        (center[vertical_axis] + 0.5) * voxel_sizes[vertical_axis],
        marker="+",
        color="#ff4d4d",
        markersize=7,
        markeredgewidth=1.2,
    )
    finish_panel(axis, fixed_axis, extent)


def panel_extent(
    width: int,
    height: int,
    horizontal_axis: int,
    vertical_axis: int,
    voxel_sizes: np.ndarray,
) -> tuple[float, float, float, float]:
    return (
        0.0,
        width * voxel_sizes[horizontal_axis],
        0.0,
        height * voxel_sizes[vertical_axis],
    )


def finish_panel(
    axis: Axes,
    fixed_axis: int,
    extent: tuple[float, float, float, float],
) -> None:
    width = extent[1] - extent[0]
    height = extent[3] - extent[2]
    side = max(width, height)
    horizontal_center = (extent[0] + extent[1]) / 2.0
    vertical_center = (extent[2] + extent[3]) / 2.0
    axis.set_xlim(horizontal_center - side / 2.0, horizontal_center + side / 2.0)
    axis.set_ylim(vertical_center - side / 2.0, vertical_center + side / 2.0)
    axis.set_aspect("equal")
    axis.set_box_aspect(1.0)
    axis.set_facecolor("black")
    axis.set_xticks([])
    axis.set_yticks([])
    add_orientation_labels(axis, fixed_axis)


def add_orientation_labels(axis: Axes, fixed_axis: int) -> None:
    labels = {
        0: ("P", "A", "I", "S"),
        1: ("L", "R", "I", "S"),
        2: ("L", "R", "P", "A"),
    }
    left, right, bottom, top = labels[fixed_axis]
    style = {
        "color": "white",
        "fontsize": 8,
        "fontweight": "bold",
        "bbox": {
            "facecolor": "black",
            "alpha": 0.55,
            "edgecolor": "none",
            "pad": 1.5,
        },
        "transform": axis.transAxes,
        "zorder": 5,
    }
    axis.text(0.02, 0.5, left, ha="left", va="center", **style)
    axis.text(0.98, 0.5, right, ha="right", va="center", **style)
    axis.text(0.5, 0.02, bottom, ha="center", va="bottom", **style)
    axis.text(0.5, 0.98, top, ha="center", va="top", **style)
