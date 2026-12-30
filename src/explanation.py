
import cv2
import numpy as np

from . import enhancement as enh
from . import feature_extraction as fx

BLOCK = 32                 # region splitting: 8 x 8 blocks on the 256 x 256 image
GRID = 256 // BLOCK
LOCAL_CUTOFF = 5           # 40 / 256 * 32, same normalised cutoff as the global FFT ratio
PERCENTILE = 95            # training-derived anomaly threshold
STD_FLOOR_FRACTION = 0.10  # avoid dividing by near-zero reference std

LOCAL_NAMES = [
    "mean intensity",
    "intensity std",
    "histogram entropy",
    "noise residual",
    "Sobel edge strength",
    "Prewitt edge strength",
    "Canny edge density",
    "Laplacian variance",
    "high-frequency ratio",
    "foreground fraction",
]

LOCAL_LECTURES = [
    "L10 (region mean intensity), L5 (histogram)",
    "L10 (region variance / std), L6",
    "L10 (entropy), L5 (histogram pdf)",
    "L6 (median filter, original - median)",
    "L7, L10 (Sobel gradient)",
    "L7, L10 (Prewitt gradient)",
    "L7, L10 (Canny edge detection)",
    "L7-8, L10 (Laplacian)",
    "L9 (Fourier magnitude / high pass)",
    "L10 (iterative global threshold)",
]

# Per-feature direction in plain language (describes the measured property only).
LOCAL_PROPERTY = [
    "Intensity level",
    "Intensity spread (contrast)",
    "Histogram entropy (intensity diversity)",
    "Median-filter noise residual",
    "Sobel edge strength",
    "Prewitt edge strength",
    "Canny edge density",
    "Laplacian variance (fine detail)",
    "Fourier high-frequency share",
    "Foreground fraction after thresholding",
]


def _blocks(array):
    """Split a 256x256 array into an (8, 8, 32, 32) grid of regions (L10)."""
    return array.reshape(GRID, BLOCK, GRID, BLOCK).transpose(0, 2, 1, 3)


def local_descriptors(stages):
    """Compute LOCAL_NAMES for every one of the 64 regions.

    Returns an (8, 8, 10) float array. All inputs come from the same DIP
    pipeline used by the classifier (feature_extraction.analyse).
    """
    original = stages["Grayscale"].astype(float)
    median = stages["Median filter"].astype(float)
    stretched = stages["Contrast stretch"].astype(float)
    sobel = stages["Sobel edges"].astype(float)
    canny = (stages["Canny edges"] > 0).astype(float)
    prewitt = stages.get("Prewitt edges")
    if prewitt is None:
        prewitt = fx.prewitt(stages["Contrast stretch"])
    prewitt = prewitt.astype(float)
    laplacian = cv2.Laplacian(stages["Contrast stretch"], cv2.CV_64F)
    residual = original - median
    t = fx.global_threshold(stages["Contrast stretch"])
    foreground = (stages["Contrast stretch"] > t).astype(float)

    b_st = _blocks(stretched)
    b_resid = _blocks(residual)
    b_sob = _blocks(sobel)
    b_prew = _blocks(prewitt)
    b_can = _blocks(canny)
    b_lap = _blocks(laplacian)
    b_fg = _blocks(foreground)

    # Histogram probability and entropy per region (L5, L10 p.474).
    pixels = b_st.reshape(-1, BLOCK, BLOCK).astype(np.uint8)
    region_id = np.repeat(np.arange(GRID * GRID), BLOCK * BLOCK)
    counts = np.bincount(region_id * 256 + pixels.ravel(),
                         minlength=GRID * GRID * 256).reshape(GRID * GRID, 256)
    p = counts / float(BLOCK * BLOCK)
    p = np.where(p > 0, p, 1.0)
    entropy = (-np.sum(p * np.log2(p), axis=1)).reshape(GRID, GRID)

    # Fourier high-frequency power share per region (L9).
    b_orig = _blocks(original).reshape(-1, BLOCK, BLOCK)
    power = np.abs(np.fft.fftshift(np.fft.fft2(b_orig), axes=(1, 2))) ** 2
    d = enh.distance_grid((BLOCK, BLOCK))
    power[:, d == 0] = 0
    hf = power[:, d > LOCAL_CUTOFF].sum(axis=1) / np.maximum(
        power.sum(axis=(1, 2)), 1e-9)
    hf = hf.reshape(GRID, GRID)

    return np.stack([
        b_st.mean(axis=(2, 3)),
        b_st.std(axis=(2, 3)),
        entropy,
        b_resid.std(axis=(2, 3)),
        b_sob.mean(axis=(2, 3)),
        b_prew.mean(axis=(2, 3)),
        b_can.mean(axis=(2, 3)),
        b_lap.var(axis=(2, 3)),
        hf,
        b_fg.mean(axis=(2, 3)),
    ], axis=-1)


def _stats(samples, floors):
    """Mean and std over images, per region position (8, 8, 10)."""
    data = np.asarray(samples, dtype=float)  # (N, 8, 8, 10)
    mean = data.mean(axis=0)
    std = np.maximum(data.std(axis=0), floors[None, None, :])
    return mean, std


def _rms_z(local, mean, std):
    """Standardized Euclidean distance (RMS z) per region (L10 similarity)."""
    z = (local - mean) / std
    return np.sqrt(np.mean(z ** 2, axis=-1))


class ReferenceRegions:
    """Per-position local reference statistics from the training split only."""

    def __init__(self, train_items):
        by_group = {}
        all_local = np.stack([i["local"] for i in train_items])
        # Floor derived from training spread so constant features cannot explode z.
        self.floors = np.maximum(
            STD_FLOOR_FRACTION * all_local.reshape(-1, len(LOCAL_NAMES)).std(axis=0),
            1e-3)
        for item in train_items:
            by_group.setdefault((item["modality"], item["label"]), []).append(item["local"])
        self.ref = {
            key: _stats(values, self.floors) for key, values in by_group.items()
        }
        self.thresholds = {}
        for modality in sorted({k[0] for k in self.ref}):
            reals = by_group.get((modality, "REAL"), [])
            if not reals:
                continue
            # Leave-one-out: measure how much genuine training regions deviate
            # from the other genuine training images of the same modality.
            scores = []
            for idx in range(len(reals)):
                rest = [r for j, r in enumerate(reals) if j != idx]
                mean, std = _stats(rest, self.floors)
                scores.append(_rms_z(reals[idx], mean, std).ravel())
            self.thresholds[modality] = float(np.percentile(
                np.concatenate(scores), PERCENTILE))
        self.global_threshold = (float(np.mean(list(self.thresholds.values())))
                                 if self.thresholds else 2.0)

    def threshold(self, modality):
        return self.thresholds.get(modality, self.global_threshold)

    def score_map(self, local, modality, label="REAL"):
        """(8, 8) standardized Euclidean deviation from the reference class."""
        key = (modality, label)
        if key not in self.ref:
            key = (modality, "REAL")
        if key not in self.ref:
            return np.zeros((GRID, GRID))
        return _rms_z(local, *self.ref[key])

    def region_report(self, local, modality, predicted_label):
        """Detect and measure anomalous regions using Lecture 10 region merging.

        Returns a dictionary with the (8, 8) score map, threshold, and the list
        of detected regions (each with measured values vs reference averages).
        """
        score = self.score_map(local, modality, "REAL")
        fake_score = self.score_map(local, modality, "FAKE")
        threshold = self.threshold(modality)
        mask = score > threshold

        # Region growing by merging adjacent anomalous blocks (L10, 8-connectivity).
        visited = np.zeros((GRID, GRID), bool)
        regions = []
        for r in range(GRID):
            for c in range(GRID):
                if not mask[r, c] or visited[r, c]:
                    continue
                stack = [(r, c)]
                visited[r, c] = True
                cells = []
                while stack:
                    rr, cc = stack.pop()
                    cells.append((rr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = rr + dr, cc + dc
                            if (0 <= nr < GRID and 0 <= nc < GRID
                                    and mask[nr, nc] and not visited[nr, nc]):
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                regions.append(self._measure(cells, local, modality, score,
                                             fake_score, threshold))
        regions.sort(key=lambda reg: (-reg["mean_score"], reg["bbox_256"][1],
                                      reg["bbox_256"][0]))
        for n, reg in enumerate(regions, 1):
            reg["id"] = f"R{n}"
        return {
            "score_map": score,
            "fake_score_map": fake_score,
            "threshold": threshold,
            "percentile": PERCENTILE,
            "detected": predicted_label == "FAKE",
            "regions": regions,
        }

    def _measure(self, cells, local, modality, score, fake_score, threshold):
        rows = [r for r, _ in cells]
        cols = [c for _, c in cells]
        pos = np.array(cells)
        values = local[pos[:, 0], pos[:, 1]]
        real_mean_pos, real_std_pos = self.ref[(modality, "REAL")]
        fake_mean_pos, _ = self.ref[(modality, "FAKE")]
        real_avg = real_mean_pos[pos[:, 0], pos[:, 1]].mean(axis=0)
        real_std = real_std_pos[pos[:, 0], pos[:, 1]].mean(axis=0)
        fake_avg = fake_mean_pos[pos[:, 0], pos[:, 1]].mean(axis=0)
        region_avg = values.mean(axis=0)
        z = (region_avg - real_avg) / real_std
        order = np.argsort(-np.abs(z))[:3]
        causes = [
            {
                "property": LOCAL_PROPERTY[k],
                "feature": LOCAL_NAMES[k],
                "lecture": LOCAL_LECTURES[k],
                "value": float(region_avg[k]),
                "real_ref": float(real_avg[k]),
                "fake_ref": float(fake_avg[k]),
                "z": float(z[k]),
            }
            for k in order
        ]
        return {
            "cells": cells,
            "block_count": len(cells),
            "area_fraction": len(cells) / float(GRID * GRID),
            "bbox_256": (min(cols) * BLOCK, min(rows) * BLOCK,
                         (max(cols) + 1) * BLOCK, (max(rows) + 1) * BLOCK),
            "mean_score": float(score[pos[:, 0], pos[:, 1]].mean()),
            "max_score": float(score[pos[:, 0], pos[:, 1]].max()),
            "fake_score": float(fake_score[pos[:, 0], pos[:, 1]].mean()),
            "threshold": threshold,
            "causes": causes,
        }


def bbox_in_original(bbox_256, width, height):
    """Map a 256x256 analysis bounding box back to full original coordinates."""
    x1, y1, x2, y2 = bbox_256
    return (int(round(x1 * width / 256)), int(round(y1 * height / 256)),
            int(round(x2 * width / 256)), int(round(y2 * height / 256)))


def score_heatmap(score_map, size):
    """Colour-only display of the computed anomaly score map (no cropping)."""
    norm = np.clip((score_map - 1.0) / max(score_map.max() - 1.0, 1e-6), 0, 1)
    small = (norm * 255).astype(np.uint8)
    big = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
    # Red tint where deviation is high; purely a display overlay.
    tint = np.zeros((size[1], size[0], 3), dtype=float)
    tint[..., 2] = 255.0
    tint[..., 1] = 255.0 * (1.0 - big / 255.0)
    return np.clip(tint, 0, 255).astype(np.uint8), big


def annotate_regions(rgb, region_report, show_heatmap=False):
    """Return a SEPARATE annotated copy of the full original image.

    The input array is never modified; no pixels are removed, cropped or hidden.
    """
    annotated = rgb.copy()
    h, w = annotated.shape[:2]

    if show_heatmap:
        tint, big = score_heatmap(region_report["score_map"], (w, h))
        alpha = (big.astype(float) / 255.0 * 0.35)[..., None]
        annotated = np.clip(annotated.astype(float) * (1 - alpha)
                            + tint.astype(float) * alpha, 0, 255).astype(np.uint8)

    if not region_report["detected"]:
        return annotated

    thick = max(2, int(round(min(w, h) / 180)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(w, h) / 420.0)
    for reg in region_report["regions"]:
        x1, y1, x2, y2 = bbox_in_original(reg["bbox_256"], w, h)
        x2, y2 = min(x2, w - 1), min(y2, h - 1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 60, 60), thick)
        label = f"{reg['id']} z={reg['mean_score']:.1f}"
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        # Keep the badge fully inside the image even when a box touches the top.
        if y1 - th - 6 < 0:
            ty = y1 + th + 4
            by1, by2 = y1 + 2, y1 + th + 8
        else:
            ty = y1 - 6
            by1, by2 = ty - th - 2, ty + 3
        bx1 = max(0, min(x1, w - tw - 8))
        cv2.rectangle(annotated, (bx1, by1),
                      (min(w - 1, bx1 + tw + 6), by2), (20, 20, 20), -1)
        cv2.putText(annotated, label, (bx1 + 3, ty), font, scale,
                    (255, 220, 80), max(1, thick - 1), cv2.LINE_AA)
    return annotated


def format_region_report(region_report, width, height):
    """Plain-text explanation of each measured suspicious region."""
    lines = []
    if not region_report["detected"]:
        lines.append("No suspicious-region localisation is required for a REAL prediction.")
        return "\n".join(lines)
    regions = region_report["regions"]
    thresh = region_report["threshold"]
    if not regions:
        lines.append(
            f"No region exceeded the anomaly threshold ({thresh:.2f}, "
            f"{region_report['percentile']}th percentile of genuine training regions).")
        lines.append("No bounding boxes drawn: there is no reliable local anomaly to mark.")
        return "\n".join(lines)
    lines.append(
        f"Threshold: standardized Euclidean deviation > {thresh:.2f} "
        f"({region_report['percentile']}th percentile of REAL training regions, "
        "measured leave-one-out).")
    lines.append(
        "NOTE: A marked region is a statistically unusual DIP property relative to "
        "the REAL reference, NOT proof that the region was AI-generated.")
    lines.append("")
    for reg in regions:
        x1, y1, x2, y2 = bbox_in_original(reg["bbox_256"], width, height)
        lines.append(
            f"{reg['id']}  box=({x1},{y1})-({x2},{y2}) px   "
            f"deviation={reg['mean_score']:.2f} (max {reg['max_score']:.2f})   "
            f"area={reg['area_fraction']*100:.1f}%   "
            f"FAKE-reference deviation={reg['fake_score']:.2f}")
        for cause in reg["causes"]:
            lines.append(
                f"    {cause['property']}: region {cause['value']:.2f} vs "
                f"REAL ref {cause['real_ref']:.2f} (FAKE ref {cause['fake_ref']:.2f}), "
                f"z={cause['z']:+.2f}  [{cause['lecture']}]")
        lines.append("")
    if sum(r["block_count"] for r in regions) / float(GRID * GRID) > 0.75:
        lines.append(
            "The flagged areas cover most of the image, so the difference from the "
            "REAL reference is global rather than a single localised patch.")
    return "\n".join(lines).rstrip()
