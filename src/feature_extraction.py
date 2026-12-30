"""Edges, segmentation and the numbers that describe an image."""
import cv2
import numpy as np

from . import enhancement as enh
from . import preprocessing as pre

NAMES = ["mean intensity", "standard deviation", "histogram entropy",
         "noise residual", "Sobel edge strength", "Canny edge density",
         "Laplacian variance", "high-frequency ratio", "threshold T",
         "foreground fraction"]


def sobel(image):
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def prewitt(image):
    """Prewitt gradient magnitude (Lecture 7); used for local texture analysis."""
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=float)
    src = image.astype(float)
    return np.hypot(cv2.filter2D(src, -1, kx), cv2.filter2D(src, -1, ky))


def global_threshold(image):
    """Iterative global threshold: T = (mean1 + mean2) / 2 until stable."""
    t = float(image.mean())
    while True:
        low, high = image[image <= t], image[image > t]
        if low.size == 0 or high.size == 0:
            return t
        new_t = (low.mean() + high.mean()) / 2
        if abs(new_t - t) < 0.5:
            return float(new_t)
        t = new_t


def analyse(gray):
    """Run the pipeline. Returns (stage images, feature vector)."""
    original = pre.resize(gray)
    median = pre.denoise(original)
    stretched = enh.contrast_stretch(median)
    magnitude = sobel(stretched)
    canny = cv2.Canny(cv2.GaussianBlur(stretched, (5, 5), 1), 50, 150)
    t = global_threshold(stretched)
    mask = np.where(stretched > t, 255, 0).astype(np.uint8)

    p = np.bincount(stretched.ravel(), minlength=256) / stretched.size
    p = p[p > 0]
    freq = enh.spectrum(original)
    power = np.abs(freq) ** 2
    d = enh.distance_grid(original.shape)
    power[d == 0] = 0  # ignore average brightness (DC term)

    features = np.array([
        stretched.mean(),
        stretched.std(),
        -np.sum(p * np.log2(p)),
        (original.astype(float) - median).std(),
        magnitude.mean(),
        (canny > 0).mean(),
        cv2.Laplacian(stretched, cv2.CV_64F).var(),
        power[d > 40].sum() / max(power.sum(), 1e-9),
        t,
        (mask > 0).mean(),
    ])
    stages = {
        "Grayscale": original,
        "Median filter": median,
        "Contrast stretch": stretched,
        "Histogram equalization": enh.equalize(median),
        "Sharpened": enh.sharpen(median),
        "Sobel edges": np.clip(magnitude, 0, 255).astype(np.uint8),
        "Prewitt edges": np.clip(prewitt(stretched), 0, 255).astype(np.uint8),
        "Canny edges": canny,
        "Thresholding": mask,
        "Fourier spectrum": enh.log_view(freq),
        "Gaussian high-pass": enh.gaussian_highpass(original),
    }
    return stages, features
