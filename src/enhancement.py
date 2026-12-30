"""Contrast and frequency-domain operations (Lectures 4, 5, 8 and 9)."""
import cv2
import numpy as np


def contrast_stretch(image):
    """Full-scale contrast stretch: (r - rmin) * 255 / (rmax - rmin)."""
    low, high = int(image.min()), int(image.max())
    if high == low:
        return image.copy()
    return np.round((image.astype(float) - low) * 255 / (high - low)).astype(np.uint8)


def equalize(image):
    """Histogram equalization (shown in the GUI only)."""
    return cv2.equalizeHist(image)


def sharpen(image):
    """Unsharp masking: original + (original - blurred). GUI only."""
    blurred = cv2.GaussianBlur(image, (5, 5), 1)
    return cv2.addWeighted(image, 2.0, blurred, -1.0, 0)


def spectrum(image):
    """Centred 2-D Fourier transform."""
    return np.fft.fftshift(np.fft.fft2(image.astype(float)))


def distance_grid(shape):
    """D(u, v): distance of each frequency from the centre."""
    rows, cols = shape
    v, u = np.mgrid[-(rows // 2):rows - rows // 2, -(cols // 2):cols - cols // 2]
    return np.sqrt(u ** 2 + v ** 2)


def log_view(freq):
    """Log-scaled magnitude spectrum for display."""
    return contrast_stretch(np.round(10 * np.log1p(np.abs(freq))).astype(np.uint8))


def gaussian_highpass(image, d0=30):
    """H = 1 - exp(-D^2 / (2 D0^2)), then inverse transform."""
    freq = spectrum(image)
    h = 1 - np.exp(-distance_grid(image.shape) ** 2 / (2 * d0 ** 2))
    back = np.fft.ifft2(np.fft.ifftshift(freq * h))
    return contrast_stretch(np.clip(np.abs(back), 0, 255).astype(np.uint8))
