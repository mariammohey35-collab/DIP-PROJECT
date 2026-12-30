"""Reading, grayscale conversion, resizing and denoising (Lectures 2-3 and 6)."""
import cv2
import numpy as np

SIZE = 256
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _decode(path, flag):
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix or path.name}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flag) if data.size else None
    if image is None:
        raise ValueError(f"Cannot read image (damaged or empty): {path.name}")
    return image


def read_gray(path):
    """Read an image as 8-bit grayscale. Works with non-English Windows paths."""
    return _decode(path, cv2.IMREAD_GRAYSCALE)


def read_rgb(path):
    """Read the full original image in RGB for display/annotation (never cropped)."""
    return cv2.cvtColor(_decode(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def is_colour(path):
    """True if the colour channels differ noticeably (not a grayscale scan)."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False
    spread = image.max(axis=2).astype(int) - image.min(axis=2)
    return bool(spread.mean() > 10)


def resize(image):
    """Give every image the same number of samples so measurements compare."""
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def denoise(image):
    """3x3 median filter: removes impulses while keeping edges."""
    return cv2.medianBlur(image, 3)
