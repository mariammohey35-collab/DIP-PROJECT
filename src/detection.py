"""Dataset loading, leakage-safe split, nearest-mean decision and evaluation."""
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np

from . import explanation as expl
from . import feature_extraction as fx
from . import preprocessing as pre

PROJECT = Path(__file__).resolve().parent.parent
# folder name (lower case) -> (REAL/FAKE, modality)
FOLDERS = {
    "ai_ct scan": ("FAKE", "CT Scan"), "ai_mri": ("FAKE", "MRI"),
    "ai_x-ray": ("FAKE", "X-ray"), "ct scan": ("REAL", "CT Scan"),
    "mri": ("REAL", "MRI"), "x-ray": ("REAL", "X-ray"),
}
SEED = 42
TEST_PART = 0.3
DUPLICATE_LIMIT = 0.30  # RMS difference of normalised 32x32 thumbnails


def fingerprint(gray):
    return hashlib.sha256(pre.resize(gray).tobytes()).hexdigest()


def find_dataset():
    """dataset/ in the project folder; dataset_cleaned/dataset/ as a fallback."""
    main, other = PROJECT / "dataset", PROJECT / "dataset_cleaned" / "dataset"
    for root in (main, other):
        if any(p.suffix.lower() in pre.EXTENSIONS for p in root.glob("*/*")):
            return root
    return main


def load_dataset(root=None):
    root = Path(root) if root else find_dataset()
    if not root.is_dir():
        raise ValueError(f"Dataset folder is missing. Create it with six class folders:\n{root}")
    present = {p.name.lower() for p in root.rglob("*") if p.is_dir()}
    absent = [k for k in FOLDERS if k not in present]
    if absent:
        raise ValueError(f"Missing class folders in {root}:\n{', '.join(absent)}")
    items, skipped = [], []
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        parts = [x.lower() for x in path.relative_to(root).parts]
        key = path.parent.name.lower()
        if (not path.is_file() or "excluded" in parts or key not in FOLDERS
                or path.name.startswith(".")
                or path.name.lower() in ("desktop.ini", "thumbs.db")):
            continue
        try:
            gray = pre.read_gray(path)
        except (ValueError, OSError, cv2.error) as error:
            skipped.append(str(error))
            continue
        thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(float)
        stages, features = fx.analyse(gray)
        items.append({
            "folder": key, "label": FOLDERS[key][0], "modality": FOLDERS[key][1],
            "thumb": (thumb - thumb.mean()) / (thumb.std() + 1e-9),
            "hash": fingerprint(gray), "features": features,
            "local": expl.local_descriptors(stages),
        })
    missing = [k for k in FOLDERS if sum(i["folder"] == k for i in items) < 2]
    if missing:
        raise ValueError(
            f"Dataset not ready. Put at least 2 images in each of the six folders "
            f"inside:\n{root}\nNot enough images in: {', '.join(missing)}")
    return items, skipped


def duplicate_groups(items):
    """Chain together near-identical images (also mirrored copies)."""
    group = list(range(len(items)))
    for i in range(len(items)):
        for j in range(i):
            a, b = items[i]["thumb"], items[j]["thumb"]
            diff = min(np.sqrt(np.mean((a - b) ** 2)),
                       np.sqrt(np.mean((a - b[:, ::-1]) ** 2)))
            if diff < DUPLICATE_LIMIT and group[i] != group[j]:
                old, new = group[i], group[j]
                group = [new if g == old else g for g in group]
    groups = {}
    for item, g in zip(items, group):
        groups.setdefault(g, []).append(item)
    return list(groups.values())


def split(items):
    """Reproducible split by folder; a duplicate group never crosses sides."""
    train, test = [], []
    groups = duplicate_groups(items)
    rng = random.Random(SEED)
    for key in FOLDERS:
        own = [g for g in groups if g[0]["folder"] == key]
        rng.shuffle(own)
        wanted = round(TEST_PART * sum(len(g) for g in own))
        taken = 0
        for n, g in enumerate(own):
            if taken < wanted and n < len(own) - 1:  # keep one group to train
                test += g
                taken += len(g)
            else:
                train += g
    missing = [k for k in FOLDERS if not any(i["folder"] == k for i in train)]
    if missing or not test:
        raise ValueError("Too many near-duplicates to make a safe train/test split: "
                         + ", ".join(missing))
    return train, test, len(items) - len(groups)


class Detector:
    """Nearest class mean by Euclidean distance (Lecture 10 similarity idea).

    One mean per folder, so the small AI_MRI class is not outvoted."""

    def __init__(self, train):
        data = np.array([i["features"] for i in train])
        self.low = data.min(axis=0)
        self.span = np.where(np.ptp(data, axis=0) > 0, np.ptp(data, axis=0), 1)
        scaled = {key: np.array([self.scale(i["features"]) for i in train
                                 if i["folder"] == key])
                  for key in FOLDERS}
        self.means = {key: values.mean(axis=0)
                      for key, values in scaled.items() if values.size}
        self.spreads = {key: values.std(axis=0)
                        for key, values in scaled.items() if values.size}
        self.ref_regions = expl.ReferenceRegions(train)
        self.seen = {i["hash"] for i in train}
        # Unsupported-image limit: the farthest any training image is from its
        # nearest mean. Taken from training data only.
        self.limit = max(min(self.distances(i["features"]).values()) for i in train)

    def distances(self, features):
        x = self.scale(features)
        return {k: float(np.linalg.norm(x - m)) for k, m in self.means.items()}

    def warnings(self, features, colour=False):
        """Reasons to distrust a prediction. An empty list proves nothing."""
        found = []
        if colour:
            found.append("the image is in colour; the dataset is grayscale")
        if features[fx.NAMES.index("standard deviation")] < 10:
            found.append("the image is almost blank")
        nearest = min(self.distances(features).values())
        if nearest > self.limit:
            found.append(f"unlike the training images (distance {nearest:.2f} "
                         f"> limit {self.limit:.2f})")
        return found

    def scale(self, x):
        """Full-scale stretch applied to features, so units are comparable."""
        return (x - self.low) / self.span

    def predict(self, features):
        d = self.distances(features)
        label, modality = FOLDERS[min(d, key=d.get)]
        both = {FOLDERS[k][0]: v for k, v in d.items() if FOLDERS[k][1] == modality}
        return label, modality, both

    def explain(self, features, label, modality):
        """Exact arithmetic behind the nearest-mean decision (Lecture 10).

        Every contribution is (x - mean_REAL)^2 - (x - mean_FAKE)^2 in scaled
        units: positive pushes toward REAL, negative pushes toward FAKE, and the
        sum over features equals d_REAL^2 - d_FAKE^2.
        """
        real_key = next(k for k, v in FOLDERS.items()
                        if v == ("REAL", modality) and k in self.means)
        fake_key = next(k for k, v in FOLDERS.items()
                        if v == ("FAKE", modality) and k in self.means)
        x = self.scale(features)
        mr, mf = self.means[real_key], self.means[fake_key]
        per_feature = (x - mr) ** 2 - (x - mf) ** 2
        real_raw = mr * self.span + self.low
        fake_raw = mf * self.span + self.low
        d = self.distances(features)
        items = [{"feature": name, "value": float(features[i]),
                  "real_ref": float(real_raw[i]), "fake_ref": float(fake_raw[i]),
                  "contribution": float(per_feature[i])}
                 for i, name in enumerate(fx.NAMES)]
        ranked = sorted(items, key=lambda it: abs(it["contribution"]), reverse=True)
        verdict = "FAKE" if d[fake_key] < d[real_key] else "REAL"
        return {
            "label": label, "modality": modality, "verdict": verdict,
            "d_real": d[real_key], "d_fake": d[fake_key],
            "margin": d[fake_key] - d[real_key],
            "all_distances": d, "features": items, "ranked": ranked,
            "real_folder": real_key, "fake_folder": fake_key,
        }

    def find_regions(self, stages, label, modality):
        """Localise suspicious regions from DIP features vs REAL references."""
        local = expl.local_descriptors(stages)
        report = self.ref_regions.region_report(local, modality, label)
        return report, local


def report(truth, predicted, classes):
    matrix = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(truth, predicted):
        matrix[classes.index(t), classes.index(p)] += 1
    lines = [f"{'class':10}{'precision':>10}{'recall':>8}{'F1':>8}{'count':>7}"]
    recalls, scores = [], []
    for k, name in enumerate(classes):
        hit = matrix[k, k]
        precision = hit / max(matrix[:, k].sum(), 1)
        recall = hit / max(matrix[k].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        recalls.append(recall)
        scores.append(f1)
        lines.append(f"{name:10}{precision:10.2f}{recall:8.2f}{f1:8.2f}{matrix[k].sum():7}")
    lines.append(f"Accuracy: {np.trace(matrix) / matrix.sum():.3f}   "
                 f"Balanced accuracy: {np.mean(recalls):.3f}")
    lines.append(f"Macro F1: {np.mean(scores):.3f}")
    lines.append("Confusion matrix (rows = true, columns = predicted)")
    lines.append(" " * 10 + "".join(f"{c:>9}" for c in classes))
    lines += [f"{c:10}" + "".join(f"{v:9}" for v in row)
              for c, row in zip(classes, matrix)]
    return "\n".join(lines)


def train_model(root=None):
    """Build reference class means from the training split only (no test set used)."""
    items, _ = load_dataset(root)
    train, _, _ = split(items)
    return Detector(train)


def train_and_evaluate(root=None):
    items, skipped = load_dataset(root)
    train, test, duplicates = split(items)
    model = Detector(train)
    results = [model.predict(i["features"]) for i in test]
    text = [f"Images: {len(items)}  train: {len(train)}  test: {len(test)}  "
            f"near-duplicates grouped: {duplicates}", "", "REAL vs FAKE",
            report([i["label"] for i in test], [r[0] for r in results], ["REAL", "FAKE"]),
            "", "MODALITY",
            report([i["modality"] for i in test], [r[1] for r in results],
                   ["CT Scan", "MRI", "X-ray"]), "", "REAL/FAKE accuracy per folder"]
    for key in FOLDERS:
        hits = [r[0] == i["label"] for i, r in zip(test, results) if i["folder"] == key]
        text.append(f"  {key:12}{sum(hits)}/{len(hits)}")
    flagged = sum(bool(model.warnings(i["features"])) for i in test)
    text += ["", f"Test images flagged as unsupported: {flagged}/{len(test)} "
             "(all are still counted in the metrics above)",
             "All metrics are from the test set only."]
    if skipped:
        text += ["", "Skipped files:"] + skipped
    return model, "\n".join(text)
