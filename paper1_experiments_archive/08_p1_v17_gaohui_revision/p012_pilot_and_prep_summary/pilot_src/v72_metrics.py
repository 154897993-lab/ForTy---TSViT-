"""Global ForTy metrics from valid pixels and per-block confusion counts."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from forty_adapter import CLASS_NAMES
from metrics_reference import summarize


ECE_BINS = 15
BOUNDARY_RADIUS = 2


def pixel_confusion(pred, label, valid):
    return np.bincount(9 * label[valid].astype(np.int64) + pred[valid],
                       minlength=81).reshape(9, 9)


def shifted_pair(shape, dy, dx):
    h, w = shape
    a = (slice(max(0, -dy), min(h, h-dy)), slice(max(0, -dx), min(w, w-dx)))
    b = (slice(max(0, dy), min(h, h+dy)), slice(max(0, dx), min(w, w+dx)))
    return a, b


def boundary_labels(labels, valid):
    edges = np.zeros(labels.shape, dtype=bool)
    for dy, dx in ((1, 0), (0, 1)):
        a, b = shifted_pair(labels.shape, dy, dx)
        changed = (labels[a] != labels[b]) & valid[a] & valid[b]
        edges[a] |= changed
        edges[b] |= changed
    return np.where(edges, labels, 0)


def boundary_counts(pred, label, valid):
    p, t = boundary_labels(pred, valid), boundary_labels(label, valid)
    p_hit, t_hit = np.zeros(p.shape, dtype=bool), np.zeros(t.shape, dtype=bool)
    for dy in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1):
        for dx in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1):
            if dy*dy + dx*dx > BOUNDARY_RADIUS**2:
                continue
            a, b = shifted_pair(p.shape, dy, dx)
            match = (p[a] != 0) & (p[a] == t[b])
            p_hit[a] |= match
            t_hit[b] |= match
    return np.stack([np.bincount(x.ravel(), minlength=9)[1:] for x in
                     (p, t, p[p_hit], t[t_hit])])


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


class Metrics:
    def __init__(self):
        self.confusion = np.zeros((9, 9), dtype=np.int64)
        self.blocks = defaultdict(lambda: np.zeros((9, 9), dtype=np.int64))
        self.boundaries = np.zeros((4, 8), dtype=np.int64)
        self.bin_count = np.zeros(ECE_BINS, dtype=np.int64)
        self.bin_correct = np.zeros(ECE_BINS, dtype=np.int64)
        self.bin_confidence = np.zeros(ECE_BINS, dtype=np.float64)

    def add(self, pred, label, valid, confidence, block=None):
        cm = pixel_confusion(pred, label, valid)
        self.confusion += cm
        if block is not None:
            self.blocks[block] += cm
        self.boundaries += boundary_counts(pred, label, valid)
        c = confidence[valid].astype(np.float64)
        bins = np.minimum((c * ECE_BINS).astype(np.int64), ECE_BINS - 1)
        self.bin_count += np.bincount(bins, minlength=ECE_BINS)
        self.bin_correct += np.bincount(bins, weights=pred[valid] == label[valid],
                                        minlength=ECE_BINS).astype(np.int64)
        self.bin_confidence += np.bincount(bins, weights=c, minlength=ECE_BINS)

    def report(self):
        basic = summarize(self.confusion)
        boundary_scores = []
        classes = {}
        for i, name in enumerate(CLASS_NAMES, 1):
            n_pred, n_true, hit_pred, hit_true = self.boundaries[:, i-1]
            precision = ratio(hit_pred, n_pred) or 0.0
            recall = ratio(hit_true, n_true) or 0.0
            bf = (ratio(2 * precision * recall, precision + recall) or 0.0) if n_true else None
            if bf is not None:
                boundary_scores.append(bf)
            classes[name] = {
                "f1": basic["f1"][i-1], "iou": basic["iou"][i-1],
                "pa": ratio(self.confusion[i, i], self.confusion[i].sum()),
                "ua": ratio(self.confusion[i, i], self.confusion[:, i].sum()),
                "support": basic["support"][i-1], "bf1": bf,
            }
        return {
            "forest_macro_f1": basic["forest_macro_f1"], "miou": basic["miou"],
            "valid_classes": basic["valid_classes"], "valid_pixels": int(self.confusion.sum()),
            "classes": classes, "bf1": ratio(sum(boundary_scores), len(boundary_scores)),
            "ece": ratio(np.abs(self.bin_correct - self.bin_confidence).sum(), self.bin_count.sum()),
            "confusion": self.confusion.tolist(),
            "bf1_counts": {"predicted": self.boundaries[0].tolist(), "target": self.boundaries[1].tolist(),
                           "matched_prediction": self.boundaries[2].tolist(), "matched_target": self.boundaries[3].tolist()},
            "ece_counts": {"count": self.bin_count.tolist(), "correct": self.bin_correct.tolist(),
                           "confidence_sum": self.bin_confidence.tolist()},
        }


def metric_definitions():
    return {
        "confusion": "raw class IDs 0..8; rows are truth and columns prediction; V==1 only",
        "bf1": {"radius_px": BOUNDARY_RADIUS, "match_distance": "Euclidean",
                 "boundary": "4-neighbor class changes with both endpoints valid",
                 "mean": "macro over classes with ground-truth boundaries; pooled counts"},
        "ece": {"bins": ECE_BINS, "confidence": "top-1 softmax", "binning": "equal width; last bin includes 1"},
    }
