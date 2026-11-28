"""Scores that tell the trigger how unusual an event is."""
import numpy as np


def anomaly_score(original, copy):
    """Mean squared error between one event and its copy (both lists of numbers)."""
    return np.mean((original - copy) ** 2)


def threshold_at_fpr(background_scores, fpr):
    """Threshold that lets a fraction `fpr` of background through."""
    return np.quantile(background_scores, 1 - fpr)


def efficiency(scores, threshold):
    """Fraction of events with a score above the threshold."""
    return np.mean(scores > threshold)


if __name__ == "__main__":
    original = np.array([10, 6, 2])
    print("M:", anomaly_score(original, np.array([9, 6, 3])))
    print("N:", anomaly_score(original, np.array([4, 8, 2])))
