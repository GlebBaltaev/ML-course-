import numpy as np


def evaluate_measures(sample):
    if len(sample) == 0:
        return {"gini": 0.0, "entropy": 0.0, "error": 0.0}
    unique, counts = np.unique(sample, return_counts=True)
    total = len(sample)
    probabilities = counts / total
    gini = 1 - np.sum(probabilities ** 2)
    entropy = -np.sum(probabilities * np.log(probabilities, where=(probabilities > 0)))  # на всякий случай where
    error = 1 - np.max(probabilities)
    measures = {'gini': gini, 'entropy': entropy, 'error': error}
    return measures
