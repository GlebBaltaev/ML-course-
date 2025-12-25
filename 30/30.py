import numpy as np
import sklearn
import sklearn.metrics


def silhouette_score(x, labels):
    """
    :param np.ndarray x: Непустой двумерный массив векторов-признаков
    :param np.ndarray labels: Непустой одномерный массив меток объектов
    :return float: Коэффициент силуэта для выборки x с метками labels
    """
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    if len(unique_labels) == 1:
        return 0.0

    distances = sklearn.metrics.pairwise_distances(x)
    n = len(labels)

    # Precompute cluster indices and sizes
    cluster_indices = {label: np.where(labels == label)[0] for label in unique_labels}
    cluster_sizes = {label: len(indices) for label, indices in cluster_indices.items()}

    # Precompute sum of distances for each cluster
    sum_distances = {}
    for label in unique_labels:
        sum_distances[label] = distances[:, cluster_indices[label]].sum(axis=1)

    total_silhouette = 0.0

    for i in range(n):
        label = labels[i]
        cluster_size = cluster_sizes[label]
        if cluster_size == 1:
            continue

        # Calculate s_i
        s_i = (sum_distances[label][i] - distances[i, i]) / (cluster_size - 1)

        # Calculate d_i
        other_labels = [cur_label for cur_label in unique_labels if cur_label != label]
        means = [
            sum_distances[cur_label][i] / cluster_sizes[cur_label]
            for cur_label in other_labels
        ]
        d_i = np.min(means)

        # Compute silhouette for current point
        maxim = max(s_i, d_i)
        sil_i = (d_i - s_i) / maxim if maxim != 0 else 0.0

        total_silhouette += sil_i

    return total_silhouette / n


def bcubed_score(true_labels, predicted_labels):
    same_true = true_labels[:, None] == true_labels
    same_pred = predicted_labels[:, None] == predicted_labels
    correctness = same_true & same_pred

    correct_in_cluster = correctness.sum(axis=1)
    pred_cluster_size = same_pred.sum(axis=1)
    true_cluster_size = same_true.sum(axis=1)

    precision = np.mean(correct_in_cluster / pred_cluster_size)
    recall = np.mean(correct_in_cluster / true_cluster_size)

    if (precision + recall) == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)
