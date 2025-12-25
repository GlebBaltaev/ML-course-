import numpy as np
import typing
from collections import defaultdict


def kfold_split(num_objects: int,
                num_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split [0, 1, ..., num_objects - 1] into equal num_folds folds
       (last fold can be longer) and returns num_folds train-val
       pairs of indexes.

    Parameters:
    num_objects: number of objects in train set
    num_folds: number of folds for cross-validation split

    Returns:
    list of length num_folds, where i-th element of list
    contains tuple of 2 numpy arrays, he 1st numpy array
    contains all indexes without i-th fold while the 2nd
    one contains i-th fold
    """
    fold_size = np.full(num_folds, num_objects // num_folds, dtype=int)
    fold_size[-1] += num_objects % num_folds
    number_of_object = np.arange(num_objects)
    res = []
    offset = 0
    for size in fold_size:
        test = number_of_object[offset:offset + size]
        train = np.concatenate([number_of_object[:offset], number_of_object[offset + size:]])
        res.append((train, test))
        offset += size
    return res


def knn_cv_score(X: np.ndarray, y: np.ndarray, parameters: dict[str, list],
                 score_function: callable,
                 folds: list[tuple[np.ndarray, np.ndarray]],
                 knn_class: object) -> dict[str, float]:
    """Takes train data, counts cross-validation score over
    grid of parameters (all possible parameters combinations)

    Parameters:
    X: train set
    y: train labels
    parameters: dict with keys from
        {n_neighbors, metrics, weights, normalizers}, values of type list,
        parameters['normalizers'] contains tuples (normalizer, normalizer_name)
        see parameters example in your jupyter notebook

    score_function: function with input (y_true, y_predict)
        which outputs score metric
    folds: output of kfold_split
    knn_class: class of knn model to fit

    Returns:
    dict: key - tuple of (normalizer_name, n_neighbors, metric, weight),
    value - mean score over all folds
    """
    res = {}
    for n in parameters['n_neighbors']:
        for m in parameters['metrics']:
            for w in parameters['weights']:
                for norm in parameters['normalizers']:
                    normalizer, normalizer_name = norm
                    score = []
                    for train_i, test_i in folds:
                        train_x, test_x, train_y, test_y = X[train_i], X[test_i], y[train_i], y[test_i]
                        if normalizer:
                            normalizer.fit(train_x)
                            train_x, test_x = normalizer.transform(train_x), normalizer.transform(test_x)
                        model = knn_class(n_neighbors=n, metric=m, weights=w)
                        model.fit(train_x, train_y)
                        predict_y = model.predict(test_x)
                        score.append(score_function(test_y, predict_y))
                    res[(normalizer_name, n, m, w)] = np.mean(score)
    return res
