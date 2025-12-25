import numpy as np


class Preprocessor:

    def __init__(self):
        pass

    def fit(self, X, Y=None):
        pass

    def transform(self, X):
        pass

    def fit_transform(self, X, Y=None):
        pass


class MyOneHotEncoder(Preprocessor):
    def __init__(self, dtype=np.float64):
        super(Preprocessor).__init__()
        self.dtype = dtype

    def fit(self, X, Y=None):
        """
        param X: training objects, pandas DataFrame, shape [n_objects, n_features]
        param Y: unused
        """
        self.n_features = []
        self.features = {key: None for key in range(X.shape[1])}
        for j in range(X.shape[1]):
            elems = set()
            for i in range(X.shape[0]):
                elems.add(X.iloc[i, j])
            elems = sorted(elems)
            dict_elems = {key: np.zeros(len(elems)) for key in elems}
            for idx, key in enumerate(elems):
                dict_elems[key][idx] = 1
            self.features[j] = dict_elems
            self.n_features.append(len(elems))

    def transform(self, X):
        """
        param X: objects to transform, pandas DataFrame, shape [n_objects, n_features]
        returns: transformed objects, numpy array, shape [n_objects, |f1| + |f2| + ...]
        """
        X_transform = np.zeros((X.shape[0], sum(self.n_features)))
        for j in range(X.shape[1]):
            for i in range(X.shape[0]):
                value = X.iloc[i, j]
                X_transform[i, sum(self.n_features[:j]):sum(self.n_features[:j+1])] = self.features[j][value]
        return X_transform

    def fit_transform(self, X, Y=None):
        self.fit(X)
        return self.transform(X)

    def get_params(self, deep=True):
        return {"dtype": self.dtype}


class SimpleCounterEncoder:

    def __init__(self, dtype=np.float64):
        self.dtype = dtype

    def fit(self, X, Y):
        """
        param X: training objects, pandas-dataframe, shape [n_objects, n_features]
        param Y: target for training objects, pandas-series, shape [n_objects,]
        """
        self.features = {key: None for key in range(X.shape[1])}
        for j in range(X.shape[1]):
            elems = set()
            for i in range(X.shape[0]):
                elems.add(X.iloc[i, j])
            elems = sorted(elems)
            dict_elems = {key: np.zeros(3) for key in elems}
            self.features[j] = dict_elems
        for j in self.features:
            for key in self.features[j]:
                successes = 0
                counters = 0
                for i in range(X.shape[0]):
                    if (X.iloc[i, j] == key):
                        counters += 1
                        successes += Y.iloc[i]
                successes /= counters
                counters /= X.shape[0]
                self.features[j][key][0] = successes
                self.features[j][key][1] = counters

    def transform(self, X, a=1e-5, b=1e-5):
        """
        param X: objects to transform, pandas-dataframe, shape [n_objects, n_features]
        param a: constant for counters, float
        param b: constant for counters, float
        returns: transformed objects, numpy-array, shape [n_objects, 3 * n_features]
        """
        X_transform = np.zeros((X.shape[0], X.shape[1] * 3))
        for j in range(X.shape[1]):
            for i in range(X.shape[0]):
                value = X.iloc[i, j]
                X_transform[i, j*3:(j+1)*3] = self.features[j][value]
                X_transform[i, j*3+2] = (self.features[j][value][0] + a) / (self.features[j][value][1] + b)
        return X_transform

    def fit_transform(self, X, Y, a=1e-5, b=1e-5):
        self.fit(X, Y)
        return self.transform(X, a, b)

    def get_params(self, deep=True):
        return {"dtype": self.dtype}


def group_k_fold(size, n_splits=3, seed=1):
    idx = np.arange(size)
    np.random.seed(seed)
    idx = np.random.permutation(idx)
    n_ = size // n_splits
    for i in range(n_splits - 1):
        yield idx[i * n_: (i + 1) * n_], np.hstack((idx[:i * n_], idx[(i + 1) * n_:]))
    yield idx[(n_splits - 1) * n_:], idx[:(n_splits - 1) * n_]


class FoldCounters:

    def __init__(self, n_folds=3, dtype=np.float64):
        self.dtype = dtype
        self.n_folds = n_folds

    def fit(self, X, Y, seed=1):
        """
        param X: training objects, pandas-dataframe, shape [n_objects, n_features]
        param Y: target for training objects, pandas-series, shape [n_objects,]
        param seed: random seed, int
        """
        np.random.seed(seed)
        self.idx_folds = []
        for test, train in group_k_fold(X.shape[0], self.n_folds, seed):
            encoder = SimpleCounterEncoder()
            encoder.fit(X.iloc[train], Y.iloc[train])
            self.idx_folds.append((encoder, test))

    def transform(self, X, a=1e-5, b=1e-5):
        """
        param X: objects to transform, pandas-dataframe, shape [n_objects, n_features]
        param a: constant for counters, float
        param b: constant for counters, float
        returns: transformed objects, numpy-array, shape [n_objects, 3 * n_features]
        """
        data = []
        for encoder, test in self.idx_folds:
            transformed_fold = encoder.transform(X.iloc[test], a, b)
            transformed_fold_idx = np.hstack([transformed_fold, test.reshape(-1, 1)])
            data.append(transformed_fold_idx)
        data = np.vstack(data)
        sorted_data = data[data[:, -1].argsort()]
        return sorted_data[:, :-1]

    def fit_transform(self, X, Y, a=1e-5, b=1e-5):
        self.fit(X, Y)
        return self.transform(X, a, b)


def weights(x, y):
    """
    param x: training set of one feature, numpy-array, shape [n_objects,]
    param y: target for training objects, numpy-array, shape [n_objects,]
    returns: optimal weights, numpy-array, shape [|x unique values|,]
    """
    unique = sorted(set(x))
    dict = {key: [0, 0] for key in unique}
    for i in range(len(x)):
        dict[x[i]][0] += 1
        if (y[i] == 1):
            dict[x[i]][1] += 1
    w = []
    for key in dict:
        w.append(dict[key][1]/dict[key][0])
    return np.array(w)
