from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVR, SVR
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_digits
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import numpy as np
import os


np.random.seed(1)


class PotentialTransformer:
    """
    A potential transformer.

    This class is used to convert the potential's 2d matrix to 1d vector of features.
    """

    def fit(self, x, y):
        """
        Build the transformer on the training set.
        :param x: list of potential's 2d matrices
        :param y: target values (can be ignored)
        :return: trained transformer
        """
        return self

    def fit_transform(self, x, y):
        """
        Build the transformer on the training set and return the transformed dataset (1d vectors).
        :param x: list of potential's 2d matrices
        :param y: target values (can be ignored)
        :return: transformed potentials (list of 1d vectors)
        """
        return self.transform(x)

    def transform(self, x):
        """
        Transform the list of potential's 2d matrices with the trained transformer.
        :param x: list of potential's 2d matrices
        :return: transformed potentials (list of 1d vectors)
        """
        for X in x:
            X -= 20
            for i in range(256):
                nonull = np.nonzero(X[i])
                if len(nonull[0]):
                    lenth = len(nonull[0])
                    v = np.copy(X[i][nonull[0][0]: nonull[0][-1] + 1])
                    X[i] = np.zeros(256)
                    for j in range(lenth):
                        X[i][128 - lenth//2 + j] = v[j]
            X = X.T
            for i in range(256):
                nonull = np.nonzero(X[i])
                if len(nonull[0]):
                    lenth = len(nonull[0])
                    v = np.copy(X[i][nonull[0][0]: nonull[0][-1] + 1])
                    X[i] = np.zeros(256)
                    for j in range(lenth):
                        X[i][127 - lenth//2 + j] = v[j]
            X = X.T
        return x.reshape((x.shape[0], -1))


def load_dataset(data_dir):
    """
    Read potential dataset.

    This function reads dataset stored in the folder and returns three lists
    :param data_dir: the path to the potential dataset
    :return:
    files -- the list of file names
    np.array(X) -- the list of potential matrices (in the same order as in files)
    np.array(Y) -- the list of target value (in the same order as in files)
    """
    files, X, Y = [], [], []
    for file in sorted(os.listdir(data_dir)):
        potential = np.load(os.path.join(data_dir, file))
        files.append(file)
        X.append(potential["data"])
        Y.append(potential["target"])
    return files, np.array(X), np.array(Y)


def train_model_and_predict(train_dir, test_dir):
    _, X_train, Y_train = load_dataset(train_dir)
    test_files, X_test, _ = load_dataset(test_dir)
    # it's suggested to modify only the following line of this function
    st = StackingRegressor([
        ('l', LinearSVR(max_iter=10000)),
        ('svr', SVR(
          epsilon=3.5,
          C=0.3,
          degree=3,
          kernel='poly',
          gamma='auto')),
        ('rf', RandomForestRegressor(
          n_estimators=30,
          max_depth=40,
          min_samples_split=5,
          max_features='log2')),
                              ])
    regressor = Pipeline([('vectorizer', PotentialTransformer()), ('stack', st)])
    regressor.fit(X_train, Y_train)
    predictions = regressor.predict(X_test)
    return {file: value for file, value in zip(test_files, predictions)}
