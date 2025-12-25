import numpy as np
import typing


class MinMaxScaler:
    def fit(self, data: np.ndarray) -> None:
        self.MinElems = np.min(data, axis=0)
        self.MaxElems = np.max(data, axis=0)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.MinElems) / (self.MaxElems - self.MinElems)


class StandardScaler:
    def fit(self, data: np.ndarray) -> None:
        self.M = np.mean(data, axis=0)
        self.D = np.std(data, axis=0)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.M) / self.D
