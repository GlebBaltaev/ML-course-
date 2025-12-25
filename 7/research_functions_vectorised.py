import numpy as np


def are_multisets_equal(x: np.ndarray, y: np.ndarray) -> bool:
    """
    Проверить, задают ли два вектора одно и то же мультимножество.
    """
    x_count = np.bincount(x)
    y_count = np.bincount(y)
    return np.array_equal(x_count, y_count)
    


def max_prod_mod_3(x: np.ndarray) -> int:
    """
    Вернуть максимальное прозведение соседних элементов в массиве x, 
    таких что хотя бы один множитель в произведении делится на 3.
    Если таких произведений нет, то вернуть -1.
    """
    divisible_by_3 = (x % 3 == 0)
    multiplication = x[1:] * x[:-1]
    filtered_products = multiplication[divisible_by_3[:-1] | divisible_by_3[1:]]
    if len(filtered_products) == 0:
        return -1
    return np.max(filtered_products)


def convert_image(image: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Сложить каналы изображения с указанными весами.
    """
    return np.sum(image * weights, axis=2)


def rle_scalar(x: np.ndarray, y: np.ndarray) -> int:
    """
    Найти скалярное произведение между векторами x и y, заданными в формате RLE.
    В случае несовпадения длин векторов вернуть -1.
    """
    if np.sum(x[:, 1]) != np.sum(y[:, 1]):
        return -1
    X = np.repeat(x[:, 0], x[: , 1])   
    Y = np.repeat(y[:, 0], y[: , 1])
    return np.dot(X,Y)



def cosine_distance(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Вычислить матрицу косинусных расстояний между объектами X и Y.
    В случае равенства хотя бы одно из двух векторов 0, косинусное расстояние считать равным 1.
    """
    X_norms = np.linalg.norm(X, axis=1)
    Y_norms = np.linalg.norm(Y, axis=1)
    dot = np.dot(X, Y.T)
    norms = np.outer(X_norms, Y_norms)
    dot[norms==0] = 1
    norms[norms==0] = 1
    cos_dist = dot/norms
    return cos_dist