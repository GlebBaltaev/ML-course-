from collections import Counter
from typing import List


def are_multisets_equal(x: List[int], y: List[int]) -> bool:
    """
    Проверить, задают ли два вектора одно и то же мультимножество.
    """
    return sorted(x) == sorted(y)


def max_prod_mod_3(x: List[int]) -> int:
    """
    Вернуть максимальное прозведение соседних элементов в массиве x, 
    таких что хотя бы один множитель в произведении делится на 3.
    Если таких произведений нет, то вернуть -1.
    """
    max = -1
    for i in range (len(x) - 1):
        if (x[i] * x[i+1] > max) and (x[i] % 3 == 0 or x[i+1] % 3 == 0): max = x[i] * x[i + 1]
    return max


def convert_image(image: List[List[List[float]]], weights: List[float]) -> List[List[float]]:
    """
    Сложить каналы изображения с указанными весами.
    """
    sum_channel = []
    for x in range(len(image[0][0])):
        channel = []
        for y in range(len(image)):
            elem = []
            for z in range(len(image[0])):
                elem.append(image[y][z][x] * weights[x])
            channel.append(elem)
        if not sum_channel:
            sum_channel = channel.copy()
        else:
            for i in range(len(sum_channel)):
                for j in range(len(sum_channel[0])):
                    sum_channel[i][j] += channel[i][j]
    return sum_channel


    


def rle_scalar(x: List[List[int]], y:  List[List[int]]) -> int:
    """
    Найти скалярное произведение между векторами x и y, заданными в формате RLE.
    В случае несовпадения длин векторов вернуть -1.
    """
    X_norm = []
    Y_norm = []
    ans = 0
    for el in x:
        for _ in range(el[1]):
            X_norm.append(el[0])
    for el in y:
        for _ in range(el[1]):
            Y_norm.append(el[0])
    if len(X_norm) != len(Y_norm): return -1
    for i in range(len(X_norm)):
        ans += X_norm[i] * Y_norm[i]
    return ans


      


def cosine_distance(X: List[List[float]], Y: List[List[float]]) -> List[List[float]]:
    """
    Вычислить матрицу косинусных расстояний между объектами X и Y. 
    В случае равенства хотя бы одно из двух векторов 0, косинусное расстояние считать равным 1.
    """
    M = [[0 for _ in range(len(Y))] for _ in range(len(X))]
    for i in range(len(X)):
        for j in range(len(Y)):
            if all(x == 0 for x in X[i]) or all(y == 0 for y in Y[j]):
                M[i][j] = 1
            else:
                scalar = 0
                norm_x = 0
                norm_y = 0
                for k in range(len(X[i])):
                    scalar += X[i][k] * Y[j][k]
                    norm_x += X[i][k] * X[i][k]
                    norm_y += Y[j][k] * Y[j][k]
                norm_x = norm_x ** 0.5
                norm_y = norm_y ** 0.5
                M[i][j] = scalar / (norm_x * norm_y)

    return M
    
