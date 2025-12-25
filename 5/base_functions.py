from typing import List
from copy import deepcopy


def get_part_of_array(X: List[List[float]]) -> List[List[float]]:
    """
    X - двумерный массив вещественных чисел размера n x m. Гарантируется что m >= 500
    Вернуть: двумерный массив, состоящий из каждого 4го элемента по оси размерности n 
    и c 120 по 500 c шагом 5 по оси размерности m
    """
    return [row[120:500:5] for row in X[::4]]

                





def sum_non_neg_diag(X: List[List[int]]) -> int:
    """
    Вернуть  сумму неотрицательных элементов на диагонали прямоугольной матрицы X. 
    Если неотрицательных элементов на диагонали нет, то вернуть -1
    """
    sum = 0
    flag = 0
    for i in range(min(len(X), len(X[0]))):
        if (X[i][i] >= 0): 
            flag = 1
            sum += X[i][i]
    if (flag): return sum
    return  -1



    


def replace_values(X: List[List[float]]) -> List[List[float]]:
    """
    X - двумерный массив вещественных чисел размера n x m.
    По каждому столбцу нужно почитать среднее значение M.
    В каждом столбце отдельно заменить: значения, которые < 0.25M или > 1.5M на -1
    Вернуть: двумерный массив, копию от X, с измененными значениями по правилу выше
    """
    average = []
    Y = [row[:] for row in X]
    n = len(X)
    m = len(X[0])
    for i in range(m):
        sum = 0
        for j in range(n):
            sum += X[j][i]
        average.append(sum / n)
    for i in range(n):
        for j in range(m):
            if ((X[i][j] < 0.25 * average[j]) or (X[i][j] > 1.5 * average[j])): Y[i][j] = -1
    return Y
    


    
