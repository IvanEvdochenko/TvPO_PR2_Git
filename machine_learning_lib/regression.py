"""Модуль линейной регрессии учебной библиотеки machine_learning_lib.

Реализован метод наименьших квадратов для парной линейной регрессии:
y = slope * x + intercept.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple


def _mean(values: Iterable[float]) -> float:
    values_list = list(values)
    if not values_list:
        raise ValueError("Передан пустой список значений")
    return sum(values_list) / len(values_list)


def linear_regression_fit(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Находит коэффициенты (slope, intercept) методом наименьших квадратов."""
    if len(x) != len(y):
        raise ValueError("Длины x и y должны совпадать")
    if len(x) < 2:
        raise ValueError("Для построения регрессии нужно минимум две точки")

    x_mean = _mean(x)
    y_mean = _mean(y)

    numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    denominator = sum((xi - x_mean) ** 2 for xi in x)
    if denominator == 0:
        raise ValueError("Все значения x одинаковы — наклон не определён")

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return slope, intercept


def linear_regression_predict(x: Iterable[float], slope: float, intercept: float) -> list[float]:
    """Возвращает предсказанные значения модели."""
    return [slope * xi + intercept for xi in x]


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Среднеквадратичная ошибка модели."""
    if len(y_true) != len(y_pred):
        raise ValueError("Длины y_true и y_pred должны совпадать")
    if not y_true:
        raise ValueError("Списки значений не могут быть пустыми")
    return sum((true - pred) ** 2 for true, pred in zip(y_true, y_pred)) / len(y_true)
