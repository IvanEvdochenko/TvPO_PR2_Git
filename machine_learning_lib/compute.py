"""Вычислительные утилиты учебной библиотеки machine_learning_lib.

Модуль добавлен в ветке develop. Содержит вспомогательные функции для
нормализации признаков и расчёта базовых статистик.
"""

from __future__ import annotations

from typing import Sequence, List


def normalize(values: Sequence[float]) -> List[float]:
    """Приводит значения к диапазону [0, 1] (min-max нормализация)."""
    if not values:
        raise ValueError("Передан пустой список значений")
    minimum = min(values)
    maximum = max(values)
    if maximum == minimum:
        return [0.0 for _ in values]
    return [(value - minimum) / (maximum - minimum) for value in values]


def standardize(values: Sequence[float]) -> List[float]:
    """Стандартизация значений (нулевое среднее, единичная дисперсия)."""
    if not values:
        raise ValueError("Передан пустой список значений")
    n = len(values)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / n
    if variance == 0:
        return [0.0 for _ in values]
    std = variance ** 0.5
    return [(value - mean) / std for value in values]


def train_test_split(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    test_size: float = 0.2,
) -> tuple[list, list, list, list]:
    """Делит выборку на обучающую и тестовую части без перемешивания."""
    if len(X) != len(y):
        raise ValueError("Длины X и y должны совпадать")
    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть в диапазоне (0, 1)")
    split_index = int(len(X) * (1 - test_size))
    return list(X[:split_index]), list(X[split_index:]), list(y[:split_index]), list(y[split_index:])

def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Скалярное произведение двух векторов одинаковой длины."""
    if len(a) != len(b):
        raise ValueError("Векторы должны быть одинаковой длины")
    return sum(x * y for x, y in zip(a, b))

def moving_average(values: Sequence[float], window: int) -> List[float]:
    """Скользящее среднее по окну window."""
    if window < 1:
        raise ValueError("Размер окна должен быть положительным")
    if window > len(values):
        return []
    return [
        sum(values[index:index + window]) / window
        for index in range(len(values) - window + 1)
    ]
