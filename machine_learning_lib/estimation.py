"""Модуль оценки качества моделей учебной библиотеки machine_learning_lib.

Модуль добавлен в ветке release. Содержит функции оценивания регрессии
и классификации, а также разбиения выборки на фолды.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Коэффициент детерминации R^2 для регрессии."""
    if len(y_true) != len(y_pred):
        raise ValueError("Длины y_true и y_pred должны совпадать")
    if not y_true:
        raise ValueError("Списки значений не могут быть пустыми")
    mean_true = sum(y_true) / len(y_true)
    total_sum_squares = sum((value - mean_true) ** 2 for value in y_true)
    if total_sum_squares == 0:
        return 1.0 if list(y_true) == list(y_pred) else 0.0
    residual_sum_squares = sum((true - pred) ** 2 for true, pred in zip(y_true, y_pred))
    return 1.0 - residual_sum_squares / total_sum_squares


def kfold_indices(n_samples: int, n_splits: int = 5) -> Iterator[Tuple[List[int], List[int]]]:
    """Генерирует индексы обучающей и валидационной частей для k-fold CV."""
    if n_splits < 2:
        raise ValueError("Число фолдов должно быть не меньше двух")
    if n_samples < n_splits:
        raise ValueError("Число объектов меньше числа фолдов")
    indices = list(range(n_samples))
    fold_sizes = [n_samples // n_splits + (1 if i < n_samples % n_splits else 0) for i in range(n_splits)]
    start = 0
    for fold_size in fold_sizes:
        stop = start + fold_size
        validation = indices[start:stop]
        train = indices[:start] + indices[stop:]
        yield train, validation
        start = stop


def estimate_parameters(values: Sequence[float]) -> dict[str, float]:
    """Возвращает базовые выборочные оценки: среднее, дисперсию и медиану."""
    if not values:
        raise ValueError("Передан пустой список значений")
    n = len(values)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / n
    sorted_values = sorted(values)
    middle = n // 2
    median = sorted_values[middle] if n % 2 else (sorted_values[middle - 1] + sorted_values[middle]) / 2
    return {
        "mean": mean,
        "variance": variance,
        "std": variance ** 0.5,
        "median": median,
    }

def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Средняя абсолютная ошибка (MAE) прогноза регрессии."""
    if len(y_true) != len(y_pred):
        raise ValueError("Длины y_true и y_pred должны совпадать")
    if not y_true:
        raise ValueError("Списки значений не могут быть пустыми")
    return sum(abs(true - pred) for true, pred in zip(y_true, y_pred)) / len(y_true)
