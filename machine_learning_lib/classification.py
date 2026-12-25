"""Модуль классификации учебной библиотеки machine_learning_lib.

Реализованы простые методы классификации без внешних зависимостей:
- класс MajorityClassifier — присваивает объекту самый частый класс;
- функция accuracy — доля правильных ответов.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence


class MajorityClassifier:
    """Классификатор, предсказывающий самый частый класс обучающей выборки."""

    def __init__(self) -> None:
        self._majority_class: int | None = None

    def fit(self, y: Sequence[int]) -> "MajorityClassifier":
        """Обучается на векторе меток y и запоминает самый частый класс."""
        if not y:
            raise ValueError("Обучающая выборка не может быть пустой")
        self._majority_class = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        """Возвращает предсказание для каждого объекта из X."""
        if self._majority_class is None:
            raise RuntimeError("Сначала вызовите fit()")
        return [self._majority_class for _ in X]


def accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Считает долю правильных ответов."""
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("Длины списков истинных и предсказанных меток не совпадают")
    if not y_true_list:
        raise ValueError("Списки меток не могут быть пустыми")
    correct = sum(1 for true, pred in zip(y_true_list, y_pred_list) if true == pred)
    return correct / len(y_true_list)
