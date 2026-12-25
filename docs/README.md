# machine_learning_lib

Учебная библиотека простых алгоритмов машинного обучения, созданная в рамках
практической работы №2 по дисциплине «Технологии внедрения программного обеспечения».

## Структура проекта

```
machine_learning_lib/
├── classification.py   # базовые классификаторы и метрика accuracy
├── regression.py       # парная линейная регрессия (МНК)
└── docs/
    └── README.md       # описание проекта
```

В ветке `develop` добавляется модуль `compute.py` с вычислительными утилитами,
в ветке `feature` — модуль `clustering.py` с алгоритмом кластеризации,
в ветке `release` — модуль `estimation.py` с оценкой качества моделей.

## Пример использования

```python
from machine_learning_lib.regression import linear_regression_fit

slope, intercept = linear_regression_fit([1, 2, 3], [2, 4, 6])
print(slope, intercept)  # 2.0 0.0
```

## Ветка develop

В ветке `develop` добавлен модуль `machine_learning_lib/compute.py`:
min-max нормализация и стандартизация признаков, разбиение выборки на
обучающую и тестовую части, скалярное произведение векторов и скользящее среднее.

## Ветка release

В ветке `release` добавлен модуль `machine_learning_lib/estimation.py`:
коэффициент детерминации R^2, генерация индексов k-fold, выборочные оценки
параметров распределения и средняя абсолютная ошибка MAE.
