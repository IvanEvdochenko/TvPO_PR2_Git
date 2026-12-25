"""Модуль кластеризации учебной библиотеки machine_learning_lib.

Модуль добавлен в ветке feature. Реализован простой алгоритм k-средних
(k-means) без внешних зависимостей.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

Point = Sequence[float]


def _squared_distance(a: Point, b: Point) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _mean_point(points: Sequence[Point]) -> List[float]:
    if not points:
        raise ValueError("Кластер не может быть пустым")
    dimensions = len(points[0])
    return [sum(point[i] for point in points) / len(points) for i in range(dimensions)]


def kmeans(
    points: Sequence[Point],
    k: int,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> Tuple[List[List[float]], List[int]]:
    """Кластеризует точки методом k-средних.

    Возвращает центроиды кластеров и список номеров кластеров для каждой точки.
    """
    if not points:
        raise ValueError("Список точек не может быть пустым")
    if not 1 <= k <= len(points):
        raise ValueError("Число кластеров k должно быть от 1 до числа точек")

    centroids = [list(point) for point in points[:k]]
    assignments = [0] * len(points)

    for _ in range(max_iterations):
        new_assignments = [
            min(range(k), key=lambda index: _squared_distance(point, centroids[index]))
            for point in points
        ]

        new_centroids: List[List[float]] = []
        for cluster_index in range(k):
            cluster_points = [
                point for point, assigned in zip(points, new_assignments)
                if assigned == cluster_index
            ]
            if cluster_points:
                new_centroids.append(_mean_point(cluster_points))
            else:
                new_centroids.append(centroids[cluster_index])

        shift = sum(
            _squared_distance(old, new)
            for old, new in zip(centroids, new_centroids)
        ) ** 0.5

        centroid_changed = any(
            _squared_distance(old, new) > 1e-18
            for old, new in zip(centroids, new_centroids)
        )
        assignments = new_assignments
        centroids = new_centroids

        if not centroid_changed or shift <= tolerance:
            break

    return centroids, assignments

def cluster_sizes(assignments: Sequence[int]) -> dict[int, int]:
    """Возвращает размеры кластеров по списку назначений."""
    sizes: dict[int, int] = {}
    for cluster_index in assignments:
        sizes[cluster_index] = sizes.get(cluster_index, 0) + 1
    return sizes
