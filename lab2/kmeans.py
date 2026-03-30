import math
import sys
from collections import namedtuple
import random

import matplotlib.pyplot as plt
import time
import tracemalloc
from typing import List
import numpy as np

City = namedtuple('City', ['name', 'x', 'y'])

def measure_algorithm_time(cities: List[City], k: int):
    """
    Измеряет время выполнения алгоритма кластеризации и использование памяти.
    
    Args:
        cities: Список городов
        k: Количество кластеров
    
    Returns:
        tuple: (время выполнения в секундах, пиковое использование памяти в KB, кластеры)
    """
    # Начинаем измерение памяти
    tracemalloc.start()
    
    # Засекаем время начала выполнения алгоритма
    start_time = time.perf_counter()  # Используем perf_counter для более точного измерения
    
    # Выполняем алгоритм кластеризации
    clusters = make_clusters_kmeans(cities, k)
    
    # Засекаем время окончания выполнения алгоритма
    end_time = time.perf_counter()
    
    # Получаем пиковое использование памяти
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    # Вычисляем время выполнения
    execution_time = end_time - start_time
    
    return execution_time, peak / 1024, clusters  # возвращаем память в KB


def visualize_clusters(cities: List[City], clusters: List[List[int]], 
                      title: str = "Кластеризация городов"):
    """
    Визуализирует кластеры городов на плоскости.
    
    Args:
        cities: Список городов
        clusters: Список кластеров (каждый кластер - список индексов городов)
        title: Заголовок графика
    """
    # Создаем фигуру
    plt.figure(figsize=(12, 8))
    
    # Генерируем цвета для кластеров
    colors = plt.cm.tab20(np.linspace(0, 1, len(clusters)))
    
    # Рисуем каждый кластер
    for cluster_idx, cluster in enumerate(clusters):
        if not cluster:
            continue
            
        # Получаем координаты городов в кластере
        x_coords = [cities[idx].x for idx in cluster]
        y_coords = [cities[idx].y for idx in cluster]
        names = [cities[idx].name for idx in cluster]
        
        # Рисуем точки кластера
        plt.scatter(x_coords, y_coords, c=[colors[cluster_idx]], 
                   s=100, label=f'Кластер {cluster_idx + 1}', alpha=0.7)
        
        # Подписываем города
        for i, (x, y, name) in enumerate(zip(x_coords, y_coords, names)):
            plt.annotate(name, (x, y), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8, alpha=0.8)
        
        # Рисуем центр кластера (среднюю точку)
        if len(cluster) > 1:
            center_x = sum(x_coords) / len(cluster)
            center_y = sum(y_coords) / len(cluster)
            plt.scatter(center_x, center_y, c=[colors[cluster_idx]], 
                       marker='*', s=200, edgecolors='black', linewidth=2)
    
    # Настраиваем график
    plt.xlabel('X координата')
    plt.ylabel('Y координата')
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.show()
    
def print_algorithm_metrics(execution_time: float, peak_memory_kb: float, 
                           cities: List[City], clusters: List[List[int]]):
    """
    Выводит метрики производительности алгоритма.
    
    Args:
        execution_time: Время выполнения алгоритма в секундах
        peak_memory_kb: Пиковое использование памяти в KB
        cities: Список городов
        clusters: Список кластеров
    """
    print("\n" + "="*60)
    print("МЕТРИКИ ПРОИЗВОДИТЕЛЬНОСТИ АЛГОРИТМА")
    print("="*60)
    print(f"Время выполнения алгоритма кластеризации: {execution_time:.6f} секунд")
    print(f"Пиковое использование памяти: {peak_memory_kb:.2f} KB")
    print(f"Всего городов: {len(cities)}")
    print(f"Количество кластеров: {len(clusters)}")
    
    # Статистика по кластерам
    print("\nСТАТИСТИКА ПО КЛАСТЕРАМ:")
    for i, cluster in enumerate(clusters):
        if cluster:
            print(f"Кластер {i+1}: {len(cluster)} городов")
    
    # Дополнительная информация о сложности
    n = len(cities)
    print(f"\nОЦЕНКА СЛОЖНОСТИ:")
    print(f"Размер входных данных (n): {n}")
    print(f"Теоретическая сложность: O(n × k * max_iterations) для алгоритма kmeans")

def parse_city_line(line):
    """Parse a single line into a City. Returns None for blank/malformed lines."""
    stripped = line.strip()
    if not stripped:
        return None
    parts = stripped.split()
    if len(parts) != 3:
        print(f"Warning: skipping malformed line: {line.rstrip()}", file=sys.stderr)
        return None
    name = parts[0]
    try:
        x = float(parts[1])
        y = float(parts[2])
    except ValueError:
        print(f"Warning: skipping malformed line: {line.rstrip()}", file=sys.stderr)
        return None
    return City(name, x, y)


def read_cities(filepath):
    """Read cities from a file. Raises FileNotFoundError if file is missing."""
    cities = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            city = parse_city_line(line)
            if city is not None:
                cities.append(city)
    return cities


def find_optimal_k_elbow_method(cities: List[City], max_k: int = 10) -> int:
    """
    Метод локтя для нахождения оптимального количества кластеров.
    Возвращает k, при котором наблюдается наибольшее уменьшение инерции.
    """
    if len(cities) <= 2:
        return len(cities)

    inertias = []
    k_range = range(1, max_k + 1)

    for k in k_range:
        clusters = make_clusters_kmeans(cities, k)
        # Считаем инерцию (сумму квадратов расстояний до центроидов)
        inertia = 0.0
        for cluster in clusters:
            if not cluster:
                continue
            cx = sum(cities[i].x for i in cluster) / len(cluster)
            cy = sum(cities[i].y for i in cluster) / len(cluster)
            for i in cluster:
                inertia += (cities[i].x - cx) ** 2 + (cities[i].y - cy) ** 2
        inertias.append(inertia)

    # Находим "локоть" — точку с максимальным изменением скорости убывания
    if len(inertias) <= 2:
        return 1

    # Метод: максимальное расстояние от точки до прямой между первой и последней точками
    x1, y1 = 1, inertias[0]
    x2, y2 = max_k, inertias[-1]

    max_dist = -1
    optimal_k = 2

    for i in range(1, len(inertias) - 1):
        xi, yi = i + 1, inertias[i]
        # Расстояние от точки до прямой (x1,y1)-(x2,y2)
        num = abs((y2 - y1) * xi - (x2 - x1) * yi + x2 * y1 - y2 * x1)
        den = math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
        if den == 0:
            continue
        dist = num / den
        if dist > max_dist:
            max_dist = dist
            optimal_k = i + 1

    print(f"Оптимальное количество кластеров (метод локтя): {optimal_k}")
    return optimal_k


def make_clusters_kmeans(cities: List[City], k: int, max_iterations: int = 100):
    """
    Кластеризация методом K-means.
    Возвращает список кластеров, где каждый кластер — список индексов городов.
    """
    n = len(cities)
    if k <= 0:
        return []
    if k >= n:
        return [[i] for i in range(n)]

    # Инициализация центроидов случайным выбором k городов (k-means++)
    indices = list(range(n))
    first = random.randint(0, n - 1)
    centroids = [(cities[first].x, cities[first].y)]

    for _ in range(1, k):
        # Для каждой точки — минимальное расстояние до ближайшего центроида
        dists = []
        for i in range(n):
            min_d = min((cities[i].x - cx) ** 2 + (cities[i].y - cy) ** 2
                        for cx, cy in centroids)
            dists.append(min_d)
        total = sum(dists)
        if total == 0:
            # Все точки совпадают с центроидами — выбираем случайно
            idx = random.randint(0, n - 1)
        else:
            # Выбираем с вероятностью пропорциональной квадрату расстояния
            r = random.random() * total
            cumulative = 0
            idx = 0
            for i, d in enumerate(dists):
                cumulative += d
                if cumulative >= r:
                    idx = i
                    break
        centroids.append((cities[idx].x, cities[idx].y))

    # Итеративный процесс
    for _ in range(max_iterations):
        # Назначаем каждый город ближайшему центроиду
        clusters = [[] for _ in range(k)]
        for i in range(n):
            best_cluster = 0
            best_dist = float('inf')
            for j, (cx, cy) in enumerate(centroids):
                d = (cities[i].x - cx) ** 2 + (cities[i].y - cy) ** 2
                if d < best_dist:
                    best_dist = d
                    best_cluster = j
            clusters[best_cluster].append(i)

        # Пересчитываем центроиды
        new_centroids = []
        for j in range(k):
            if clusters[j]:
                cx = sum(cities[i].x for i in clusters[j]) / len(clusters[j])
                cy = sum(cities[i].y for i in clusters[j]) / len(clusters[j])
                new_centroids.append((cx, cy))
            else:
                # Пустой кластер — оставляем старый центроид
                new_centroids.append(centroids[j])

        # Проверяем сходимость
        if new_centroids == centroids:
            break
        centroids = new_centroids

    return clusters

def print_clusters(clusters, cities):
    """
    Печатает кластеры в требуемом формате.
    :param clusters: Список кластеров (каждый кластер - список индексов городов)
    :param cities: Список городов
    """
    result = []
    for cluster in clusters:
        if cluster:  # Проверяем, что кластер не пустой
            city_names = [cities[idx].name for idx in cluster]
            result.append(city_names)
    print(result)

def main():
    if len(sys.argv) < 2:
        filepath = "cities.txt"
    else:
        filepath = sys.argv[1]

    try:
        cities = read_cities(filepath)
    except FileNotFoundError:
        print(f"Error: file not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    if not cities:
        print("Error: no cities found in the file.", file=sys.stderr)
        sys.exit(1)

    print("\n=== ВЫПОЛНЕНИЕ АЛГОРИТМА КЛАСТЕРИЗАЦИИ ===")

    # Находим оптимальное k с помощью метода локтя
    optimal_k = find_optimal_k_elbow_method(cities, max_k=min(10, len(cities)))

    # Измеряем время выполнения алгоритма и получаем кластеры
    execution_time, peak_memory, clusters = measure_algorithm_time(cities, optimal_k)
    
    # Выводим метрики алгоритма
    print_algorithm_metrics(execution_time, peak_memory, cities, clusters)
    
    # Визуализируем результаты
    print("\n=== ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ===")
    visualize_clusters(cities, clusters, f"Кластеризация городов (k={optimal_k})")
    
    # Выводим кластеры в консоль
    print("\n=== РЕЗУЛЬТИРУЮЩИЕ КЛАСТЕРЫ ===")
    print_clusters(clusters, cities)

if __name__ == "__main__":
    main()