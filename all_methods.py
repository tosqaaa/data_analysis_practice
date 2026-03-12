import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# ДОПОЛНИТЕЛЬНЫЙ МАТЕМАТИЧЕСКИЙ АППАРАТ
# ==========================================

def euclidean_distance(a, b):
    """
    Евклидово расстояние (L2-норма).
    Основная логика: Вычисляет длину кратчайшего пути между двумя точками в n-мерном пространстве.
    Математика: d(p, q) = sqrt(sum_{i=1}^n (p_i - q_i)^2)
    """
    return np.sqrt(np.sum((a - b) ** 2))

def pca_math(X, n_components=2):
    """
    Метод Главных Компонент (PCA) с нуля.
    Основная логика: Снижение размерности данных с минимальной потерей информации (дисперсии).
    Мы ищем новые ортогональные оси, вдоль которых данные имеют наибольший разброс.
    """
    n_samples = X.shape[0]
    
    # 1. Центрирование данных: сдвигаем облако точек в начало координат (среднее = 0).
    X_centered = X - (np.sum(X, axis=0) / n_samples)
    
    # 2. Матрица ковариации: показывает, как признаки изменяются вместе.
    # Математика: C = (X^T * X) / (n - 1)
    cov_matrix = np.dot(X_centered.T, X_centered) / (n_samples - 1)
    
    # 3. Собственные векторы и значения (Eigendecomposition).
    # Собственные векторы показывают НАПРАВЛЕНИЕ новых осей, а значения — ВАЖНОСТЬ (дисперсию) вдоль них.
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Сортируем компоненты по убыванию их значимости
    sorted_idx = np.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_idx]
    
    # 4. Проекция: умножаем исходные данные на матрицу лучших векторов, 
    # тем самым "сплющивая" 13-мерное пространство в 2-мерное.
    eigenvectors_subset = sorted_eigenvectors[:, :n_components]
    X_reduced = np.dot(X_centered, eigenvectors_subset)
    
    return X_reduced

# ==========================================
# 1. МАТЕМАТИЧЕСКИЙ АППАРАТ: INFERENCE-МЕТОДЫ
# ==========================================

def kmeans_math(X, k, max_iters=100):
    """
    Алгоритм K-Means (К-средних).
    Основная логика: Разделение данных на K непересекающихся кластеров путем минимизации
    внутрикластерной дисперсии (Inertia). Это итеративный алгоритм типа Expectation-Maximization.
    """
    n_samples, n_features = X.shape
    
    # Шаг 1: Инициализация. Выбираем случайные точки датасета в качестве начальных центров.
    np.random.seed(42)
    centroids = X[np.random.choice(n_samples, k, replace=False)]
    
    for _ in range(max_iters):
        # Шаг 2 (Expectation): Вычисляем расстояние от каждой точки до каждого центроида.
        # Точка привязывается к ближайшему центроиду (argmin).
        distances = np.array([[euclidean_distance(x, c) for c in centroids] for x in X])
        labels = np.argmin(distances, axis=1)
        
        # Шаг 3 (Maximization): Пересчет центроидов.
        new_centroids = np.zeros((k, n_features))
        for i in range(k):
            points = X[labels == i]
            if len(points) > 0:
                # Новый центр — это математическое ожидание (центр масс) всех точек кластера:
                # mu = sum(x) / N
                new_centroids[i] = np.sum(points, axis=0) / len(points)
            else:
                new_centroids[i] = centroids[i]
                
        # Если центроиды перестали смещаться — алгоритм сошелся.
        if np.all(centroids == new_centroids):
            break
        centroids = new_centroids
        
    # Подсчет итоговой инерции (сумма квадратов расстояний от точек до их центроидов)
    inertia = sum([euclidean_distance(X[i], centroids[labels[i]])**2 for i in range(n_samples)])
    return labels, inertia

def spectral_clustering_math(X, k, sigma=1.0):
    """
    Спектральная кластеризация.
    Основная логика: Рассматривает данные как граф, где узлы — это точки, а ребра — их сходство.
    Кластеризация сводится к задаче разрезания графа на K частей с разрывом "слабых" связей.
    """
    n_samples = X.shape[0]
    W = np.zeros((n_samples, n_samples))
    
    # 1. Построение матрицы сходства (Adjacency matrix).
    # Используется радиально-базисная функция (RBF ядро Гаусса). Чем ближе точки, тем вес ближе к 1.
    for i in range(n_samples):
        for j in range(n_samples):
            if i != j:
                dist_sq = np.sum((X[i] - X[j]) ** 2)
                W[i, j] = np.exp(-dist_sq / (2 * sigma ** 2))
                
    # 2. Матрица степеней графа D (диагональная матрица, сумма весов ребер узла)
    D = np.diag(np.sum(W, axis=1))
    
    # 3. Построение Лапласиана графа (L = D - W).
    # Матрица L содержит всю информацию о структуре графа и связности.
    L = D - W
    
    # 4. Спектральное разложение. Находим собственные векторы Лапласиана.
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    
    # 5. Снижение размерности: берем первые k собственных векторов (игнорируя нулевой).
    U = eigenvectors[:, 1:k+1] if k < n_samples else eigenvectors[:, :k]
    
    # 6. В новом "спектральном" пространстве кластеры линейно разделимы, поэтому применяем обычный K-Means.
    labels, _ = kmeans_math(U, k)
    return labels

class CF_Feature:
    """
    Кластерный признак (Cluster Feature) для BIRCH.
    Логика: Вместо хранения всех точек, мы храним только агрегированную статистику:
    N - количество точек, LS - линейная сумма, SS - сумма квадратов.
    """
    def __init__(self, x):
        self.N = 1
        self.LS = x.copy()
        self.SS = np.sum(x ** 2)
        
    def add_point(self, x):
        self.N += 1
        self.LS += x
        self.SS += np.sum(x ** 2)
        
    def get_radius(self):
        """
        Математический расчет радиуса кластера (дисперсия вокруг центроида) через агрегаты.
        R = sqrt((SS / N) - (LS / N)^2)
        """
        centroid_norm_sq = np.sum((self.LS / self.N) ** 2)
        variance = (self.SS / self.N) - centroid_norm_sq
        return np.sqrt(max(0, variance))
        
    def get_centroid(self):
        """Центроид = Линейная сумма / Количество элементов"""
        return self.LS / self.N

def birch_math(X, threshold_radius):
    """
    Алгоритм BIRCH (Иерархическое сжатие данных).
    Основная логика: Однопроходный алгоритм. Каждая новая точка либо поглощается ближайшим
    CF-узлом (если радиус узла не превысит threshold), либо образует новый CF-узел.
    """
    cf_entries = []
    labels = np.zeros(X.shape[0], dtype=int)
    
    for i, x in enumerate(X):
        best_cf_idx = -1
        min_dist = float('inf')
        
        # Поиск ближайшего "подкластера" (CF)
        for j, cf in enumerate(cf_entries):
            dist = euclidean_distance(x, cf.get_centroid())
            if dist < min_dist:
                min_dist = dist
                best_cf_idx = j
                
        # Проверка условия плотности: влезет ли точка в радиус кластера?
        if best_cf_idx != -1:
            test_cf = CF_Feature(cf_entries[best_cf_idx].get_centroid())
            test_cf.N = cf_entries[best_cf_idx].N
            test_cf.LS = cf_entries[best_cf_idx].LS.copy()
            test_cf.SS = cf_entries[best_cf_idx].SS
            test_cf.add_point(x)
            
            # Если после добавления точки радиус допустим - поглощаем точку
            if test_cf.get_radius() <= threshold_radius:
                cf_entries[best_cf_idx].add_point(x)
                labels[i] = best_cf_idx
                continue
                
        # Если ни один кластер не подошел или радиус превышен - создаем новый CF
        cf_entries.append(CF_Feature(x))
        labels[i] = len(cf_entries) - 1
        
    return labels

# ==========================================
# 2. МЕТОДЫ ПРЯМОГО РАЗДЕЛЕНИЯ И ПЛОТНОСТНЫЙ АНАЛИЗ
# ==========================================

def get_neighbors(X, point_idx, eps):
    """Возвращает индексы всех точек, лежащих в гиперсфере радиуса eps от заданной."""
    neighbors = []
    for i in range(X.shape[0]):
        if euclidean_distance(X[point_idx], X[i]) <= eps:
            neighbors.append(i)
    return neighbors

def dbscan_math(X, eps, min_pts):
    """
    Алгоритм DBSCAN.
    Основная логика: Поиск плотных областей данных. Точка становится ядром (Core Point),
    если в её eps-окрестности есть хотя бы min_pts соседей. Кластер расширяется через достижимость.
    """
    labels = np.full(X.shape[0], -1) # Изначально все точки считаются шумом (-1)
    cluster_id = 0
    
    for i in range(X.shape[0]):
        if labels[i] != -1:
            continue # Точка уже обработана
            
        neighbors = get_neighbors(X, i, eps)
        
        # Если соседей мало, точка остается шумом
        if len(neighbors) < min_pts:
            labels[i] = -1
        else:
            # Найдена корневая точка, запускаем процесс расширения кластера (Region Query)
            labels[i] = cluster_id
            i_neighbors = neighbors.copy()
            if i in i_neighbors: i_neighbors.remove(i)
            
            while len(i_neighbors) > 0:
                q = i_neighbors.pop(0)
                # Если точка q была шумом, она становится граничной (Boundary Point)
                if labels[q] == -1:
                    labels[q] = cluster_id
                if labels[q] != -1 and labels[q] != cluster_id:
                    continue
                labels[q] = cluster_id
                
                # Проверяем, является ли q тоже ядерной точкой
                q_neighbors = get_neighbors(X, q, eps)
                if len(q_neighbors) >= min_pts:
                    for n in q_neighbors:
                        if labels[n] == -1 or labels[n] == -1:
                            if n not in i_neighbors:
                                i_neighbors.append(n) # Добавляем новых соседей в очередь
            cluster_id += 1
            
    return labels

def optics_math(X, eps, min_pts):
    """
    Алгоритм OPTICS.
    Основная логика: Решает проблему DBSCAN с единым параметром плотности.
    Строит "упорядоченный граф достижимости", где точки с высокой плотностью
    обрабатываются первыми, создавая иерархию плотностей.
    """
    n_samples = X.shape[0]
    reachability = np.full(n_samples, np.inf) # Дистанция достижимости
    core_distances = np.full(n_samples, np.inf) # Ядерное расстояние
    processed = np.zeros(n_samples, dtype=bool)
    order = [] # Порядок обхода графа
    
    # 1. Расчет Ядерного расстояния (Core Distance) для каждой точки:
    # Это расстояние до min_pts-го ближайшего соседа.
    for i in range(n_samples):
        distances = [euclidean_distance(X[i], X[j]) for j in range(n_samples)]
        distances.sort()
        if len(distances) >= min_pts:
            core_distances[i] = distances[min_pts - 1]
            
    # 2. Основной цикл: обработка точек на основе приоритета достижимости
    for i in range(n_samples):
        if processed[i]: continue
        
        order.append(i)
        processed[i] = True
        
        neighbors = get_neighbors(X, i, eps)
        # Если точка ядерная — формируем очередь приоритетов (seeds)
        if core_distances[i] <= eps:
            seeds = []
            for n in neighbors:
                if not processed[n]:
                    # Расстояние достижимости (Reachability Distance)
                    # Это максимум из ядерного расстояния родителя и реальной дистанции до соседа.
                    reach_dist = max(core_distances[i], euclidean_distance(X[i], X[n]))
                    if reach_dist < reachability[n]:
                        reachability[n] = reach_dist
                    if n not in seeds: seeds.append(n)
            
            seeds.sort(key=lambda x: reachability[x]) # Сортировка очереди
            while len(seeds) > 0:
                curr = seeds.pop(0)
                if processed[curr]: continue
                processed[curr] = True
                order.append(curr)
                
                curr_neighbors = get_neighbors(X, curr, eps)
                # Если извлеченная точка тоже ядерная — обновляем очередь
                if core_distances[curr] <= eps:
                    for n in curr_neighbors:
                        if not processed[n]:
                            new_reach_dist = max(core_distances[curr], euclidean_distance(X[curr], X[n]))
                            if new_reach_dist < reachability[n]:
                                reachability[n] = new_reach_dist
                                if n not in seeds: seeds.append(n)
                    seeds.sort(key=lambda x: reachability[x])
                    
    return order, reachability

def hierarchical_math(X, k, linkage='ward'):
    """
    Иерархическая (Агломеративная) кластеризация.
    Основная логика: Изначально каждая точка — это свой кластер. На каждом шаге
    два ближайших кластера сливаются, пока не останется ровно K кластеров.
    """
    n_samples = X.shape[0]
    clusters = [[i] for i in range(n_samples)] # Каждая точка в своем кластере
    
    while len(clusters) > k:
        min_dist = np.inf
        merge_i, merge_j = -1, -1
        
        # Перебор всех пар кластеров для поиска оптимального слияния
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                pts_i = X[clusters[i]]
                pts_j = X[clusters[j]]
                
                # Метод Уорда (Ward's method)
                # Математика: минимизирует прирост внутрикластерной дисперсии при слиянии.
                # Delta = (|A|*|B|) / (|A|+|B|) * ||mu_A - mu_B||^2
                if linkage == 'ward':
                    mu_i = np.sum(pts_i, axis=0) / len(pts_i)
                    mu_j = np.sum(pts_j, axis=0) / len(pts_j)
                    ni, nj = len(clusters[i]), len(clusters[j])
                    dist = (ni * nj) / (ni + nj) * np.sum((mu_i - mu_j) ** 2)
                else:
                    dist = np.inf
                    
                if dist < min_dist:
                    min_dist = dist
                    merge_i, merge_j = i, j
                    
        # Выполняем слияние: кластер j вливается в кластер i
        clusters[merge_i].extend(clusters[merge_j])
        clusters.pop(merge_j)
        
    # Формирование итогового массива меток кластеров
    labels = np.zeros(n_samples, dtype=int)
    for cluster_idx, indices in enumerate(clusters):
        for idx in indices:
            labels[idx] = cluster_idx
            
    return labels

# ==========================================
# ВИЗУАЛИЗАЦИЯ И ЗАПУСК
# ==========================================

def plot_clusters(X_pca, labels, title, filename):
    """Построение диаграммы рассеяния 2D для визуализации кластеров."""
    plt.figure(figsize=(8, 6))
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        # Обработка выбросов (шума) для плотностных алгоритмов
        if label == -1:
            plt.scatter(X_pca[labels == label, 0], X_pca[labels == label, 1], 
                        c='black', marker='x', label='Шум (Noise)', alpha=0.5)
        else:
            plt.scatter(X_pca[labels == label, 0], X_pca[labels == label, 1], 
                        label=f'Кластер {label}')
            
    plt.title(title)
    plt.xlabel('Главная компонента 1 (PCA 1)')
    plt.ylabel('Главная компонента 2 (PCA 2)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(filename)
    plt.close()

def plot_optics(order, reachability, title, filename):
    """Построение графика дистанции достижимости (Reachability Plot) для OPTICS.
    Долины (провалы) на графике соответствуют плотным кластерам."""
    plt.figure(figsize=(10, 5))
    reach = np.array(reachability)
    
    # Обработка бесконечностей (недостижимые компоненты)
    max_reach = np.max(reach[reach != np.inf]) * 1.5 if np.any(reach != np.inf) else 1
    reach[reach == np.inf] = max_reach
    
    plt.bar(range(len(order)), reach[order], color='steelblue', width=1.0)
    plt.title(title)
    plt.ylabel('Дистанция достижимости')
    plt.xlabel('Порядок обхода точек (структура кластеров)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(filename)
    plt.close()

def main():
    # Создаем папку для графиков, если ее нет
    os.makedirs('./plots', exist_ok=True)
    
    print("Чтение файла данных...")
    try:
        df = pd.read_csv('./data/data.xlsx - data.csv')
    except Exception:
        df = pd.read_excel('./data/data.xlsx')
        
    features_cols = df.columns.drop('Идентификатор')
    print("Используемые математикой признаки:", list(features_cols))
    
    X_raw = df[features_cols].values
    n_samples = X_raw.shape[0]
    
    # ========================================================
    # Математическая нормализация данных (Z-score) полностью вручную!
    # Зачем: Приводит признаки к единому масштабу, чтобы признаки 
    # с большими числами (например, Выручка) не имели большего веса.
    # ========================================================
    # Вычисляем среднее: mu = sum(x) / N
    X_mean = np.sum(X_raw, axis=0) / n_samples
    
    # Вычисляем дисперсию: var = sum((x - mu)^2) / N
    X_var = np.sum((X_raw - X_mean) ** 2, axis=0) / n_samples
    
    # Стандартное отклонение: std = sqrt(var)
    X_std = np.sqrt(X_var)
    X_std[X_std == 0] = 1 # защита от деления на 0
    
    # Применение нормализации: X_norm = (X - mu) / sigma
    X = (X_raw - X_mean) / X_std
    
    # Снижение размерности до 2D только для графиков
    X_pca = pca_math(X, n_components=2)
    n_clusters = 3
    print(f"Запуск алгоритмов на {n_samples} записях...")

    # Запуск всех 6 методов...
    labels_kmeans, _ = kmeans_math(X, k=n_clusters)
    plot_clusters(X_pca, labels_kmeans, 'K-Means Кластеризация', './plots/1_kmeans.png')
    print("[+] K-Means завершен (График сохранен как 1_kmeans.png)")

    labels_spectral = spectral_clustering_math(X, k=n_clusters, sigma=1.5)
    plot_clusters(X_pca, labels_spectral, 'Спектральная Кластеризация', './plots/2_spectral.png')
    print("[+] Spectral Clustering завершен (График сохранен как 2_spectral.png)")

    labels_birch = birch_math(X, threshold_radius=1.5)
    plot_clusters(X_pca, labels_birch, 'BIRCH Кластеризация', './plots/3_birch.png')
    print("[+] BIRCH завершен (График сохранен как 3_birch.png)")

    labels_dbscan = dbscan_math(X, eps=2.0, min_pts=3)
    plot_clusters(X_pca, labels_dbscan, 'DBSCAN Кластеризация', './plots/4_dbscan.png')
    print("[+] DBSCAN завершен (График сохранен как 4_dbscan.png)")

    order_optics, reachability = optics_math(X, eps=3.0, min_pts=3)
    plot_optics(order_optics, reachability, 'OPTICS: График достижимости', './plots/5_optics.png')
    print("[+] OPTICS завершен (График сохранен как 5_optics.png)")

    labels_hier = hierarchical_math(X, k=n_clusters, linkage='ward')
    plot_clusters(X_pca, labels_hier, 'Иерархическая (Ward)', './plots/6_hierarchical.png')
    print("[+] Иерархическая кластеризация завершена (График сохранен как 6_hierarchical.png)")

if __name__ == "__main__":
    main()