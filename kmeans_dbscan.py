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
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Сортируем компоненты по убыванию их значимости
    sorted_idx = np.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_idx]
    
    # 4. Проекция: умножаем исходные данные на матрицу лучших векторов, 
    # тем самым "сплющивая" многомерное пространство в 2-мерное.
    eigenvectors_subset = sorted_eigenvectors[:, :n_components]
    X_reduced = np.dot(X_centered, eigenvectors_subset)
    
    return X_reduced

# ==========================================
# 1. INFERENCE-МЕТОДЫ: K-MEANS
# ==========================================

def kmeans_math(X, k, max_iters=100):
    """
    Алгоритм K-Means (К-средних).
    Основная логика: Разделение данных на K непересекающихся кластеров путем минимизации
    внутрикластерной дисперсии (Inertia).
    """
    n_samples, n_features = X.shape
    
    # Шаг 1: Инициализация. Выбираем случайные точки датасета в качестве начальных центров.
    np.random.seed(42)
    centroids = X[np.random.choice(n_samples, k, replace=False)]
    
    for _ in range(max_iters):
        # Шаг 2 (Expectation): Вычисляем расстояние от каждой точки до каждого центроида.
        # Точка привязывается к ближайшему центроиду.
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

# ==========================================
# 2. ПЛОТНОСТНЫЙ АНАЛИЗ: DBSCAN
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
    # Зачем: Приводит признаки к единому масштабу.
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
    
    print(f"Запуск алгоритмов на {n_samples} записях...")

    # 1. K-Means
    n_clusters = 3
    labels_kmeans, inertia = kmeans_math(X, k=n_clusters)
    plot_clusters(X_pca, labels_kmeans, 'K-Means Кластеризация', './plots/1_kmeans.png')
    print(f"[+] K-Means завершен (Инерция = {inertia:.2f}). График сохранен как 1_kmeans.png")

    # 2. DBSCAN
    eps_val = 2.0
    min_pts_val = 3
    labels_dbscan = dbscan_math(X, eps=eps_val, min_pts=min_pts_val)
    plot_clusters(X_pca, labels_dbscan, 'DBSCAN Кластеризация', './plots/2_dbscan.png')
    print(f"[+] DBSCAN завершен (eps={eps_val}, min_pts={min_pts_val}). График сохранен как 2_dbscan.png")

if __name__ == "__main__":
    main()