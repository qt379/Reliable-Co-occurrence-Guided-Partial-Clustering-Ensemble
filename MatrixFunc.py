
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import numpy as np
def both_present_matrix(clusters):
  # 假设clusters是你的10*N*N的numpy数组，其中每个元素是一个对称矩阵

  N = clusters.shape[1]  # N*N的矩阵
  similarity_scores = np.zeros((N, N))  # 相似性得分（分子）
  occurrences = np.zeros((N, N))  # 出现在同一个基聚类器里的次数（分母）

  # 遍历每个聚类结果
  for cluster in clusters:
      for i in range(N):
          for j in range(N):
              if cluster[i, j] > 0:  # 如果i和j属于同一簇
                  similarity_scores[i, j] += 1
              if cluster[i, :].sum() > 0 and cluster[:, j].sum() > 0:  # 如果i和j出现在同一个基聚类器里
                  occurrences[i, j] += 1

  # 计算相似性得分
  for i in range(N):
      for j in range(N):
          if occurrences[i, j] > 0:  # 如果i和j至少出现在一个基聚类器里
              similarity_scores[i, j] /= occurrences[i, j]
          else:  # 如果i和j从未出现在同一簇
              similarity_scores[i, j] = -1

  return similarity_scores
def only_one_present_matrix(clusters):
  N = clusters.shape[1]  # 获取矩阵的大小
  s1 = np.zeros((N, N)) - 1  # 初始化相似度得分矩阵，默认为-1

  # 遍历每一对样本
  for i in range(N):
      for j in range(N):
          if i != j:  # 避免自比较
              # 存储i或j单独出现时对应的聚类器索引
              i_only, j_only = [], []
              for k, cluster in enumerate(clusters):
                  i_exists = np.any(cluster[i, :]) or np.any(cluster[:, i])
                  j_exists = np.any(cluster[j, :]) or np.any(cluster[:, j])
                  if i_exists != j_exists:  # 只有一个样本出现
                      if i_exists:
                          i_only.append(k)
                      else:
                          j_only.append(k)

              # 计算相似度得分
              if i_only and j_only:
                  numerator, denominator = 0, len(i_only) * len(j_only)
                  for i_idx in i_only:
                      for j_idx in j_only:
                          i_row, j_row = clusters[i_idx, i, :], clusters[j_idx, j, :]
                          union = np.union1d(np.where(i_row > 0)[0], np.where(j_row > 0)[0])
                          intersection = np.intersect1d(np.where(i_row > 0)[0], np.where(j_row > 0)[0])
                          if len(union) > 0:  # 避免除以0
                              numerator += len(intersection) / len(union)
                  s1[i, j] = numerator / denominator if denominator > 0 else -1

  return s1
def generate_high_confidence_matrix(matrix, n, model):

    if model == 'threshold':
        processed_matrix = np.where(matrix > n, matrix, 0)
    elif model == 'percentage':
        non_zero_count = np.count_nonzero(matrix)
        retain_count = int(non_zero_count * (n / 100))
        flat_matrix = matrix.flatten()
        sorted_indices = np.argsort(flat_matrix)[::-1]
        threshold_index = sorted_indices[retain_count] if retain_count > 0 else 0
        threshold_value = flat_matrix[threshold_index]
        processed_matrix = np.where(matrix >= threshold_value, matrix, 0)
    elif model == 'top_n_all':
        flat_matrix = matrix.flatten()
        sorted_indices = np.argsort(flat_matrix)[::-1]
        threshold_index = sorted_indices[n - 1] if n > 0 else 0
        threshold_value = flat_matrix[threshold_index]
        processed_matrix = np.where(matrix >= threshold_value, matrix, 0)
    elif model == 'top_n_each':
        output_matrix = np.zeros_like(matrix)
        size = matrix.shape[0]
        for i in range(size):
            max_n_idx = np.argsort(matrix[i])[-n:]
            for idx in max_n_idx:
                output_matrix[i, idx] = matrix[i, idx]
                output_matrix[idx, i] = matrix[i, idx]
        processed_matrix = output_matrix
    elif model == 'elite_neighbor':
        # 确保n不超出范围
        n = min(n, matrix.shape[0]-1)
        processed_matrix = np.zeros_like(matrix)
        # 对于每一行，找到第n大的权重
        kth_largest_values = np.partition(matrix, -n, axis=1)[:, -n]
        for i in range(matrix.shape[0]):
            for j in range(i+1, matrix.shape[0]):  # 只处理上三角矩阵
                if matrix[i, j] >= kth_largest_values[i] or matrix[i, j] >= kth_largest_values[j]:
                    processed_matrix[i, j] = matrix[i, j]
                    processed_matrix[j, i] = matrix[i, j]  # 保持对称性
    else:
        raise ValueError("Invalid model. Please choose 'threshold', 'percentage', 'top_n_all', 'top_n_each', or 'elite_neighbor'.")

    return processed_matrix


def my_graph1(S,N_class,N_neighbours=15):
    H = (S + S.T) / 2  # 使矩阵对称
    print(S.shape)
    np.fill_diagonal(H, 1)  # 将对角线设置为 1
    N=S.shape[0]

    cluster_range = range(N_class, N_class*2)


    I = np.eye(N)
    D_1 = np.diag(H.sum(axis=1) ** (-1 ))
    L_norm = I - H @ D_1
    eigenvals, eigvector = np.linalg.eig(L_norm)
    ind = np.argsort(eigenvals)
    eig_vec_sorted = eigvector[:, ind]  # 对应的特征向量也要相应调整顺序
    k = N_class#*5
    Q = eig_vec_sorted[:, :k].astype(float)
    min_max_scaler = preprocessing.MinMaxScaler()
    Q = min_max_scaler.fit_transform(Q)
    X = np.abs(Q)
    g = np.zeros((N, N))
    each_g=np.zeros((len(cluster_range),N,N))
    partitions=[]
    for k in cluster_range:
        kmeans=KMeans(n_clusters= k, init="random")
        kmeans.fit(X)
        kdtree_ = KDTree(X)
        dist_to_knn, neighbours = kdtree_.query(kmeans.cluster_centers_, k=N_neighbours)
        neighbours = neighbours.reshape(len(kmeans.cluster_centers_), N_neighbours)
        dist_to_knn=dist_to_knn.reshape(len(kmeans.cluster_centers_), N_neighbours)
        yhat =kmeans.predict(X)
        partitions.append(yhat)
        for each in  neighbours:
            for i in range(N_neighbours):
                for j in range(i,N_neighbours):
                    if(yhat[each[i]]==yhat[each[j]] and yhat[each[i]]!=-1 and yhat[each[j]]!=-1):
                        g[each[i]][each[j]] += 1/len(cluster_range)
                        g[each[j]][each[i]] += 1 / len(cluster_range)
                        each_g[k-N_class][each[i]][each[j]] =1
                        each_g[k-N_class][each[j]][each[i]] =1
    return np.array(partitions),g,each_g




def generate_ca_matrix(cluster_labels,unknown=0):
    n_samples = len(cluster_labels)
    ca_matrix = np.zeros((n_samples, n_samples), dtype=int)

    for i in range(n_samples):
        for j in range(n_samples):
            # 如果任一样本被删除，则标记为-1
            if cluster_labels[i] == -1 or cluster_labels[j] == -1:
                ca_matrix[i, j] = unknown
            # 如果两个样本属于同一个簇，则标记为1
            elif cluster_labels[i] == cluster_labels[j]:
                ca_matrix[i, j] = 1
            # 否则，两个样本不属于同一个簇，标记为0
            else:
                ca_matrix[i, j] = 0
    return ca_matrix

def generate_first_order_matrix(clustering_results):
    num_samples = clustering_results.shape[1]

    cooccurrence_matrix = np.zeros((num_samples, num_samples))
    valid_pairs_matrix = np.zeros((num_samples, num_samples))

    for clustering in clustering_results:
        valid_indices = np.where(clustering != -1)[0]  # 找到未丢失的样本索引
        for i in valid_indices:
            for j in valid_indices:
                if i != j:
                    # 更新分母矩阵
                    valid_pairs_matrix[i, j] += 1
                    # 如果两个样本在同一个簇中，更新共现次数矩阵
                    if clustering[i] == clustering[j]:
                        cooccurrence_matrix[i, j] += 1

    with np.errstate(divide='ignore', invalid='ignore'):  # 忽略除以零的警告
        cooccurrence_ratio = np.divide(cooccurrence_matrix, valid_pairs_matrix)
        cooccurrence_ratio[~np.isfinite(cooccurrence_ratio)] = 0  # 将NaN和inf替换为0

    return cooccurrence_ratio


def compute_cooccurrence_matrix(cluster_results, n_runs=10):
    """
    根据聚类结果生成一阶邻居矩阵。

    :param cluster_results: 聚类结果的列表。
    :param n_runs: 聚类运行的次数，用于计算平均值。
    :return: 一阶邻居矩阵。
    """
    cooccurrence_count = defaultdict(int)
    for clusters in cluster_results:
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if clusters[i] == clusters[j] and clusters[i] != -1:
                    cooccurrence_count[(i, j)] += 1
                    cooccurrence_count[(j, i)] += 1
    n_elements = len(cluster_results[0])
    cooccurrence_matrix = np.zeros((n_elements, n_elements), dtype=float)
    for (i, j), count in cooccurrence_count.items():
        cooccurrence_matrix[i, j] = count / float(n_runs)
    return cooccurrence_matrix


def generate_second_order_matrix(partitions, n_runs=10):
    cluster_results= np.array([generate_ca_matrix(partition) for partition in partitions])
    N = cluster_results.shape[1]

# 初始化相似度矩阵
    similarity_matrix = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):  # 避免重复计算对称性，只考虑上三角矩阵
            i_presence = np.array([np.any(cluster_results[k, i, :]) or np.any(cluster_results[k, :, i]) for k in range(10)])
            j_presence = np.array([np.any(cluster_results[k, j, :]) or np.any(cluster_results[k, :, j]) for k in range(10)])
            only_i = i_presence & ~j_presence
            only_j = ~i_presence & j_presence

            if not np.any(only_i) or not np.any(only_j):  # 如果没有只有i或只有j出现的情况，跳过
                continue

            intersection_union_ratios = []
            for ki in np.where(only_i)[0]:
                for kj in np.where(only_j)[0]:
                    i_row = cluster_results[ki, i, :]
                    j_row = cluster_results[kj, j, :]
                    intersection = np.sum((i_row & j_row) != 0)
                    union = np.sum((i_row | j_row) != 0)
                    if union > 0:  # 防止除以零
                        intersection_union_ratios.append(intersection / union)

            if intersection_union_ratios:  # 确保列表不为空
                similarity_matrix[i, j] = similarity_matrix[j, i] = sum(intersection_union_ratios) / len(intersection_union_ratios)
    return similarity_matrix





def display_matrix(matrix, title="Matrix Visualization"):
    """
    Display a matrix using imshow from matplotlib.

    Parameters:
    - matrix: A numpy array representing the matrix to be displayed.
    - title: A string representing the title of the plot (optional).
    """
    plt.figure(figsize=(8, 8))
    plt.imshow(matrix, cmap='viridis', interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    plt.show()

def calculate_right_percentage(A, gt):

    B=gt
    non_negative_count = np.sum(A > 0)
    print("本矩阵元素总数",non_negative_count)
    print("gt元素总数",np.sum(B > 0))
    positive_in_both_count = np.sum((A > 0) & (B > 0))
    percentage = (positive_in_both_count / non_negative_count) * 100 if non_negative_count > 0 else 0
    print("正确元素占比", percentage)
    return positive_in_both_count,percentage