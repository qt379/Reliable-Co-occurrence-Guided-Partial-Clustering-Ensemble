from sklearn.cluster import KMeans
import numpy as np

def remove_random_samples(data, missing_ratio=0.1, random_state=None):
    """随机删除指定百分比的样本"""
    np.random.seed(random_state)
    n_samples = data.shape[0]
    n_remove = int(n_samples * missing_ratio)
    remove_indices = np.random.choice(n_samples, n_remove, replace=False)
    remaining_data = np.delete(data, remove_indices, axis=0)
    return remaining_data, remove_indices

def kmeans_with_missing_samples(data, n_clusters,start,end,missing_ratio=0.1,  random_state=None):
    """使用k-means对数据进行聚类，并对被删除的样本随机分簇"""
    remaining_data, removed_indices = remove_random_samples(data, missing_ratio, random_state)
    #kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    #remaining_labels = kmeans.fit_predict(remaining_data)

    # 计算簇的数量：随机选择从 n_clusters/2 到 n_clusters 的一个整数
    actual_clusters = np.random.randint(start, end + 1)

    kmeans = KMeans(n_clusters=actual_clusters, random_state=random_state)
    remaining_labels = kmeans.fit_predict(remaining_data)

    np.random.seed(random_state)
    #random_labels = np.random.randint(0, n_clusters, len(removed_indices))
    random_labels = np.random.randint(-1, 0, len(removed_indices))

    full_labels = np.zeros(data.shape[0], dtype=int)
    full_labels[removed_indices] = random_labels

    non_removed_indices = list(set(range(data.shape[0])) - set(removed_indices))
    full_labels[non_removed_indices] = remaining_labels

    return full_labels

def getPartitions(data, n_clusters,start,end, n_runs=10, missing_ratio=0.1, random_state=None):
    """重复执行k-means聚类以获得多个基础分区"""
    partitions = []
    for i in range(n_runs):
        seed = random_state + i if random_state is not None else None
        labels = kmeans_with_missing_samples(data, n_clusters,start,end ,missing_ratio, seed)
        partitions.append(labels)
    return np.array(partitions)