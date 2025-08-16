
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import accuracy_score
from sklearn.cluster import SpectralClustering
from sklearn.metrics import accuracy_score
import numpy as np
def fix(label):

    lost = np.setdiff1d(np.arange(0, len(np.unique(label))), label)
    surplus = np.unique(label[label >= len(np.unique(label))])
    for i in range(len(surplus)):
        label[surplus[i] == label] = lost[i]
    return  label



def purity_score(y_true, y_pred):
    """Purity score
        Args:
            y_true(np.ndarray): n*1 matrix Ground truth labels
            y_pred(np.ndarray): n*1 matrix Predicted clusters

        Returns:
            float: Purity score
    """
    # matrix which will hold the majority-voted labels
    y_voted_labels = np.zeros(y_true.shape)
    # Ordering labels
    ## Labels might be missing e.g with set like 0,2 where 1 is missing
    ## First find the unique labels, then map the labels to an ordered set
    ## 0,2 should become 0,1
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true==labels[k]] = ordered_labels[k]
    # Update unique labels
    labels = np.unique(y_true)
    # We set the number of bins to be n_classes+2 so that 
    # we count the actual occurence of classes between two consecutive bins
    # the bigger being excluded [bin_i, bin_i+1[
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred==cluster], bins=bins)
        # Find the most present label in the cluster
        winner = np.argmax(hist)
        y_voted_labels[y_pred==cluster] = winner

    return accuracy_score(y_true, y_voted_labels)


def metricDetail(label_gt, label_predict,N_class):
    
    if(len(np.unique(label_gt))<=label_gt.max()):
        label_gt=fix(label_gt)
    if(len(np.unique(label_predict))<=label_predict.max()):
        label_predict=fix(label_predict)

    label_map = np.zeros_like(label_predict)
    for i in range(N_class):
        mask = (label_predict == i)
        label_map[mask] = np.bincount(label_gt[mask]).argmax()
    # print("label_gt",label_gt)
    # print("label_map",label_map)
    # print("错误的index")
    # print(np.arange(len(label_gt))[label_map!=label_gt])
    acc = accuracy_score(label_gt, label_map)
    ari = adjusted_rand_score(label_gt, label_predict)
    nmi = purity_score(label_gt, label_predict)
    return acc,ari,nmi


def calculate_purity(true_labels, predicted_labels):
    # 将标签转换为整数类型
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # 创建一个混淆矩阵
    unique_predicted_labels = np.unique(predicted_labels)
    unique_true_labels = np.unique(true_labels)
    count_matrix = np.zeros((len(unique_predicted_labels), len(unique_true_labels)))

    for i, cluster in enumerate(unique_predicted_labels):
        mask = predicted_labels == cluster
        labels_in_cluster = true_labels[mask]
        # 计算每个真实标签在当前聚类中的数量
        for j, label in enumerate(unique_true_labels):
            count_matrix[i, j] = np.sum(labels_in_cluster == label)

    # 选择每个聚类中最多的标签计数
    max_counts = np.max(count_matrix, axis=1)

    # 计算纯度
    purity = np.sum(max_counts) / np.sum(count_matrix)
    return purity

def metric(label_gt, label_predict,N_class):
    if(len(np.unique(label_gt))<=label_gt.max()):
        label_gt=fix(label_gt)
    if(len(np.unique(label_predict))<=label_predict.max()):
        label_predict=fix(label_predict)
    purity = purity_score(label_gt, label_predict)
    label_map = np.zeros_like(label_predict)
    for i in range(N_class):
        mask = (label_predict == i)
        label_map[mask] = np.bincount(label_gt[mask]).argmax()
    acc = accuracy_score(label_gt, label_map)
    #acc=0
    ari = adjusted_rand_score(label_gt, label_predict)
    nmi = normalized_mutual_info_score(label_gt, label_predict)
    #purity=calculate_purity(label_gt, label_predict)
    return acc,ari,nmi,purity

def spectralClutering(graph,N_class):
    # 创建谱聚类模型
    spectral_clustering_model = SpectralClustering(n_clusters=N_class, affinity='precomputed', random_state=42)

    # 对 first_order_matrix 进行谱聚类
    labels = spectral_clustering_model.fit_predict(graph)
    return labels

def show(acc,ari,nmi):
    print("acc",acc)
    print("ari", ari)
    print("nmi", nmi)

def save(acc,ari,nmi,n_neighbor,i,file):
    file.write(str(n_neighbor))
    file.write('   ')
    file.write(str(i))
    file.write('   ')
    file.write(str(acc))
    file.write('   ')
    file.write(str(ari))
    file.write('   ')
    file.write(str(nmi))
    file.write('\n')

    print("acc",acc)
    print("ari", ari)
    print("nmi", nmi)