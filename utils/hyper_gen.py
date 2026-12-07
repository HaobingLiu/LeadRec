import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def build_hypergraph_co(feature_matrix, threshold=0.7):


    n_items = feature_matrix.shape[0]


    similarity_matrix = cosine_similarity(feature_matrix)


    hyperedges = []
    for i in range(n_items):

        similar_items = np.where(similarity_matrix[i] > threshold)[0]
        hyperedges.append(similar_items)


    H = np.zeros((n_items, n_items))
    for j in range(len(hyperedges)):
        for item_idx in hyperedges[j]:
            H[item_idx, j] = 1


    D = np.diag(H.sum(axis=1))


    B = np.diag(H.sum(axis=0))


    d_sum = H.sum(axis=1)
    b_sum = H.sum(axis=0)
    d_sum[d_sum == 0] = 1.0
    b_sum[b_sum == 0] = 1.0
    D_inv = np.diag(1.0 / d_sum)
    B_inv = np.diag(1.0 / b_sum)


    normalized_adjacency = np.dot(np.dot(np.dot(D_inv, H), B_inv), H.T)
    normalized_adjacency = np.nan_to_num(normalized_adjacency, nan=0.0, posinf=0.0, neginf=0.0)

    return normalized_adjacency, H

def build_hypergraph_in(edge_index, mashupNum, apiNum):
    n_vertices = apiNum
    n_edges = mashupNum

    H = np.zeros((n_vertices, n_edges))
    H[edge_index[0, :] - mashupNum, edge_index[1, :]] = 1


    D = np.diag(H.sum(axis=1))


    B = np.diag(H.sum(axis=0))


    d_sum = H.sum(axis=1)
    b_sum = H.sum(axis=0)
    d_sum[d_sum == 0] = 1.0
    b_sum[b_sum == 0] = 1.0
    D_inv = np.diag(1.0 / d_sum)
    B_inv = np.diag(1.0 / b_sum)


    normalized_adjacency = np.dot(np.dot(np.dot(D_inv, H), B_inv), H.T)


    return normalized_adjacency, H
