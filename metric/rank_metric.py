import torch
import numpy as np

def get_metrics(vq, hyper_model, train_data, val_data, k, mashupNum, mashup_adj, api_adj, invoke_adj, invoke_H, diff_model, attention_module):
    print("metrics1......")
    mashup_x_np, api_x_np = train_data['mashup'].x, train_data['api'].x
    mashup_x = torch.tensor(mashup_x_np, dtype=torch.float32)
    api_x = torch.tensor(api_x_np, dtype=torch.float32)

    val_edge_index = val_data['mashup', 'calls', 'api'].edge_index
    val_mashup_edge_index = val_data['mashup', 'neighbor_of', 'mashup'].edge_index
    mask_val_edge_index = val_mashup_edge_index

    train_edge_index = train_data['mashup', 'calls', 'api'].edge_index

    _, vq_mashup_embedding = vq(mashup_x, tag='mashup')
    _, vq_api_embedding = vq(api_x, tag='api')


    mashup_embedding, api_embedding, _, _ = hyper_model(mashup_adj, api_adj, invoke_adj, invoke_H, vq_mashup_embedding, vq_api_embedding)


    if diff_model is not None:
        with torch.no_grad():

            denoised_feats = diff_model(api_embedding, 0, diff_mode='infer')

            api_embedding = denoised_feats

    if attention_module is not None:
        output = attention_module(mashup_embedding, api_embedding)

        enhanced_mashup_emb = output['enhanced_mashup_emb']
        enhanced_api_emb = output['enhanced_api_emb']
    else:

        enhanced_mashup_emb = mashup_embedding
        enhanced_api_emb = api_embedding


    rating = torch.tensor(np.matmul(enhanced_mashup_emb.detach().cpu().numpy(), enhanced_api_emb.detach().cpu().numpy().T))


    user_pos_items = get_user_positive_items(train_edge_index, mashupNum)
    exclude_users = []
    exclude_items = []
    for user, items in user_pos_items.items():
        exclude_users.extend([user] * len(items))
        exclude_items.extend(items)


    min_val = rating.min()
    max_val = rating.max()
    rating = (rating - min_val) / (max_val - min_val)
    rating[exclude_users, exclude_items] = -999999

    _, top_K_items = torch.topk(rating, k=k)
    users = val_edge_index[1].unique()
    test_user_pos_items = get_user_positive_items(val_edge_index, mashupNum)
    test_user_pos_items_list = [test_user_pos_items[user.item()] for user in users]

    r = []
    loss = 0
    for user in users:
        ground_truth_items = test_user_pos_items[user.item()]
        loss -= 0
        label = list(map(lambda x: x in ground_truth_items, top_K_items[user]))
        r.append(label)


    r = torch.Tensor(np.array(r).astype('float'))

    recall = recall_at_k(test_user_pos_items_list,r,k)
    precision = precision_at_k(test_user_pos_items_list,r,k)
    f1 = f1_at_k(test_user_pos_items_list,r,k)
    ndcg = ndgc_at_K(test_user_pos_items_list, r, k)
    map_value = map_at_K(test_user_pos_items_list, r, k)

    return recall, precision, ndcg, f1, map_value

def get_user_positive_items(edge_index, mashupNum):
    user_pos_items = {}
    for i in range(edge_index.shape[1]):
        user = edge_index[1][i].item()
        item = edge_index[0][i].item()
        if user not in user_pos_items:
            user_pos_items[user] = []
        user_pos_items[user].append(item - mashupNum)

    return user_pos_items


def recall_at_k(test_user_pos_items_list, r, k):


    recall_scores = []

    for i, user_r in enumerate(r):
        user_r = user_r.bool()[:k]
        true_positives = user_r.sum().item()
        possible_positives = len(test_user_pos_items_list[i])

        recall = true_positives / possible_positives if possible_positives > 0 else 0
        recall_scores.append(recall)

    average_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0
    return average_recall


def precision_at_k(test_user_pos_items_list, r, k):


    precision_scores = []

    for i, user_r in enumerate(r):
        user_r = user_r.bool()[:k]
        true_positives = user_r.sum().item()
        predicted_positives = k

        precision = true_positives / predicted_positives if predicted_positives > 0 else 0
        precision_scores.append(precision)

    average_precision = sum(precision_scores) / len(precision_scores) if precision_scores else 0
    return average_precision


def f1_at_k(test_user_pos_items_list, r, k):


    f1_scores = []

    for i, user_r in enumerate(r):
        user_r = user_r.bool()[:k]
        true_positives = user_r.sum().item()
        possible_positives = len(test_user_pos_items_list[i])
        predicted_positives = k

        precision = true_positives / predicted_positives if predicted_positives > 0 else 0
        recall = true_positives / possible_positives if possible_positives > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        f1_scores.append(f1)

    average_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    return average_f1

def ndgc_at_K(groundTruth, r, k):
    assert len(r) == len(groundTruth)
    test_matrix = torch.zeros((len(r), k))
    for i, items in enumerate(groundTruth):
        length = min(len(items), k)
        test_matrix[i, :length] = 1
    max_r = test_matrix
    idcg = torch.sum(max_r * 1. / torch.log2(torch.arange(2, k + 2)), axis=1)
    dcg = r * (1. / torch.log2(torch.arange(2, k + 2)))
    dcg = torch.sum(dcg, axis=1)
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[torch.isnan(ndcg)] = 0.

    return torch.mean(ndcg).item()


def map_at_K(test_user_pos_items_list, r, k):


    if not isinstance(r, torch.Tensor):
        r = torch.Tensor(r)

    average_precision_scores = []

    for i, user_r in enumerate(r):

        user_r = user_r.bool()[:k]
        user_pos_items = test_user_pos_items_list[i]


        cum_sum = user_r.cumsum(0)
        precision_at_i = cum_sum / torch.arange(1, k + 1)
        relevant_items = torch.tensor([1 if idx in user_pos_items else 0 for idx in range(k)], dtype=torch.float32)
        average_precision = (precision_at_i * relevant_items).sum().item() / max(1, len(user_pos_items))

        average_precision_scores.append(average_precision)

    MAP = sum(average_precision_scores) / len(average_precision_scores) if average_precision_scores else 0

    return MAP
