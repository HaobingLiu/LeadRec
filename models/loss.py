import torch
import torch.nn.functional as F

def bpr_loss(users_emb_final, users_emb_0, pos_items_emb_final, pos_items_emb_0, neg_items_emb_final, neg_items_emb_0, lambda_):

    reg_loss = lambda_ * (users_emb_0.norm(2).pow(2) +
                          pos_items_emb_0.norm(2).pow(2) +
                          neg_items_emb_0.norm(2).pow(2))

    pos_scores = torch.mul(users_emb_final, pos_items_emb_final)
    pos_scores = torch.sum(pos_scores, dim=-1)
    neg_scores = torch.mul(users_emb_final, neg_items_emb_final)
    neg_scores = torch.sum(neg_scores, dim=-1)


    # loss = -F.logsigmoid(pos_scores - neg_scores).sum() + reg_loss
    loss = -F.logsigmoid(pos_scores - neg_scores).sum()

    return loss
