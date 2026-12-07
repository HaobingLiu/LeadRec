import torch
import numpy as np
from torch.nn import Module
import torch.nn.functional as F
from models.vq import VectorQuantizer

class HyperConvCo(Module):
    def __init__(self, layers, embed_dim):
        super(HyperConvCo, self).__init__()
        self.layers = layers
        self.embed_dim = embed_dim
        self.hiden_dim = embed_dim / 2

        self.weight_list = torch.nn.ModuleList([
            torch.nn.Linear(embed_dim, embed_dim) for _ in range(layers)
        ])


    def forward(self, adjacency, embeddings):
        trans_embed = embeddings


        final = [trans_embed]
        for i in range(self.layers):

            if adjacency.is_sparse:
                trans_embed = torch.sparse.mm(adjacency, trans_embed)
            else:
                trans_embed = adjacency @ trans_embed


            trans_embed = self.weight_list[i](trans_embed)

            trans_embed = F.relu(trans_embed)

            final.append(trans_embed)

        out_embed = torch.sum(torch.stack(final), dim=0) / (self.layers + 1)
        return out_embed

class HyperConvIn(Module):
    def __init__(self, layers, embed_dim):
        super(HyperConvIn, self).__init__()
        self.layers = layers

        self.weight_list = torch.nn.ModuleList([
            torch.nn.Linear(embed_dim, embed_dim) for _ in range(layers)
        ])

    def forward(self, adjacency, H, embeddings):


        trans_embed = embeddings


        hyperedge_embeds = []


        node_embed = trans_embed.clone()

        H_sum = H.sum(dim=0, keepdim=True).T + 1e-6
        hyperedge_embed = (H.T @ node_embed) / H_sum
        hyperedge_embeds.append(hyperedge_embed)

        final_nodes = [node_embed]

        for i in range(self.layers):
            if adjacency.is_sparse:
                node_embed = torch.sparse.mm(adjacency, node_embed)
            else:
                node_embed = adjacency @ node_embed

            node_embed = self.weight_list[i](node_embed)

            node_embed = F.relu(node_embed)
            hyperedge_embed = (H.T @ node_embed) / H_sum


            hyperedge_embeds.append(hyperedge_embed)
            final_nodes.append(node_embed)


        node_embed_out = torch.sum(torch.stack(final_nodes), dim=0) / (self.layers + 1)


        hyperedge_embed_out = torch.sum(torch.stack(hyperedge_embeds), dim=0) / (self.layers + 1)

        return node_embed_out, hyperedge_embed_out


class InfoNCELoss(torch.nn.Module):


    def __init__(self, temperature=0.07):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        self.criterion = torch.nn.CrossEntropyLoss()

    def forward(self, features1, features2):


        batch_size = features1.shape[0]


        features1 = F.normalize(features1, dim=1)
        features2 = F.normalize(features2, dim=1)


        similarity_matrix = torch.matmul(features1, features2.T) / self.temperature


        labels = torch.arange(batch_size).to(features1.device)


        loss_12 = self.criterion(similarity_matrix, labels)
        loss_21 = self.criterion(similarity_matrix.T, labels)


        return (loss_12 + loss_21) / 2


class HyperConv(Module):
    def __init__(self, layers, embed_dim, vq_dim, mashupNum, temperature=0.07):
        super(HyperConv, self).__init__()
        self.layers = layers
        self.embed_dim = embed_dim
        self.vq_dim = vq_dim
        self.hyper_conv_co = HyperConvCo(layers, self.vq_dim)
        self.hyper_conv_co_mashup = HyperConvCo(layers, self.vq_dim)
        self.hyper_conv_in = HyperConvIn(layers, self.vq_dim)
        self.mashupNum = mashupNum


        self.info_nce_loss = InfoNCELoss(temperature=temperature)
        self.info_nce_loss_mashup = InfoNCELoss(temperature=temperature)


    def forward(self, mashup_adj, api_adj, invoke_adj, invoke_H, mashup_emb_0, api_emb_0):


        combined_mashup_emb = mashup_emb_0
        combined_api_emb = api_emb_0


        trans_mashup_co = self.hyper_conv_co_mashup(mashup_adj, combined_mashup_emb)


        trans_api_co = self.hyper_conv_co(api_adj, combined_api_emb)
        trans_api_in, hyperedge_embed = self.hyper_conv_in(invoke_adj, invoke_H, combined_api_emb)


        api_contrastive_loss = self.info_nce_loss(trans_api_in, trans_api_co)


        hyperedge_degrees = invoke_H.sum(dim=0)


        valid_mask = hyperedge_degrees > 0


        valid_hyperedge_embed = hyperedge_embed[valid_mask]
        valid_trans_mashup_co = trans_mashup_co[valid_mask]


        if valid_hyperedge_embed.size(0) > 1:
            mashup_contrastive_loss = self.info_nce_loss_mashup(valid_hyperedge_embed, valid_trans_mashup_co)
        else:

            mashup_contrastive_loss = (hyperedge_embed.sum() + trans_mashup_co.sum()) * 0.0


        final_api_embed = trans_api_in + trans_api_co
        final_mashup_embed = trans_mashup_co

        return final_mashup_embed, final_api_embed, api_contrastive_loss, mashup_contrastive_loss
