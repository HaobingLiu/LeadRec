import os
import torch
import pandas as pd
import numpy as np
from fontTools.ttx import process

from torch_geometric.data import InMemoryDataset, HeteroData
from sklearn.metrics.pairwise import cosine_similarity
from data_process.preProcess import preprocess_and_filter
from data_process.getEmbdding import get_embeddings


class PWDataset(InMemoryDataset):
    def __init__(self, cfg, transform=None, pre_transform=None):
        self.root_path = cfg.dataset_args.root_path
        self.mashup_path = cfg.dataset_args.mashup_path
        self.api_path = cfg.dataset_args.api_path
        self.embedding_path = cfg.dataset_args.embedding_path
        self.isDirected = cfg.dataset_args.isDirected
        self.minApiNum = cfg.dataset_args.minApiNum
        self.sbert_model_name = cfg.dataset_args.sbert_model_name
        self.jaccard_threshold = cfg.dataset_args.jaccard_threshold
        self.cosine_threshold = cfg.dataset_args.cosine_threshold

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.root_path = os.path.join(self.root_path,
                                      str(self.minApiNum) + "_" + str(self.jaccard_threshold) + "_" + str(
                                          self.cosine_threshold))

        super(PWDataset, self).__init__(self.root_path, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])


    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['PW_data.pt']

    def download(self):

        pass


    def process(self):
        mashup_df, api_df = preprocess_and_filter(self.mashup_path, self.api_path, self.minApiNum)
        embedding_path_dir = os.path.join(self.embedding_path, "minNum" + str(self.minApiNum))
        if not os.path.exists(embedding_path_dir):
            os.makedirs(embedding_path_dir)
        mashup_features_file = os.path.join(embedding_path_dir, 'mashup_features.pt')
        api_features_file = os.path.join(embedding_path_dir, 'api_features.pt')


        if os.path.exists(mashup_features_file) and os.path.exists(api_features_file):
            print("Loading encoded features...")
            mashup_features = torch.load(mashup_features_file)
            api_features = torch.load(api_features_file)
        else:

            mashup_features, api_features = get_embeddings(mashup_df, api_df)


            print("Saving encoded features...")
            torch.save(mashup_features, mashup_features_file)
            torch.save(api_features, api_features_file)

        mashup_df['feature'] = list(mashup_features)
        api_df['feature'] = list(api_features)


        mashup_indices = pd.Series(mashup_df['index'].values, index=mashup_df['mashupname']).to_dict()
        api_indices = pd.Series(api_df['index'].values, index=api_df['apiname']).to_dict()


        edge_index = self.build_mashup2api_relations(mashup_df, mashup_indices, api_indices, self.isDirected)
        mashup_edge_index = self.build_mashup_neighbors(mashup_df, self.jaccard_threshold, self.cosine_threshold)

        data = HeteroData()
        print("Building heterogeneous graph...")
        data['mashup'].x = mashup_features
        data['api'].x = api_features


        data['mashup', 'calls', 'api'].edge_index = edge_index
        data['mashup', 'neighbor_of', 'mashup'].edge_index = mashup_edge_index

        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

    def build_mashup2api_relations(self, mashup_df, mashup_indices, api_indices, isDirected=True):
        print("Building mashup-API edges...")
        edges = []
        for mashup, row in mashup_df.iterrows():
            mashup_idx = int(row['index'])

            for api_name in row.get('memberapis', []):
                if api_name in api_indices:
                    api_idx = api_indices[api_name]
                    edges.append((mashup_idx, api_idx))
        temp_edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()


        if isDirected:
            edge_index = temp_edge_index[[1, 0], :]

        else:
            edge_index_reversed = temp_edge_index[[1, 0], :]
            edge_index = torch.cat([temp_edge_index, edge_index_reversed], dim=1)

        return edge_index

    def build_mashup_neighbors(self, mashup_df, jaccard_threshold=0.01, cosine_threshold=0.5):
        print("Building mashup-mashup edges...")
        jaccard_matrix = self.calculate_jaccard_distance(mashup_df)
        cosine_similarity = self.calculate_semantic_similarity(mashup_df)

        neighbors = {}
        for idx1 in range(len(mashup_df)):
            for idx2 in range(idx1 + 1, len(mashup_df)):

                if jaccard_matrix[idx1, idx2] < jaccard_threshold and cosine_similarity[
                    idx1, idx2] > cosine_threshold:
                    if idx1 not in neighbors:
                        neighbors[idx1] = []
                    if idx2 not in neighbors:
                        neighbors[idx2] = []
                    neighbors[idx1].append(idx2)
                    neighbors[idx2].append(idx1)

        mashup_edge_list = []
        for src, dests in neighbors.items():
            for dest in dests:

                mashup_edge_list.append((src, dest))

        if mashup_edge_list:
            mashup_temp_edge_index = torch.tensor(mashup_edge_list, dtype=torch.long).t().contiguous()
            mashup_edge_index_reversed = mashup_temp_edge_index[[1, 0], :]
            mashup_edge_index = torch.cat([mashup_temp_edge_index, mashup_edge_index_reversed], dim=1)
        else:
            mashup_edge_index = torch.tensor([], dtype=torch.long)

        return mashup_edge_index

    def calculate_jaccard_distance(self, mashup_df):
        api_sets = {idx: set(apis) for idx, apis in zip(mashup_df['index'], mashup_df['memberapis'])}
        jaccard_matrix = np.zeros((len(mashup_df), len(mashup_df)))
        for idx1, apis1 in api_sets.items():
            for idx2, apis2 in api_sets.items():
                if idx1 != idx2:
                    jaccard_sim = len(apis1.intersection(apis2)) / float(len(apis1.union(apis2)))
                    jaccard_matrix[idx1, idx2] = 1 - jaccard_sim
        return jaccard_matrix

    def calculate_semantic_similarity(self, mashup_df):
        if 'feature' in mashup_df:
            embeddings = np.array(mashup_df['feature'].tolist())
            cosine_similarities = cosine_similarity(embeddings)
            return cosine_similarities
        else:
            print('Error: "feature" column is not in the dataframe.')
            return None
