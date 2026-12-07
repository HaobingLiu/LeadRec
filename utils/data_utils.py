import numpy as np

def organize_api_interactions(data):
    interactions = data[('mashup', 'calls', 'api')].edge_index.numpy().T
    all_apis = set()
    called_apis_by_mashup = {}

    for api, mashup in interactions:
        if mashup not in called_apis_by_mashup:
            called_apis_by_mashup[mashup] = set()
        called_apis_by_mashup[mashup].add(api)
        all_apis.add(api)

    return all_apis, called_apis_by_mashup

def generate_negative_samples(edge_index, all_apis, called_apis_by_mashup):


    negative_edge_index = []
    for _, mashup in edge_index.numpy().T:

        not_called_apis = list(set(all_apis) - called_apis_by_mashup[mashup])
        neg_api = np.random.choice(not_called_apis)
        negative_edge_index.append([neg_api, mashup])
    return np.array(negative_edge_index).T

def get_mashup_num(data):
    return  data['mashup'].x.shape[0]

def get_api_num(data):
    return  data['api'].x.shape[0]

def get_input_size(data):
    return data['mashup'].x.shape[1]
