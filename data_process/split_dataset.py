import torch
from sklearn.model_selection import train_test_split


def split_train_test_val_data(data, cfg):


    train_size = cfg.dataset_args.train_size
    test_size = cfg.dataset_args.test_size
    val_size = cfg.dataset_args.val_size
    random_state = cfg.dataset_args.random_state

    if not (train_size + test_size + val_size) == 1.0:
        raise ValueError("The sum of train_size, test_size, and val_size must equal 1.")

    amedge_index = data[('mashup', 'calls', 'api')].edge_index.cpu().numpy().T
    mmedge_index = data[('mashup', 'neighbor_of', 'mashup')].edge_index.cpu().numpy().T


    amtrain_edges, amtemp_val_edges = train_test_split(amedge_index, test_size=(1.0 - train_size), random_state=random_state)
    mmtrain_edges, mmtemp_val_edges = train_test_split(mmedge_index, test_size=(1.0 - train_size),
                                                        random_state=random_state)


    amtest_edges, amval_edges = train_test_split(amtemp_val_edges, test_size=val_size / (val_size + test_size),
                                             random_state=random_state)
    mmtest_edges, mmval_edges = train_test_split(mmtemp_val_edges, test_size=val_size / (val_size + test_size),
                                                 random_state=random_state)


    amtrain_edge_index = torch.tensor(amtrain_edges.T, dtype=torch.long)
    amtest_edge_index = torch.tensor(amtest_edges.T, dtype=torch.long)
    amval_edge_index = torch.tensor(amval_edges.T, dtype=torch.long)
    mmtrain_edge_index = torch.tensor(mmtrain_edges.T, dtype=torch.long)
    mmtest_edge_index = torch.tensor(mmtest_edges.T, dtype=torch.long)
    mmval_edge_index = torch.tensor(mmval_edges.T, dtype=torch.long)


    train_data = data.clone()
    train_data[('mashup', 'calls', 'api')].edge_index = amtrain_edge_index
    train_data[('mashup', 'neighbor_of', 'mashup')].edge_index = mmtrain_edge_index

    test_data = data.clone()
    test_data[('mashup', 'calls', 'api')].edge_index = amtest_edge_index
    test_data[('mashup', 'neighbor_of', 'mashup')].edge_index = mmtest_edge_index

    val_data = data.clone()
    val_data[('mashup', 'calls', 'api')].edge_index = amval_edge_index
    val_data[('mashup', 'neighbor_of', 'mashup')].edge_index = mmval_edge_index

    return train_data, test_data, val_data


def split_train_test_data(data, cfg):

    train_size = cfg.dataset_args.train_size
    test_size = cfg.dataset_args.test_size
    random_state = cfg.dataset_args.random_state

    if not (train_size + test_size + test_size) == 1.0:
        raise ValueError("The sum of train_size, test_size must equal 1.")

    edge_index = data[('mashup', 'calls', 'api')].edge_index.cpu().numpy().T


    train_edges, test_edges = train_test_split(edge_index, test_size=(1.0 - train_size), random_state=random_state)


    train_edge_index = torch.tensor(train_edges.T, dtype=torch.long)
    test_edge_index = torch.tensor(test_edges.T, dtype=torch.long)


    train_data = data.clone()
    train_data[('mashup', 'calls', 'api')].edge_index = train_edge_index


    test_data = data.clone()
    test_data[('mashup', 'calls', 'api')].edge_index = test_edge_index

    return train_data, test_data
