import os


seed = 12345


import os.path as osp
import datetime
import torch
import torch.nn.functional as F
from models import LossWeightAdapter

import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.optim.lr_scheduler as lr_scheduler


from data_process import PWDataset, split_train_test_data, split_train_test_val_data
from models import bpr_loss
from metric import get_metrics
from utils import Cfg, get_input_size, get_mashup_num, organize_api_interactions, generate_negative_samples, get_api_num

from models import DiffModel
from types import SimpleNamespace
from models import HyperConv
import random
import numpy as np
import warnings
from utils import build_hypergraph_co, build_hypergraph_in

from models import VectorQuantizer

warnings.filterwarnings('ignore')


random.seed(seed)

np.random.seed(seed)

torch.manual_seed(seed)

torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def main(config_path):

    cfg = Cfg(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not osp.isdir(cfg.run_args.save_path):
        os.makedirs(cfg.run_args.save_path)


    dataset = PWDataset(cfg)
    data = dataset[0]


    mashupNum = get_mashup_num(data)
    apiNum = get_api_num(data)
    cfg.model_args.input_size = get_input_size(data)
    cfg.model_args.vq_dim = 256

    # all_apis, called_apis_by_mashup = organize_api_interactions(data)

    train_data, test_data, val_data = split_train_test_val_data(data, cfg)

    all_apis = set(range(mashupNum, mashupNum + apiNum))

    _, called_apis_by_mashup = organize_api_interactions(train_data)


    mashup_x_np, api_x_np = train_data['mashup'].x, train_data[
        'api'].x
    api2mashup_edge_index = train_data['mashup', 'calls', 'api'].edge_index
    mashup2mashup_edge_index = train_data['mashup', 'neighbor_of', 'mashup'].edge_index


    mashup_adj, _ = build_hypergraph_co(data['mashup'].x,
                                        0.6)

    api_adj, _ = build_hypergraph_co(data['api'].x, 0.7)

    invoke_adj, invoke_H = build_hypergraph_in(train_data['mashup', 'calls', 'api'].edge_index, mashupNum,
                                               apiNum)


    mashup_x = torch.tensor(mashup_x_np, dtype=torch.float32).to(device)
    api_x = torch.tensor(api_x_np, dtype=torch.float32).to(device)
    api2mashup_edge_index = api2mashup_edge_index.to(device)
    mashup2mashup_edge_index = mashup2mashup_edge_index.to(device)
    train_edge_index = train_data[('mashup', 'calls', 'api')].edge_index.to(device)
    mashup_adj = torch.tensor(mashup_adj, dtype=torch.float32).to(device)
    api_adj = torch.tensor(api_adj, dtype=torch.float32).to(device)
    invoke_adj = torch.tensor(invoke_adj, dtype=torch.float32).to(device)
    invoke_H = torch.tensor(invoke_H, dtype=torch.float32).to(device)

    vq = VectorQuantizer(
        num_embeddings=64,
        embed_dim=cfg.model_args.input_size,
        vq_dim=cfg.model_args.vq_dim
    )

    hyper_model = HyperConv(
        layers=3,
        embed_dim=cfg.model_args.input_size,
        vq_dim=cfg.model_args.vq_dim,
        mashupNum=mashupNum,
        temperature=0.07,
    )


    diff_args = SimpleNamespace(
        dim=cfg.model_args.vq_dim,
        timestamps=20,
        device=device,
        T_hat=3,
    )


    init_weights = np.array([1, 1, 1, 1, 5], dtype=np.float32)


    init_log_vars = -np.log(2 * init_weights)

    adaptive_weight = LossWeightAdapter.get_adaptive_weight_module(
        strategy=cfg.run_args.loss_weight_strategy,
        num_tasks=5,

        init_value=init_log_vars.tolist(),
    )


    if isinstance(adaptive_weight, torch.nn.Module):
        adaptive_weight = adaptive_weight.to(device)

    if cfg.run_args.do_train:
        print("do training ......")

        vq = vq.to(device)
        hyper_model = hyper_model.to(device)
        diff_model = DiffModel(diff_args).to(device)


        saved_path = cfg.run_args.save_path
        lr = cfg.run_args.lr
        lambda_ = cfg.run_args.lambda_
        num_epochs = cfg.run_args.num_epochs
        check_step = cfg.run_args.check_step
        K = cfg.run_args.K

        max_score = 0
        best_epoch = 0
        losses = []
        recalls = []
        precisions = []
        F1s = []
        MAPs = []
        ndcgs = []
        scores = []


        optimizer = torch.optim.Adam(
            list(vq.parameters()) + list(hyper_model.parameters()) + list(adaptive_weight.parameters()) + list(
                diff_model.parameters()),
            lr
        )


        scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=3000,
            T_mult=1,
            eta_min=lr / 10,
        )


        BPR_LOSS_WEIGHT = 1
        DIFF_LOSS_WEIGHT = 1
        BCE_LOSS_WEIGHT = 1
        CONTRASTIVE_LOSS_WEIGHT = 0.1


        print("Training model")
        switch_train = True
        for epoch in range(num_epochs):
            if switch_train == False:
                break
            vq.train()
            hyper_model.train()
            diff_model.train()


            _, vq_mashup_embedding = vq(mashup_x, tag='mashup')
            vq_loss, vq_api_embedding = vq(api_x, tag='api')


            mashup_embedding, api_embedding, api_contrastive_loss, mashup_contrastive_loss = hyper_model(
                mashup_adj, api_adj, invoke_adj, invoke_H, vq_mashup_embedding, vq_api_embedding
            )


            t = torch.randint(low=0, high=diff_args.timestamps, size=()).item()
            diff_loss, _ = diff_model(api_embedding, t, diff_mode='train')
            denoised_feats = diff_model(api_embedding, 0, diff_mode='infer')


            enhanced_mashup_emb = mashup_embedding
            enhanced_api_emb = denoised_feats

            neg_api2mashup_edge_index_np = generate_negative_samples(api2mashup_edge_index.cpu(), all_apis,
                                                                     called_apis_by_mashup)
            neg_api2mashup_edge_index = torch.from_numpy(neg_api2mashup_edge_index_np)
            neg_api2mashup_edge_index = neg_api2mashup_edge_index.to(device)
            pos_mashup_emb = enhanced_mashup_emb[train_edge_index[1]]
            pos_api_emb = enhanced_api_emb[train_edge_index[0] - mashupNum]
            neg_api_emb = enhanced_api_emb[neg_api2mashup_edge_index[0] - mashupNum]


            pos_mashup_emb_0 = mashup_x[train_edge_index[1]]
            pos_api_emb_0 = api_x[train_edge_index[0] - mashupNum]
            neg_api_emb_0 = api_x[neg_api2mashup_edge_index[0] - mashupNum]


            bpr_dif = bpr_loss(pos_mashup_emb, pos_mashup_emb_0, pos_api_emb, pos_api_emb_0, neg_api_emb, neg_api_emb_0,
                               lambda_)


            bpr_tot = bpr_dif


            rating_matrix = torch.matmul(enhanced_mashup_emb, enhanced_api_emb.T)

            rating_matrix = torch.nan_to_num(rating_matrix, nan=0.0, posinf=0.0, neginf=0.0)
            min_val = torch.min(rating_matrix)
            max_val = torch.max(rating_matrix)

            denom = torch.clamp(max_val - min_val, min=1e-6)
            rating_matrix = (rating_matrix - min_val) / denom


            label_matrix = torch.zeros((mashupNum, apiNum), device=device, dtype=rating_matrix.dtype)
            train_users = train_edge_index[1]
            train_items = train_edge_index[0] - mashupNum
            label_matrix[train_users, train_items] = 1.0


            p = torch.clamp(rating_matrix, 1e-6, 1 - 1e-6)
            p = torch.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
            bce_loss = F.binary_cross_entropy(p, label_matrix, reduction='mean')


            if isinstance(adaptive_weight, torch.nn.Module):
                total_loss, weights = adaptive_weight(
                    [bpr_tot, api_contrastive_loss, mashup_contrastive_loss, vq_loss, diff_loss],
                    return_weights=True
                )
            else:
                total_loss = adaptive_weight(
                    [bpr_tot, api_contrastive_loss, mashup_contrastive_loss, vq_loss, diff_loss])
                weights = adaptive_weight.get_weights()


            optimizer.zero_grad()
            total_loss.backward()


            optimizer.step()
            scheduler.step()


            print(f"{epoch} ", end='')

            if epoch != 0 and epoch % check_step == 0:

                print()
                current_lr = optimizer.param_groups[0]['lr']
                vq.eval()
                hyper_model.eval()
                diff_model.eval()


                vq = vq.to('cpu')
                hyper_model = hyper_model.to('cpu')
                mashup_adj = mashup_adj.to('cpu')
                api_adj = api_adj.to('cpu')
                invoke_adj = invoke_adj.to('cpu')
                invoke_H = invoke_H.to('cpu')


                diff_model = diff_model.to('cpu')


                eval_ks = [5, 10, 15, 20]
                metrics_by_k = {}
                for eval_k in eval_ks:
                    eval_recall, eval_precision, eval_ndcg, eval_f1, eval_map_value = get_metrics(
                        vq, hyper_model, train_data, val_data, eval_k, mashupNum,
                        mashup_adj, api_adj, invoke_adj, invoke_H, diff_model, None
                    )
                    metrics_by_k[eval_k] = {
                        'recall': eval_recall,
                        'precision': eval_precision,
                        'ndcg': eval_ndcg,
                        'f1': eval_f1,
                        'map': eval_map_value
                    }


                if K in metrics_by_k:
                    recall = metrics_by_k[K]['recall']
                    precision = metrics_by_k[K]['precision']
                    ndcg = metrics_by_k[K]['ndcg']
                    f1 = metrics_by_k[K]['f1']
                    map_value = metrics_by_k[K]['map']
                else:
                    recall, precision, ndcg, f1, map_value = get_metrics(
                        vq, hyper_model, train_data, val_data, K, mashupNum,
                        mashup_adj, api_adj, invoke_adj, invoke_H, diff_model, None
                    )
                score = 0.75 * recall + 0.25 * ndcg

                losses.append(total_loss.item())
                recalls.append(recall)
                precisions.append(precision)
                ndcgs.append(ndcg)
                scores.append(score)
                F1s.append(f1)
                MAPs.append(map_value)

                if score > max_score:
                    max_score = score
                    best_epoch = epoch

                    torch.save({
                        'epoch': epoch,
                        'score': score,
                        'vq_state_dict': vq.state_dict(),
                        'hyper_model_state_dict': hyper_model.state_dict(),
                        'diff_model_state_dict': diff_model.state_dict(),
                    }, os.path.join(saved_path, 'best_checkpoint.pt'))

                    print(f"Model saved successfully at epoch: {epoch}, score: {score}")
                    print("*" * 150)
                    print("*" * 150)
                    print("*" * 150)
                    print("*" * 150)
                    print("*" * 150)

                vq = vq.to(device)
                hyper_model = hyper_model.to(device)
                mashup_adj = mashup_adj.to(device)
                api_adj = api_adj.to(device)
                invoke_adj = invoke_adj.to(device)
                invoke_H = invoke_H.to(device)
                diff_model = diff_model.to(device)


                print(f'Epoch {epoch} detailed evaluation results:')
                for eval_k in eval_ks:
                    print(
                        f"K={eval_k:2d} | "
                        f"Recall: {metrics_by_k[eval_k]['recall']:.6f} | "
                        f"Precision: {metrics_by_k[eval_k]['precision']:.6f} | "
                        f"NDCG: {metrics_by_k[eval_k]['ndcg']:.6f} | "
                        f"F1: {metrics_by_k[eval_k]['f1']:.6f} | "
                        f"MAP: {metrics_by_k[eval_k]['map']:.6f}"
                    )
                print(f'lr: {current_lr:.6f} | loss: {total_loss.item():.6f} | score@{K}: {score:.6f}')
                weights = adaptive_weight.get_weights()
                log_vars = adaptive_weight.get_log_vars()
                print(f"Task weights: {weights}")
                print(f"Log variances: {log_vars}")
                print(f"Best epoch: {best_epoch}")
            else:

                losses.append(total_loss.item())


        best_checkpoint_path = os.path.join(saved_path, 'best_checkpoint.pt')

        if not os.path.isfile(best_checkpoint_path):
            raise FileNotFoundError(
                f"Best model file not found: {best_checkpoint_path}"
            )


        vq = vq.to('cpu')
        hyper_model = hyper_model.to('cpu')
        diff_model = diff_model.to('cpu')

        mashup_adj = mashup_adj.to('cpu')
        api_adj = api_adj.to('cpu')
        invoke_adj = invoke_adj.to('cpu')
        invoke_H = invoke_H.to('cpu')


        checkpoint = torch.load(
            best_checkpoint_path,
            map_location='cpu'
        )

        vq.load_state_dict(checkpoint['vq_state_dict'])
        hyper_model.load_state_dict(
            checkpoint['hyper_model_state_dict']
        )
        diff_model.load_state_dict(
            checkpoint['diff_model_state_dict']
        )


        vq.eval()
        hyper_model.eval()
        diff_model.eval()

        test_ks = [5, 10, 15, 20]

        print("\n" + "=" * 60)
        print(
            f"Loading the best model for testing: "
            f"Epoch {checkpoint['epoch']}, "
            f"validation score {checkpoint['score']:.6f}"
        )
        print("Detailed test-set evaluation results:")

        with torch.no_grad():
            for test_k in test_ks:
                test_recall, test_precision, test_ndcg, test_f1, test_map_value = get_metrics(
                    vq,
                    hyper_model,
                    train_data,
                    test_data,
                    test_k,
                    mashupNum,
                    mashup_adj,
                    api_adj,
                    invoke_adj,
                    invoke_H,
                    diff_model,
                    None
                )

                print(
                    f"K={test_k:2d} | "
                    f"Recall: {test_recall:.6f} | "
                    f"Precision: {test_precision:.6f} | "
                    f"NDCG: {test_ndcg:.6f} | "
                    f"F1: {test_f1:.6f} | "
                    f"MAP: {test_map_value:.6f}"
                )

        print("=" * 60)


    print(data)


if __name__ == '__main__':
    config_path = 'conf_0_0.01_0.5.yml'
    print(config_path)
    main(config_path)
