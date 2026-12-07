import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

from data_process.llm_embedding import load_deepseek_model, mashup_llm_encode, api_llm_encode


def get_embeddings(mashup_df, api_df):


    tokenizer, llm_model = load_deepseek_model()


    mashup_llm_emb = mashup_llm_encode(mashup_df, tokenizer, llm_model)
    api_llm_emb = api_llm_encode(api_df, tokenizer, llm_model)


    all_emb = np.concatenate([mashup_llm_emb, api_llm_emb], axis=0)
    global_mean = np.mean(all_emb, axis=0, keepdims=True)


    mashup_llm_emb = mashup_llm_emb - global_mean
    api_llm_emb = api_llm_emb - global_mean


    return mashup_llm_emb, api_llm_emb


def text_to_embedding(texts, model, device='cpu', batch_size=32):


    model.to(device)

    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True)


    embeddings = embeddings.cpu().tolist()

    return embeddings

def mashup_texts_encode(mashup_df, model_name, device='cpu'):
    model = SentenceTransformer(model_name)
    mashup_name = mashup_df['mashupname'].tolist()
    print("Converting mashup text to embeddings...")
    mashup_name_embed = text_to_embedding(mashup_name, model, device)

    mashup_desc = mashup_df['desc'].tolist()
    mashup_desc_embed = text_to_embedding(mashup_desc, model, device)

    mashup_cate = mashup_df['all_category'].tolist()
    mashup_cate_embed = text_to_embedding(mashup_cate, model, device)

    return mashup_name_embed, mashup_desc_embed, mashup_cate_embed


def api_texts_encode(api_df, model_name, device='cpu'):
    model = SentenceTransformer(model_name)
    api_name = api_df['apiname'].tolist()
    print("Converting API text to embeddings...")
    api_name_embed = text_to_embedding(api_name, model, device)

    api_desc = api_df['desc'].tolist()
    api_desc_embed = text_to_embedding(api_desc, model, device)

    api_cate = api_df['all_category'].tolist()
    api_cate_embed = text_to_embedding(api_cate, model, device)

    return api_name_embed, api_desc_embed, api_cate_embed

def combine_categories(row):
    categories = set(row['sub_category'])
    if row['primary_category'] not in categories:
        categories.add(row['primary_category'])
    return sorted(list(categories))


def categories_to_onehot(api_df, mashup_df):


    print("Processing one-hot vectors...")

    api_df['combined_category'] = api_df.apply(combine_categories, axis=1)

    mashup_one_hot = pd.get_dummies(mashup_df['all_category'].apply(pd.Series).stack()).groupby(level=0).sum()
    api_one_hot = pd.get_dummies(api_df['combined_category'].apply(pd.Series).stack()).groupby(level=0).sum()


    all_categories = mashup_one_hot.columns.union(api_one_hot.columns)


    mashup_one_hot_aligned = mashup_one_hot.reindex(columns=all_categories, fill_value=0)
    api_one_hot_aligned = api_one_hot.reindex(columns=all_categories, fill_value=0)

    return mashup_one_hot_aligned, api_one_hot_aligned
