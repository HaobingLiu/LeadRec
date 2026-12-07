import os
import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel


os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["HF_HUB_OFFLINE"] = "1"


def load_deepseek_model(model_path="./deepseek-7b-base"): # Replace with your local model path

    print("Loading the DeepSeek-7B-Base tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    tokenizer.padding_side = 'right'

    print("Loading the DeepSeek-7B-Base model...")
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )
    model.eval()
    return tokenizer, model


def build_prompt(item_type, name, desc, categories):


    cate_str = "; ".join(categories) if isinstance(categories, list) else str(categories)


    prompt = (
        f"Represent this {item_type} item for recommendation task. "
        f"Name: {name}. "
        f"Description: {desc}. "
        f"Categories: {cate_str}.\n"
        f"In summary, the core semantic feature is:"
    )
    return prompt


def get_llm_embedding(texts, tokenizer, model, max_length=512, batch_size=8):


    embeddings = []
    device = model.device


    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        print(f"Processing batch {i // batch_size + 1}/{len(texts) // batch_size + 1}")


        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(device)


        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)


        last_hidden = outputs.last_hidden_state
        attention_mask = inputs['attention_mask']


        sequence_lengths = attention_mask.sum(dim=1) - 1


        batch_emb = last_hidden[torch.arange(last_hidden.size(0), device=device), sequence_lengths]


        batch_emb = batch_emb.to(torch.float32).cpu().numpy()
        embeddings.append(batch_emb)


    embeddings = np.concatenate(embeddings, axis=0)
    return embeddings


def mashup_llm_encode(mashup_df, tokenizer, model):

    print("Generating mashup LLM embeddings...")

    mashup_prompts = []
    for _, row in mashup_df.iterrows():
        prompt = build_prompt(
            item_type='Mashup',
            name=row['mashupname'],
            desc=row['desc'],
            categories=row['all_category']
        )
        mashup_prompts.append(prompt)

    mashup_emb = get_llm_embedding(mashup_prompts, tokenizer, model)
    return mashup_emb


def api_llm_encode(api_df, tokenizer, model):

    print("Generating API LLM embeddings...")

    api_df['combined_category'] = api_df.apply(combine_categories, axis=1)
    api_prompts = []
    for _, row in api_df.iterrows():
        prompt = build_prompt(
            item_type='API',
            name=row['apiname'],
            desc=row['desc'],
            categories=row['combined_category']
        )
        api_prompts.append(prompt)

    api_emb = get_llm_embedding(api_prompts, tokenizer, model)
    return api_emb


def combine_categories(row):

    categories = set(row['sub_category']) if isinstance(row['sub_category'], list) else {row['sub_category']}
    if row['primary_category'] not in categories:
        categories.add(row['primary_category'])
    return sorted(list(categories))
