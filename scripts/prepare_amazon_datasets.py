"""
Preprocess Amazon datasets for LLMPRO reproduction.
Supports Amazon_Toys_and_Games, Amazon_Tools_and_Home_Improvement, etc.

Steps:
1. Load raw {Dataset}.inter and {Dataset}.item
2. Filter interactions with rating >= 4
3. Apply 5-core filtering
4. Remap user_id and item_id to contiguous integers starting from 1
5. Save {dataset}.inter (all interactions for RecBole leave-one-out split)
6. Build description = title + sales_type + categories
7. Encode descriptions with the selected encoders (--encoders):
   mpnet (local all-mpnet-base-v2, 768-dim) -> llm_embedding
   bge (BAAI/bge-large-en-v1.5, 1024-dim, normalized) -> bge_embedding
   qwen3-0.6b / qwen3-4b / qwen3-8b (Qwen3-Embedding, 1024/2560/4096-dim,
   bf16, normalized) -> qwen3_0d6b_embedding / qwen3_4b_embedding / qwen3_8b_embedding
8. Save {dataset}.item with item_id, description, and one embedding column per encoder
"""

import os
import re
import ast
import argparse
import numpy as np
import pandas as pd
import torch
from collections import Counter
from pathlib import Path
from sentence_transformers import SentenceTransformer

RAW_ROOT = "raw_data"
OUT_ROOT = "dataset"
LOCAL_MPNET = os.environ.get("LOCAL_MPNET_PATH", "sentence-transformers/all-mpnet-base-v2")
# BGE-large-en-v1.5 is resolved from the HF cache (HF_HOME). Download first, e.g.:
#   HF_ENDPOINT=https://hf-mirror.com hf download BAAI/bge-large-en-v1.5
BGE_MODEL = "BAAI/bge-large-en-v1.5"

# encoder name -> config dict:
#   model:      local path or HF model id (resolved from HF_HOME cache)
#   col:        output column base name in the .item file
#   normalize:  L2-normalize embeddings (recommended for bge/qwen3)
#   batch_size: encode batch size (large models need small batches)
#   kwargs:     extra SentenceTransformer model_kwargs (e.g. torch_dtype)
ENCODERS = {
    "mpnet": {"model": LOCAL_MPNET, "col": "llm_embedding",
              "normalize": False, "batch_size": 256, "kwargs": {}},
    "bge": {"model": BGE_MODEL, "col": "bge_embedding",
            "normalize": True, "batch_size": 256, "kwargs": {}},
    # Qwen3-Embedding (last-token pooling, dims: 0.6B=1024, 4B=2560, 8B=4096).
    # bf16 to keep GPU memory manageable for 4B/8B.
    # NOTE: qwen3 architecture requires transformers>=4.51 — run with the base
    # conda env (transformers 5.x), NOT the recbole env (transformers 4.41).
    # mpnet is the opposite: its old .bin weights only load in the recbole env.
    "qwen3-0.6b": {"model": "Qwen/Qwen3-Embedding-0.6B", "col": "qwen3_0d6b_embedding",
                   "normalize": True, "batch_size": 64, "kwargs": {"torch_dtype": "bfloat16"}},
    "qwen3-4b": {"model": "Qwen/Qwen3-Embedding-4B", "col": "qwen3_4b_embedding",
                 "normalize": True, "batch_size": 16, "kwargs": {"torch_dtype": "bfloat16"}},
    "qwen3-8b": {"model": "Qwen/Qwen3-Embedding-8B", "col": "qwen3_8b_embedding",
                 "normalize": True, "batch_size": 8, "kwargs": {"torch_dtype": "bfloat16"}},
}


# Map raw dataset names to RecBole dataset dir/yaml names.
DATASET_DIR_MAP = {
    "Amazon_Toys_and_Games": "amazon-toys-games",
    "Amazon_Tools_and_Home_Improvement": "amazon-tools-home-improvement",
    "Amazon_Office_Products": "amazon-office-products",
    "Amazon_Beauty": "amazon-beauty",
}


def dataset_name_to_dir(name):
    """Convert raw dataset name to RecBole dataset dir name."""
    if name in DATASET_DIR_MAP:
        return DATASET_DIR_MAP[name]
    return name.lower().replace("_", "-")


def k_core_filter(df, user_col="user_id", item_col="item_id", k=5):
    """Iteratively remove users/items with fewer than k interactions."""
    while True:
        user_counts = Counter(df[user_col])
        item_counts = Counter(df[item_col])
        bad_users = {u for u, c in user_counts.items() if c < k}
        bad_items = {i for i, c in item_counts.items() if c < k}
        if not bad_users and not bad_items:
            break
        df = df[~df[user_col].isin(bad_users) & ~df[item_col].isin(bad_items)]
    return df.copy()


def remap_ids(df, col):
    """Map IDs to contiguous integers starting from 1."""
    unique_ids = sorted(df[col].unique())
    id_map = {old_id: new_id for new_id, old_id in enumerate(unique_ids, start=1)}
    df[col] = df[col].map(id_map)
    return df, id_map


def build_description(row):
    """Concatenate title, sales_type, and categories into a description string."""
    parts = []
    if pd.notna(row.get("title")) and str(row["title"]).strip():
        parts.append(f"Title: {row['title']}")
    if pd.notna(row.get("sales_type")) and str(row["sales_type"]).strip():
        parts.append(f"Sales: type {row['sales_type']}")
    cats = row.get("categories")
    if pd.notna(cats) and str(cats).strip():
        parts.append(f"Categories: {cats}.")
    return "; ".join(parts)


def preprocess_dataset(raw_name, encoders=("mpnet",), raw_root=RAW_ROOT, output_root=OUT_ROOT):
    raw_dir = os.path.join(raw_root, raw_name)
    dataset_dir = dataset_name_to_dir(raw_name)
    out_dir = os.path.join(output_root, dataset_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load interactions
    inter_path = os.path.join(raw_dir, f"{raw_name}.inter")
    inter_df = pd.read_csv(inter_path, sep="\t")
    col_map = {c: c.split(":")[0] for c in inter_df.columns}
    inter_df = inter_df.rename(columns=col_map)
    print(f"[{raw_name}] Loaded interactions: {len(inter_df)}")

    # 2. Filter rating >= 4
    inter_df = inter_df[inter_df["rating"] >= 4].copy()
    print(f"[{raw_name}] After rating>=4 filter: {len(inter_df)}")

    # 3. 5-core filter
    inter_df = k_core_filter(inter_df, user_col="user_id", item_col="item_id", k=5)
    print(
        f"[{raw_name}] After 5-core filter: {len(inter_df)} interactions, "
        f"{inter_df['user_id'].nunique()} users, "
        f"{inter_df['item_id'].nunique()} items"
    )

    # 4. Remap IDs
    original_items = set(inter_df["item_id"].unique())
    inter_df, user_map = remap_ids(inter_df, "user_id")
    inter_df, item_map = remap_ids(inter_df, "item_id")

    # 5. Save .inter file
    out_inter = inter_df[["user_id", "item_id", "rating", "timestamp"]].copy()
    out_inter.columns = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]
    out_inter_path = os.path.join(out_dir, f"{dataset_dir}.inter")
    out_inter.to_csv(out_inter_path, sep="\t", index=False)
    print(f"[{raw_name}] Saved {out_inter_path}")

    # 6. Load and filter item features
    item_path = os.path.join(raw_dir, f"{raw_name}.item")
    item_df = pd.read_csv(item_path, sep="\t", low_memory=False)
    item_col_map = {c: c.split(":")[0] for c in item_df.columns}
    item_df = item_df.rename(columns=item_col_map)

    item_df = item_df[item_df["item_id"].isin(original_items)].copy()
    item_df["item_id"] = item_df["item_id"].map(item_map)

    # 7. Build description
    item_df["description"] = item_df.apply(build_description, axis=1)

    # 8. Encode descriptions with the selected encoders
    device = "cuda" if torch.cuda.is_available() else "cpu"
    descriptions = item_df["description"].astype(str).tolist()

    def format_embedding(vec):
        return "[" + ", ".join([f"{x:.6f}" for x in vec]) + "]"

    for enc in encoders:
        cfg = ENCODERS[enc]
        print(f"[{raw_name}] Loading {enc} model ({cfg['model']}) ...")
        model = SentenceTransformer(cfg["model"], device=device, model_kwargs=cfg["kwargs"])
        print(f"[{raw_name}] Encoding {len(descriptions)} item descriptions with {enc} ...")
        embeddings = model.encode(
            descriptions,
            batch_size=cfg["batch_size"],
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=cfg["normalize"],
        )
        print(f"[{raw_name}] {enc} embeddings shape: {embeddings.shape}")
        item_df[cfg["col"]] = [format_embedding(vec) for vec in embeddings]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # 9. Save .item file (merge with existing file so previously computed
    # encoder columns are preserved; current encoders' columns are overwritten)
    out_cols = ["item_id", "description"] + [ENCODERS[e]["col"] for e in encoders]
    out_item = item_df[out_cols].copy()
    out_item.columns = (
        ["item_id:token", "description:token_seq"]
        + [f"{ENCODERS[e]['col']}:token_seq" for e in encoders]
    )
    out_item_path = os.path.join(out_dir, f"{dataset_dir}.item")
    if os.path.exists(out_item_path):
        existing = pd.read_csv(out_item_path, sep="\t")
        extra_cols = [
            c for c in existing.columns
            if c not in out_item.columns and c != "item_id:token"
        ]
        if extra_cols:
            out_item = out_item.merge(
                existing[["item_id:token"] + extra_cols], on="item_id:token", how="left"
            )
            print(f"[{raw_name}] Merged existing columns: {extra_cols}")
    out_item.to_csv(out_item_path, sep="\t", index=False)
    print(f"[{raw_name}] Saved {out_item_path}")

    # Save ID maps
    pd.DataFrame(list(user_map.items()), columns=["original_user_id", "remapped_user_id"]).to_csv(
        os.path.join(out_dir, "user_id_map.csv"), index=False
    )
    pd.DataFrame(list(item_map.items()), columns=["original_item_id", "remapped_item_id"]).to_csv(
        os.path.join(out_dir, "item_id_map.csv"), index=False
    )

    print(f"[{raw_name}] Preprocessing done.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "datasets",
        nargs="+",
        help="Raw dataset names under RAW_ROOT, e.g. Amazon_Toys_and_Games",
    )
    parser.add_argument(
        "--encoders",
        nargs="+",
        choices=sorted(ENCODERS.keys()),
        default=["mpnet"],
        help="Text encoders to run. mpnet -> llm_embedding (768-d, default); "
        "bge -> bge_embedding (1024-d); "
        "qwen3-0.6b/4b/8b -> qwen3_*_embedding (1024/2560/4096-d).",
    )
    parser.add_argument("--raw-root", default=RAW_ROOT, help="directory containing the raw atomic datasets")
    parser.add_argument("--output-root", default=OUT_ROOT, help="directory for processed datasets")
    parser.add_argument("--mpnet-model", default=LOCAL_MPNET, help="MPNet model ID or local checkpoint path")
    args = parser.parse_args()
    ENCODERS["mpnet"]["model"] = args.mpnet_model

    for raw_name in args.datasets:
        preprocess_dataset(raw_name, encoders=args.encoders, raw_root=args.raw_root, output_root=args.output_root)


if __name__ == "__main__":
    main()
