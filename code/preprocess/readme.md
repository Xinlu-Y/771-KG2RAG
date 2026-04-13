# Data Preprocessing

The HotpotQA preprocessing pipeline is now split into three explicit offline stages:

1. Raw triplet extraction
2. Rule-based KG cleanup
3. Global entity normalization

Run all commands from `code/preprocess/`.

## HotpotQA

### 1. Extract raw triplets

```sh
python hotpot_extraction.py \
  --data_path ../../data/hotpotqa/hotpot_dev_distractor_v1.json \
  --out_dir ../../data/hotpotqa/kgs/extract_subkgs_raw
```

This writes one raw KG JSON file per document title into `extract_subkgs_raw/`.

### 2. Clean raw triplets

```sh
python clean_kg.py \
  --data_path ../../data/hotpotqa/hotpot_dev_distractor_v1.json \
  --input_dir ../../data/hotpotqa/kgs/extract_subkgs_raw \
  --output_dir ../../data/hotpotqa/kgs/extract_subkgs_clean
```

This stage removes malformed and low-quality triplets, strips prompt leakage, normalizes obvious title matches, and deduplicates repeated triplets.

### 3. Normalize entities globally

```sh
python entity_normalization.py \
  --data_path ../../data/hotpotqa/hotpot_dev_distractor_v1.json \
  --input_dir ../../data/hotpotqa/kgs/extract_subkgs_clean \
  --output_dir ../../data/hotpotqa/kgs/extract_subkgs_norm \
  --embed_model_name mxbai-embed-large \
  --neighbors_k 10 \
  --similarity_threshold 0.90
```

This stage performs:

- string-level normalization
- embedding-based nearest-neighbor search
- union-find clustering
- canonical-name rewriting for all KG files

The resulting normalized KG directory is `extract_subkgs_norm/`.
