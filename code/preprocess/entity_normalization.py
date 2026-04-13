import argparse
import os
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import ujson as json
from tqdm import tqdm

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    faiss = None

from llama_index.embeddings.ollama import OllamaEmbedding


def normalize_entity_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    text = text.lstrip("<").rstrip(">")
    text = text.strip(" \t\r\n\"'`")
    text = text.strip(".,;: ")
    return text


def stage1_key(text):
    return normalize_entity_text(text).casefold()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return False
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
        return True


def iter_kg_files(input_dir):
    for fname in sorted(os.listdir(input_dir)):
        if fname.endswith(".json"):
            yield fname


def load_dataset_titles(data_path):
    if not data_path or not os.path.exists(data_path):
        return {}
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    title_lookup = {}
    for sample in data:
        for title, _sentences in sample.get("context", []):
            title_lookup[stage1_key(title)] = title
    return title_lookup


def collect_entities(input_dir, title_lookup):
    stage1_counter = Counter()
    surface_form_counter = defaultdict(Counter)
    kg_cache = {}

    for fname in tqdm(list(iter_kg_files(input_dir)), desc="Loading cleaned KG files"):
        with open(os.path.join(input_dir, fname), "r", encoding="utf-8") as f:
            kg = json.load(f)
        kg_cache[fname] = kg
        for triplets in kg.values():
            for h, _r, t in triplets:
                for entity in (h, t):
                    cleaned = normalize_entity_text(entity)
                    if not cleaned:
                        continue
                    key = stage1_key(cleaned)
                    stage1_counter[key] += 1
                    surface_form_counter[key][cleaned] += 1

    for title in title_lookup.values():
        cleaned = normalize_entity_text(title)
        if cleaned:
            key = stage1_key(cleaned)
            stage1_counter[key] += 1
            surface_form_counter[key][title] += 1

    return kg_cache, stage1_counter, surface_form_counter


def encode_entities(entities, embed_model, batch_size):
    vectors = []
    for start in tqdm(range(0, len(entities), batch_size), desc="Embedding entities"):
        batch = entities[start : start + batch_size]
        if hasattr(embed_model, "get_text_embedding_batch"):
            batch_vectors = embed_model.get_text_embedding_batch(batch)
        else:  # pragma: no cover - compatibility fallback
            batch_vectors = [embed_model.get_text_embedding(text) for text in batch]
        vectors.extend(batch_vectors)
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def build_ann_index(vectors):
    dim = vectors.shape[1]
    if faiss is None:
        return None

    if len(vectors) < 1000:
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        return index

    hnsw_index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw_index.hnsw.efSearch = 64
    hnsw_index.hnsw.efConstruction = 80
    hnsw_index.add(vectors)
    return hnsw_index


def search_neighbors(vectors, top_k):
    if len(vectors) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int64)

    k = min(top_k + 1, len(vectors))
    index = build_ann_index(vectors)
    if index is not None:
        scores, neighbors = index.search(vectors, k)
        return scores, neighbors

    scores = np.matmul(vectors, vectors.T)
    top_scores = []
    top_indices = []
    for row in scores:
        indices = np.argpartition(-row, k - 1)[:k]
        indices = indices[np.argsort(-row[indices])]
        top_indices.append(indices)
        top_scores.append(row[indices])
    return np.asarray(top_scores, dtype=np.float32), np.asarray(top_indices, dtype=np.int64)


def choose_canonical(cluster_keys, surface_form_counter, title_lookup):
    surface_counts = Counter()
    for key in cluster_keys:
        surface_counts.update(surface_form_counter[key])

    def rank(candidate):
        candidate_key = stage1_key(candidate)
        canonical_title = title_lookup.get(candidate_key)
        is_title = 1 if canonical_title == candidate else 0
        return (is_title, surface_counts[candidate], len(candidate), candidate.lower())

    best = max(surface_counts, key=rank)
    return title_lookup.get(stage1_key(best), best)


def build_canonical_map(entities, surface_form_counter, title_lookup, scores, neighbors, threshold):
    uf = UnionFind(len(entities))
    matched_pairs = 0

    for idx in range(len(entities)):
        for score, neighbor_idx in zip(scores[idx], neighbors[idx]):
            if neighbor_idx < 0 or neighbor_idx == idx:
                continue
            if score < threshold:
                continue
            if uf.union(idx, int(neighbor_idx)):
                matched_pairs += 1

    clusters = defaultdict(list)
    for idx in range(len(entities)):
        clusters[uf.find(idx)].append(entities[idx])

    canonical_map = {}
    for cluster_keys in clusters.values():
        canonical_name = choose_canonical(cluster_keys, surface_form_counter, title_lookup)
        for key in cluster_keys:
            canonical_map[key] = canonical_name

    return canonical_map, clusters, matched_pairs


def rewrite_kg_files(kg_cache, canonical_map, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    triplets_before = 0
    triplets_after = 0

    for fname, kg in tqdm(kg_cache.items(), desc="Rewriting normalized KG files"):
        rewritten = {}
        for seq, triplets in kg.items():
            deduped_triplets = []
            seen = set()
            triplets_before += len(triplets)
            for h, r, t in triplets:
                new_h = canonical_map.get(stage1_key(h), normalize_entity_text(h))
                new_t = canonical_map.get(stage1_key(t), normalize_entity_text(t))
                dedup_key = (stage1_key(new_h), stage1_key(r), stage1_key(new_t))
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                deduped_triplets.append([new_h, r, new_t])
            if deduped_triplets:
                rewritten[str(seq)] = deduped_triplets
                triplets_after += len(deduped_triplets)

        with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
            json.dump(rewritten, f)

    return triplets_before, triplets_after


def build_parser():
    parser = argparse.ArgumentParser(
        description="Global entity normalization for cleaned per-entity KG files."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../../data/hotpotqa/hotpot_dev_distractor_v1.json",
        help="Optional dataset file used to prefer known document titles as canonical names.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="../../data/hotpotqa/kgs/extract_subkgs_clean",
        help="Directory containing cleaned KG files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../../data/hotpotqa/kgs/extract_subkgs_norm",
        help="Directory to write normalized KG files.",
    )
    parser.add_argument(
        "--embed_model_name",
        type=str,
        default="mxbai-embed-large",
        help="Embedding model for entity ANN search.",
    )
    parser.add_argument(
        "--neighbors_k",
        type=int,
        default=10,
        help="Number of nearest neighbors to inspect per entity.",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.90,
        help="Cosine similarity threshold used for union-find merging.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--stats_path",
        type=str,
        default=None,
        help="Optional JSON path for normalization statistics.",
    )
    parser.add_argument(
        "--mapping_path",
        type=str,
        default=None,
        help="Optional JSON path for the stage1-key to canonical-name mapping.",
    )
    return parser


def main(args):
    title_lookup = load_dataset_titles(args.data_path)
    kg_cache, stage1_counter, surface_form_counter = collect_entities(args.input_dir, title_lookup)
    entities = sorted(stage1_counter)
    print(f"Unique stage-1 entities: {len(entities)}")

    embed_model = OllamaEmbedding(model_name=args.embed_model_name)
    vectors = encode_entities(entities, embed_model, args.batch_size)
    scores, neighbors = search_neighbors(vectors, args.neighbors_k)

    canonical_map, clusters, matched_pairs = build_canonical_map(
        entities,
        surface_form_counter,
        title_lookup,
        scores,
        neighbors,
        args.similarity_threshold,
    )
    triplets_before, triplets_after = rewrite_kg_files(kg_cache, canonical_map, args.output_dir)

    cluster_sizes = [len(cluster_keys) for cluster_keys in clusters.values()]
    stats = {
        "entities_before_stage2": len(entities),
        "entities_after_stage3": len(clusters),
        "matched_pairs": matched_pairs,
        "triplets_before_rewrite": triplets_before,
        "triplets_after_rewrite": triplets_after,
        "similarity_threshold": args.similarity_threshold,
        "neighbors_k": args.neighbors_k,
        "used_faiss": faiss is not None,
        "largest_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
        "average_cluster_size": float(sum(cluster_sizes) / len(cluster_sizes)) if cluster_sizes else 0.0,
    }

    if args.stats_path:
        with open(args.stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f)
    if args.mapping_path:
        with open(args.mapping_path, "w", encoding="utf-8") as f:
            json.dump(canonical_map, f)

    print("=" * 50)
    print(f"Stage-1 entities before clustering: {stats['entities_before_stage2']}")
    print(f"Canonical entities after clustering: {stats['entities_after_stage3']}")
    print(f"Matched pairs merged: {stats['matched_pairs']}")
    print(f"Triplets before rewrite: {stats['triplets_before_rewrite']}")
    print(f"Triplets after rewrite:  {stats['triplets_after_rewrite']}")
    print(f"FAISS enabled:           {stats['used_faiss']}")
    print(f"Output directory:        {args.output_dir}")


if __name__ == "__main__":
    parser = build_parser()
    main(parser.parse_args())
