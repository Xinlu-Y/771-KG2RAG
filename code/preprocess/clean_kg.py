import argparse
import os
import re
import string
import unicodedata
from collections import Counter

import ujson as json
from tqdm import tqdm


FEWSHOT_HEADS = {
    "scott derrickson",
    "a kiss for corliss",
    "shirley temple",
    "edward davis wood jr.",
    "ed wood",
}

GARBAGE_SUBSTRINGS = [
    "ere are the triplets",
    "ere are the extracted",
    "triplets:",
    "text:",
    "----",
    "extracted from the text",
    "following the example",
    "directly from the",
    "without any addi",
]

GENERIC_ENTITIES = {
    "he",
    "she",
    "they",
    "it",
    "this",
    "that",
    "these",
    "those",
    "the film",
    "the band",
    "the album",
    "the company",
    "the song",
    "the player",
    "the actor",
    "the actress",
    "the book",
    "the novel",
    "the series",
}


def ngram_overlap(span, sent, n=3):
    while (len(span) < n) or (len(sent) < n):
        n -= 1
    if n <= 0:
        return 0.0
    span = span.lower()
    sent = sent.lower()
    span_tokens = [token for token in span.split() if token not in string.punctuation]
    span_tokens = "".join(span_tokens)
    sent_tokens = [token for token in sent.split() if token not in string.punctuation]
    sent_tokens = "".join(sent_tokens)
    span_tokens = set(span_tokens[i : i + n] for i in range(len(span_tokens) - n + 1))
    sent_tokens = set(sent_tokens[i : i + n] for i in range(len(sent_tokens) - n + 1))
    overlap = span_tokens.intersection(sent_tokens)
    return float((len(overlap) + 0.01) / (len(span_tokens) + 0.01))


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_entity(entity):
    entity = normalize_text(entity)
    entity = entity.lstrip("<").rstrip(">")
    entity = entity.strip(" \t\r\n\"'`")
    entity = entity.strip(".,;: ")
    return normalize_text(entity)


def entity_key(entity):
    return clean_entity(entity).casefold()


def is_garbage(entity):
    clean = entity_key(entity)
    if "\n" in entity:
        return True
    if len(clean) > 120:
        return True
    return any(pat in clean for pat in GARBAGE_SUBSTRINGS)


def is_fewshot_leak(head, file_entity):
    head_lower = entity_key(head)
    file_lower = entity_key(file_entity)
    return any(fs in head_lower and fs not in file_lower for fs in FEWSHOT_HEADS)


def is_generic_entity(entity, normalized_title_lookup):
    clean = entity_key(entity)
    if clean in normalized_title_lookup:
        return False
    return clean in GENERIC_ENTITIES


def normalize_head(head, file_entity, threshold=0.80):
    if entity_key(head) == entity_key(file_entity):
        return file_entity
    score1 = ngram_overlap(head, file_entity)
    score2 = ngram_overlap(file_entity, head)
    if max(score1, score2) >= threshold:
        return file_entity
    return head


def load_known_titles(data_path):
    title_counter = Counter()
    if not data_path or not os.path.exists(data_path):
        return {}, {}

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for sample in data:
        for title, _sentences in sample.get("context", []):
            title_counter[title] += 1

    slug_to_title = {title.replace("/", "_"): title for title in title_counter}
    normalized_title_lookup = {entity_key(title): title for title in title_counter}
    return slug_to_title, normalized_title_lookup


def normalize_tail(tail, normalized_title_lookup):
    tail_key = entity_key(tail)
    if tail_key in normalized_title_lookup:
        return normalized_title_lookup[tail_key]
    if tail_key.startswith("the "):
        stripped = tail_key[4:]
        if stripped in normalized_title_lookup:
            return normalized_title_lookup[stripped]
    return tail


def clean_kg_file(kg, file_entity, normalized_title_lookup, stats):
    cleaned = {}
    for seq, triplets in kg.items():
        clean_triplets = []
        seen = set()
        for triplet in triplets:
            if len(triplet) != 3:
                stats["malformed_removed"] += 1
                continue

            h, r, t = triplet
            if is_garbage(h) or is_garbage(r) or is_garbage(t):
                stats["garbage_removed"] += 1
                continue

            h = clean_entity(h)
            r = clean_entity(r)
            t = clean_entity(t)
            if not h or not r or not t:
                stats["empty_removed"] += 1
                continue
            if h == t:
                stats["reflexive_removed"] += 1
                continue
            if is_fewshot_leak(h, file_entity):
                stats["fewshot_removed"] += 1
                continue
            if is_generic_entity(h, normalized_title_lookup) or is_generic_entity(t, normalized_title_lookup):
                stats["generic_removed"] += 1
                continue

            normalized_h = normalize_head(h, file_entity)
            if normalized_h != h:
                stats["heads_normalized"] += 1
            h = normalized_h

            normalized_t = normalize_tail(t, normalized_title_lookup)
            if normalized_t != t:
                stats["tails_normalized"] += 1
            t = normalized_t

            dedup_key = (entity_key(h), entity_key(r), entity_key(t))
            if dedup_key in seen:
                stats["deduped"] += 1
                continue
            seen.add(dedup_key)
            clean_triplets.append([h, r, t])

        if clean_triplets:
            cleaned[str(seq)] = clean_triplets
    return cleaned


def build_parser():
    parser = argparse.ArgumentParser(
        description="Rule-based cleanup for raw per-entity KG files."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../../data/hotpotqa/hotpot_dev_distractor_v1.json",
        help="Optional dataset file used to recover canonical document titles.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="../../data/hotpotqa/kgs/extract_subkgs_raw",
        help="Directory containing raw per-entity KG files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../../data/hotpotqa/kgs/extract_subkgs_clean",
        help="Directory to write cleaned KG files.",
    )
    return parser


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    slug_to_title, normalized_title_lookup = load_known_titles(args.data_path)

    files = sorted(f for f in os.listdir(args.input_dir) if f.endswith(".json"))
    print(f"Found {len(files)} raw KG files in {args.input_dir}")

    stats = Counter()
    all_heads = set()
    all_tails = set()

    for fname in tqdm(files, desc="Cleaning KG files"):
        file_slug = fname[:-5]
        file_entity = slug_to_title.get(file_slug, file_slug)
        with open(os.path.join(args.input_dir, fname), "r", encoding="utf-8") as f:
            kg = json.load(f)

        stats["total_before"] += sum(len(v) for v in kg.values())
        cleaned = clean_kg_file(kg, file_entity, normalized_title_lookup, stats)
        stats["total_after"] += sum(len(v) for v in cleaned.values())

        with open(os.path.join(args.output_dir, fname), "w", encoding="utf-8") as f:
            json.dump(cleaned, f)

        for triplets in cleaned.values():
            for h, _r, t in triplets:
                all_heads.add(h)
                all_tails.add(t)

    print("=" * 50)
    print(f"Triplets before cleaning: {stats['total_before']}")
    print(f"Triplets after cleaning:  {stats['total_after']}")
    print(f"Garbage removed:         {stats['garbage_removed']}")
    print(f"Malformed removed:       {stats['malformed_removed']}")
    print(f"Empty removed:           {stats['empty_removed']}")
    print(f"Reflexive removed:       {stats['reflexive_removed']}")
    print(f"Few-shot removed:        {stats['fewshot_removed']}")
    print(f"Generic removed:         {stats['generic_removed']}")
    print(f"Head normalizations:     {stats['heads_normalized']}")
    print(f"Tail normalizations:     {stats['tails_normalized']}")
    print(f"Duplicates removed:      {stats['deduped']}")
    print(f"Unique heads after:      {len(all_heads)}")
    print(f"Unique tails after:      {len(all_tails)}")
    print(f"Output directory:        {args.output_dir}")


if __name__ == "__main__":
    parser = build_parser()
    main(parser.parse_args())
