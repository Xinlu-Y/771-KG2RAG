import argparse
import os

import ujson as json
from tqdm import tqdm
from llama_index.llms.ollama import Ollama


def extract_triplets(llm, ctx):
    query = (
        "You are a triplet extractor. Extract (head, relation, tail) from the text.\n"
        "Rules:\n"
        "- Use each entity's full name as it first appears\n"
        "- Never use pronouns or abbreviations\n"
        "- Relations should be short lowercase phrases\n"
        "- Only extract facts explicitly stated in the text\n"
        "- One triplet per line, format: (head, relation, tail)\n"
        "\n"
        "Example:\n"
        'Text: "Scott Derrickson (born July 16, 1966) is an American director, '
        'screenwriter and producer."\n'
        "(Scott Derrickson, born_in, 1966)\n"
        "(Scott Derrickson, nationality, American)\n"
        "(Scott Derrickson, occupation, director)\n"
        "(Scott Derrickson, occupation, screenwriter)\n"
        "(Scott Derrickson, occupation, producer)\n"
        "\n"
        f'Text: "{ctx}"\n'
    )
    resp = llm.complete(query).text
    triplets = set()
    for line in resp.strip().split("\n"):
        line = line.strip()
        if not line.startswith("(") or not line.endswith(")"):
            continue
        inner = line[1:-1]
        tokens = inner.split(",")
        if len(tokens) != 3:
            continue

        h, r, t = (token.strip() for token in tokens)
        if not h or not r or not t:
            continue
        if (
            ("no " in h)
            or ("no " in t)
            or ("unknown" in h)
            or ("unknown" in t)
            or ("No " in h)
            or ("No " in t)
            or ("Unknown" in h)
            or ("Unknown" in t)
            or ("null" in h)
            or ("null" in t)
            or ("Null" in h)
            or ("Null" in t)
            or ("NULL" in h)
            or ("NULL" in t)
            or ("NO" in h)
            or ("NO" in r)
            or ("NO" in t)
            or (h == t)
        ):
            continue
        if (r not in ctx) and (t not in ctx):
            continue
        triplets.add((h, r, t))

    return [[h, r, t] for (h, r, t) in sorted(triplets)]


def load_data(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract raw KG triplets from HotpotQA contexts."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../../data/hotpotqa/hotpot_dev_distractor_v1.json",
        help="Path to the HotpotQA data JSON file.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="../../data/hotpotqa/kgs/extract_subkgs_raw",
        help="Directory for raw per-entity KG JSON files.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama3:8b",
        help="Ollama model used for triplet extraction.",
    )
    parser.add_argument(
        "--request_timeout",
        type=int,
        default=600,
        help="Timeout in seconds for each extraction request.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract entities even if the raw KG file already exists.",
    )
    return parser


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    data = load_data(args.data_path)
    llm = Ollama(model=args.model_name, request_timeout=args.request_timeout)

    triplets = {}
    created_count = 0
    skipped_count = 0

    for sample in tqdm(data, desc="Extracting raw triplets"):
        for title, sentences in sample["context"]:
            if title in triplets:
                continue

            out_path = os.path.join(args.out_dir, f'{title.replace("/", "_")}.json')
            if os.path.exists(out_path) and not args.overwrite:
                skipped_count += 1
                continue

            triplets[title] = {}
            for idx, sentence in enumerate(sentences):
                ctx_text = sentence if idx == 0 else f"{title}: {sentence}"
                ext_triplets = extract_triplets(llm, ctx_text)
                if ext_triplets:
                    triplets[title][idx] = ext_triplets

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(triplets[title], f)
            created_count += 1

    print(f"Raw KG extraction complete. New files: {created_count}, skipped: {skipped_count}")


if __name__ == "__main__":
    parser = build_parser()
    main(parser.parse_args())
