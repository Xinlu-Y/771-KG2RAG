"""
Experiment runner for KG2RAG ablation study.
Supports 4 modes:
  1. naive_rag       - Vector retrieval only
  2. rag_reranker    - Vector retrieval + reranker
  3. rag_kg          - Vector retrieval + KG expansion (no graph filter)
  4. kgrag           - Full KG2RAG (expansion + graph filter + reranker)

Supports 2 settings:
  - distractor: per-sample index (10 paragraphs each)
  - fullwiki:   global index built from all samples' contexts

Usage:
  cd code
  # distractor (default)
  python run_experiments.py --mode kgrag --num_samples 500
  # fullwiki
  python run_experiments.py --mode kgrag --num_samples 500 --setting fullwiki
"""

import os
import copy
import ujson as json
import argparse
from tqdm import tqdm
from FlagEmbedding import FlagReranker
from llama_index.core import Settings, VectorStoreIndex, PromptTemplate, StorageContext, load_index_from_storage
from llama_index.llms.ollama import Ollama
from llama_index.core.schema import TextNode
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.response_synthesizers import ResponseMode
from util.kg_post_processor import NaivePostprocessor, KGRetrievePostProcessor, ngram_overlap, GraphFilterPostProcessor
from util.kg_response_synthesizer import get_response_synthesizer

import logging
logging.basicConfig(level=logging.WARNING)
logging.getLogger('httpx').setLevel(logging.CRITICAL)


def read_data(args):
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if args.num_samples > 0:
        data = data[:args.num_samples]
    print(f'Loaded {len(data)} samples')
    return data


def init_model(args):
    Settings.llm = Ollama(model=args.model_name, request_timeout=200)
    Settings.embed_model = OllamaEmbedding(model_name=args.embed_model_name)


def read_kg(args, data):
    ents = set()
    for sample in data:
        for ctx in sample['context']:
            ents.add(ctx[0])
    kg_dir = args.kg_dir
    doc2kg = dict()
    print('Loading KGs...')
    for ent in tqdm(ents):
        subkg_path = os.path.join(kg_dir, f'{ent.replace("/", "_")}.json')
        if os.path.exists(subkg_path):
            with open(subkg_path, 'r', encoding='utf-8') as f:
                subkg = json.load(f)
                repkg = copy.deepcopy(subkg)
                if subkg and len(subkg.keys()) > 0:
                    for seq in subkg.keys():
                        if len(repkg[seq]) == 0:
                            del repkg[seq]
                    if len(repkg.keys()) > 0:
                        doc2kg[ent] = repkg
    print(f'Loaded KGs for {len(doc2kg)} entities')
    return doc2kg


def build_sample_context(sample, kg):
    """Extract ents, subkg, doc_chunks, chunks_index from a single sample's context."""
    ents = set()
    subkg = dict()
    doc_chunks = []
    chunks_index = dict()

    ctxs = sample['context']
    ents = [ctx[0] for ctx in ctxs]
    for ctx in ctxs:
        ent = ctx[0]
        chunks_index[ent] = {}
        for i in range(len(ctx[1])):
            if (ent in kg) and (str(i) in kg[ent]) and (len(kg[ent][str(i)]) > 0):
                if ent not in subkg:
                    subkg[ent] = dict()
                target_kg = kg[ent][str(i)]
                for triplet in target_kg:
                    h, r, t = triplet
                    if max(ngram_overlap(h, ent), ngram_overlap(ent, h)) >= 0.80:
                        triplet[0] = ent
                    if max(ngram_overlap(t, ent), ngram_overlap(ent, t)) >= 0.80:
                        triplet[2] = ent
                subkg[ent][str(i)] = target_kg
            text = f'{ent}: {ctx[1][i]}'
            doc_chunk = TextNode(text=text, id_=f'{ent}##{str(i)}')
            doc_chunks.append(doc_chunk)
            chunks_index[ent][str(i)] = text

    return ents, subkg, doc_chunks, chunks_index


def build_query_engine(args, retriever, ents, subkg, chunks_index, bge_reranker):
    """Build a RetrieverQueryEngine with post-processors based on mode."""
    qa_rag_template_str = 'Context information is below.\n{context_str}\nThink step by step but give a short factoid answer (as few words as possible) based on the context and your own knowledge.\nQ: Were Scott Derrickson and Ed Wood of the same nationality?\nA: Yes.\nQ: Who was born earlier, Emma Bull or Virginia Woolf?\nA: Adeline Virginia Woolf.\nQ: The arena where the Lewiston Maineiacs played their home games can seat how many people?\nA: 3,677 seated.\nQ: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?\nA: Chief of Protocol.\n---------------------\nQ: {query_str}\nA: '
    qa_rag_prompt_template = PromptTemplate(qa_rag_template_str)
    response_synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.COMPACT, text_qa_template=qa_rag_prompt_template
    )

    post_processors = []

    if args.mode in ['rag_kg', 'kgrag']:
        expansion_pp = KGRetrievePostProcessor(
            dataset='hotpotqa', ents=ents, doc2kg=subkg, chunks_index=chunks_index
        )
        post_processors.append(expansion_pp)

    if args.mode in ['rag_reranker', 'kgrag']:
        filter_pp = GraphFilterPostProcessor(
            dataset='hotpotqa', use_tpt=False, topk=args.top_k,
            ents=ents, doc2kg=subkg, chunks_index=chunks_index, reranker=bge_reranker
        )
        post_processors.append(filter_pp)

    naive_pp = NaivePostprocessor(dataset='hotpotqa')
    post_processors.append(naive_pp)

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=post_processors,
    )
    return query_engine


def process_sample_distractor(args, sample, kg, bge_reranker):
    """Distractor setting: build per-sample index and query."""
    sample_id = sample['_id']
    sample_question = sample['question']

    ents, subkg, doc_chunks, chunks_index = build_sample_context(sample, kg)

    index = VectorStoreIndex(doc_chunks)
    retriever = VectorIndexRetriever(index=index, similarity_top_k=args.top_k)
    query_engine = build_query_engine(args, retriever, ents, subkg, chunks_index, bge_reranker)

    try:
        response = query_engine.query(sample_question)
        prediction = response.response
        sps = [
            [source_node.node.id_.split('##')[0], int(source_node.node.id_.split('##')[1])]
            for source_node in response.source_nodes
        ]
        sps = [[ent, seq] for ent, seq in sps if seq >= 0]
    except Exception as e:
        print(f'Sample {sample_id}, Error: {e}')
        prediction = ''
        sps = []
    return sample_id, prediction, sps


def build_global_index(args, data, kg):
    """Fullwiki setting: build a single global index from all samples' contexts."""
    all_ents = set()
    all_subkg = dict()
    all_doc_chunks = []
    all_chunks_index = dict()

    for sample in data:
        ents, subkg, doc_chunks, chunks_index = build_sample_context(sample, kg)
        for ent in ents:
            all_ents.add(ent)
        for ent, seqs in subkg.items():
            if ent not in all_subkg:
                all_subkg[ent] = dict()
            all_subkg[ent].update(seqs)
        all_doc_chunks.extend(doc_chunks)
        for ent, seqs in chunks_index.items():
            if ent not in all_chunks_index:
                all_chunks_index[ent] = dict()
            all_chunks_index[ent].update(seqs)

    # Deduplicate chunks by id
    seen_ids = set()
    unique_chunks = []
    for chunk in all_doc_chunks:
        if chunk.id_ not in seen_ids:
            seen_ids.add(chunk.id_)
            unique_chunks.append(chunk)

    persist_dir = args.persist_dir
    if persist_dir and os.path.exists(persist_dir):
        print(f'Loading index from {persist_dir}')
        sc = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(sc)
    else:
        print(f'Building global index from {len(unique_chunks)} chunks...')
        index = VectorStoreIndex(unique_chunks, show_progress=True)
        if persist_dir:
            os.makedirs(persist_dir, exist_ok=True)
            index.storage_context.persist(persist_dir=persist_dir)
            print(f'Index persisted to {persist_dir}')

    return index, all_ents, all_subkg, all_chunks_index


def run_experiment(args, data, kg):
    bge_reranker = None
    if args.mode in ['rag_reranker', 'kgrag']:
        print(f'Loading reranker from {args.reranker}...')
        bge_reranker = FlagReranker(model_name_or_path=args.reranker, device='cpu')

    prediction = {'answer': {}, 'sp': {}}

    if args.setting == 'fullwiki':
        index, all_ents, all_subkg, all_chunks_index = build_global_index(args, data, kg)
        retriever = VectorIndexRetriever(index=index, similarity_top_k=args.top_k)
        query_engine = build_query_engine(
            args, retriever, all_ents, all_subkg, all_chunks_index, bge_reranker
        )
        for sample in tqdm(data, desc=f'Running {args.mode} (fullwiki)'):
            sample_id = sample['_id']
            try:
                response = query_engine.query(sample['question'])
                pred = response.response
                sps = [
                    [sn.node.id_.split('##')[0], int(sn.node.id_.split('##')[1])]
                    for sn in response.source_nodes
                ]
                sps = [[ent, seq] for ent, seq in sps if seq >= 0]
            except Exception as e:
                print(f'Sample {sample_id}, Error: {e}')
                pred = ''
                sps = []
            prediction['answer'][sample_id] = pred
            prediction['sp'][sample_id] = sps
    else:
        for sample in tqdm(data, desc=f'Running {args.mode} (distractor)'):
            sample_id, sample_prediction, sample_sps = process_sample_distractor(
                args, sample, kg, bge_reranker
            )
            prediction['answer'][sample_id] = sample_prediction
            prediction['sp'][sample_id] = sample_sps

    return prediction


def evaluate(prediction_path, gold_path, num_samples):
    """Run evaluation and return metrics."""
    from util.hotpot_evaluate_v1 import eval_dicts
    with open(prediction_path) as f:
        prediction = json.load(f)
    with open(gold_path) as f:
        gold = json.load(f)
    if num_samples > 0:
        gold = gold[:num_samples]
    metrics = eval_dicts(prediction, gold)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True,
                        choices=['naive_rag', 'rag_reranker', 'rag_kg', 'kgrag'],
                        help='Experiment mode')
    parser.add_argument('--setting', type=str, default='distractor',
                        choices=['distractor', 'fullwiki'],
                        help='Experiment setting')
    parser.add_argument('--num_samples', type=int, default=500,
                        help='Number of samples to run (0 = all)')
    parser.add_argument('--data_path', type=str,
                        default='../data/hotpotqa/hotpot_dev_distractor_v1.json')
    parser.add_argument('--kg_dir', type=str,
                        default='../data/hotpotqa/kgs/extract_subkgs_norm')
    parser.add_argument('--result_path', type=str, default=None,
                        help='Output path (auto-generated if not set)')
    parser.add_argument('--persist_dir', type=str, default=None,
                        help='Directory to persist/load the global vector index (fullwiki only)')
    parser.add_argument('--model_name', type=str, default='llama3:8b')
    parser.add_argument('--embed_model_name', type=str, default='mxbai-embed-large')
    parser.add_argument('--reranker', type=str, default='../model/bge-reranker-large')
    parser.add_argument('--top_k', type=int, default=10)
    args = parser.parse_args()

    if args.result_path is None:
        n = args.num_samples if args.num_samples > 0 else 'all'
        args.result_path = f'../output/hotpot/{args.setting}_{args.mode}_n{n}_k{args.top_k}.json'

    if args.setting == 'fullwiki' and args.persist_dir is None:
        n = args.num_samples if args.num_samples > 0 else 'all'
        args.persist_dir = f'../data/ollama_index/hotpotqa_{args.setting}_n{n}'

    os.makedirs(os.path.dirname(args.result_path), exist_ok=True)

    print(f'=== Experiment: {args.mode} | setting={args.setting} | samples={args.num_samples} | top_k={args.top_k} ===')

    data = read_data(args)
    init_model(args)
    kg = read_kg(args, data)
    prediction = run_experiment(args, data, kg)

    with open(args.result_path, 'w', encoding='utf-8') as f:
        json.dump(prediction, f)
    print(f'Results saved to {args.result_path}')


if __name__ == '__main__':
    main()
