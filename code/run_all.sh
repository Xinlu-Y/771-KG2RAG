#!/bin/bash
# Run all experiments for ablation study (HotpotQA, distractor + fullwiki)
# Usage: cd code && bash run_all.sh

N=500  # Number of samples
K=10    # Top-k retrieval
PYTHON=${PYTHON:-python}

echo "===== Running all experiments (n=$N) ====="

# ─── Distractor setting ───────────────────────────────────────────────

echo ""
echo ">>> [distractor 1/7] Naive RAG (no KG, no reranker)"
$PYTHON run_experiments.py --mode naive_rag --setting distractor --num_samples $N --top_k $K

echo ""
echo ">>> [distractor 2/7] RAG + Reranker (no KG expansion)"
$PYTHON run_experiments.py --mode rag_reranker --setting distractor --num_samples $N --top_k $K

echo ""
echo ">>> [distractor 3/7] RAG + KG Expansion (no reranker)"
$PYTHON run_experiments.py --mode rag_kg --setting distractor --num_samples $N --top_k $K

echo ""
echo ">>> [distractor 4/7] Full KG2RAG (k=10)"
$PYTHON run_experiments.py --mode kgrag --setting distractor --num_samples $N --top_k 10

echo ""
echo ">>> [distractor 5/7] KG2RAG (k=5)"
$PYTHON run_experiments.py --mode kgrag --setting distractor --num_samples $N --top_k 5

echo ""
echo ">>> [distractor 6/7] KG2RAG (k=15)"
$PYTHON run_experiments.py --mode kgrag --setting distractor --num_samples $N --top_k 15

echo ""
echo "===== Distractor experiments done! ====="
echo ""

# ─── Fullwiki setting ─────────────────────────────────────────────────

echo ""
echo ">>> [fullwiki 1/7] Naive RAG (no KG, no reranker)"
$PYTHON run_experiments.py --mode naive_rag --setting fullwiki --num_samples $N --top_k $K

echo ""
echo ">>> [fullwiki 2/7] RAG + Reranker (no KG expansion)"
$PYTHON run_experiments.py --mode rag_reranker --setting fullwiki --num_samples $N --top_k $K

echo ""
echo ">>> [fullwiki 3/7] RAG + KG Expansion (no reranker)"
$PYTHON run_experiments.py --mode rag_kg --setting fullwiki --num_samples $N --top_k $K

echo ""
echo ">>> [fullwiki 4/7] Full KG2RAG (k=10)"
$PYTHON run_experiments.py --mode kgrag --setting fullwiki --num_samples $N --top_k 10

echo ""
echo ">>> [fullwiki 5/7] KG2RAG (k=5)"
$PYTHON run_experiments.py --mode kgrag --setting fullwiki --num_samples $N --top_k 5

echo ""
echo ">>> [fullwiki 6/7] KG2RAG (k=15)"
$PYTHON run_experiments.py --mode kgrag --setting fullwiki --num_samples $N --top_k 15

# ─── Entity Normalization Ablation ─────────────────────────
# Compare kgrag with normalized KG vs clean (unnormalized) KG

KG_RAW=../data/hotpotqa/kgs/extract_subkgs_clean

echo ""
echo ">>> [norm-ablation 1/2] KG2RAG without entity normalization (distractor)"
$PYTHON run_experiments.py --mode kgrag --setting distractor --num_samples $N --top_k $K \
  --kg_dir $KG_RAW \
  --result_path ../output/hotpot/distractor_kgrag_no_norm_n${N}_k${K}.json

echo ""
echo ">>> [norm-ablation 2/2] KG2RAG without entity normalization (fullwiki)"
$PYTHON run_experiments.py --mode kgrag --setting fullwiki --num_samples $N --top_k $K \
  --kg_dir $KG_RAW \
  --result_path ../output/hotpot/fullwiki_kgrag_no_norm_n${N}_k${K}.json

echo ""
echo "===== All experiments done! ====="
echo "Results saved in ../output/hotpot/"
ls -la ../output/hotpot/
