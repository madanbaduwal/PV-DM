
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PV-DM (Paragraph Vector - Distributed Memory) from scratch in NumPy
Reference: Le & Mikolov (ICML 2014)

Assumptions:
- train.txt and test.txt contain one paragraph per line.
- Basic whitespace/tokenization with optional lowercasing.
- Negative sampling; objective similar to word2vec's CBOW with doc vector concatenated/averaged into context.

Author: ChatGPT (from scratch, NumPy only)
"""

import os
import re
import sys
import math
import time
import json
import random
import argparse
from collections import Counter, defaultdict
import numpy as np

# ------------------------------
# Utils
# ------------------------------

def simple_tokenize(text, lowercase=True):
    if lowercase:
        text = text.lower()
    # Split on non-letters/digits; keep basic apostrophes within words
    tokens = re.findall(r"[a-z0-9']+", text)
    return [t for t in tokens if t != ""]

def load_paragraphs(path, lowercase=True):
    paras = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                paras.append([])
            else:
                paras.append(simple_tokenize(line, lowercase=lowercase))
    return paras

# ------------------------------
# Vocabulary & Subsampling
# ------------------------------

class Vocab:
    def __init__(self, min_count=5, sample=1e-3):
        self.min_count = min_count
        self.sample = sample  # subsampling threshold
        self.word2id = {}
        self.id2word = []
        self.counts = []
        self.total_tokens = 0
        self.discard_prob = None
        self.neg_table = None

    def build(self, paragraphs):
        counter = Counter()
        for tokens in paragraphs:
            counter.update(tokens)
        # filter by min_count
        kept = [(w, c) for w, c in counter.items() if c >= self.min_count]
        kept.sort(key=lambda x: -x[1])
        self.id2word = [w for w, _ in kept]
        self.counts = np.array([c for _, c in kept], dtype=np.int64)
        self.word2id = {w: i for i, w in enumerate(self.id2word)}
        self.total_tokens = int(self.counts.sum())
        # subsampling prob (word2vec style)
        if self.sample and self.sample > 0:
            freqs = self.counts / self.total_tokens
            self.discard_prob = np.maximum(0.0, 1.0 - np.sqrt(self.sample / freqs))
        else:
            self.discard_prob = np.zeros(len(self.id2word), dtype=np.float32)
        # negative sampling table
        self._build_negative_table()

    def _build_negative_table(self, table_size=10_000_000, power=0.75):
        # Unigram^0.75 distribution
        freqs = np.array(self.counts, dtype=np.float64)
        probs = np.power(freqs, power)
        probs /= probs.sum()
        # Build cumulative distribution
        cumulative = np.cumsum(probs)
        self.neg_table = (cumulative * table_size).astype(np.int64)
        # We'll sample by binary searching an integer in [0, table_size)
        self._neg_table_size = table_size

    def sample_negative(self, k):
        # Sample k negatives by uniform integer then binary search into neg_table
        out = np.empty(k, dtype=np.int64)
        for i in range(k):
            r = random.randrange(self._neg_table_size)
            # binary search (np.searchsorted)
            idx = np.searchsorted(self.neg_table, r, side='right')
            if idx >= len(self.id2word):
                idx = len(self.id2word) - 1
            out[i] = idx
        return out

# ------------------------------
# Training Data Builder (CBOW-like with doc vector)
# ------------------------------

def build_cbow_windows(paragraphs, vocab, window_size=5):
    # Returns list of (doc_id, context_ids_array, target_id)
    # Applies subsampling during iteration
    data = []
    for d, tokens in enumerate(paragraphs):
        # Map tokens to ids and subsample
        ids = []
        for t in tokens:
            if t in vocab.word2id:
                wid = vocab.word2id[t]
                # subsampling
                if random.random() < vocab.discard_prob[wid]:
                    continue
                ids.append(wid)
        L = len(ids)
        for i in range(L):
            target = ids[i]
            left = max(0, i - window_size)
            right = min(L, i + window_size + 1)
            ctx = ids[left:i] + ids[i+1:right]
            if len(ctx) == 0:
                continue
            data.append((d, np.array(ctx, dtype=np.int64), target))
    return data

# ------------------------------
# PV-DM Model
# ------------------------------

class PVDM:
    def __init__(self, vocab_size, n_docs, dim=100, lr=0.025, neg_k=5, context_mode='avg', seed=42):
        """
        PV-DM with negative sampling.

        Parameters:
        - vocab_size: |V|
        - n_docs: number of training paragraphs
        - dim: embedding dimension
        - lr: learning rate (linear decay recommended externally)
        - neg_k: number of negative samples
        - context_mode: 'avg' or 'concat' (we implement 'avg' for simplicity/efficiency)
        """
        self.vocab_size = vocab_size
        self.n_docs = n_docs
        self.dim = dim
        self.lr = lr
        self.neg_k = neg_k
        self.context_mode = context_mode
        self.rng = np.random.RandomState(seed)

        # Word input embeddings (for context)
        self.W_in = (self.rng.rand(vocab_size, dim) - 0.5) / dim
        # Word output embeddings (for target classification)
        self.W_out = np.zeros((vocab_size, dim), dtype=np.float32)

        # Paragraph vectors
        self.D = (self.rng.rand(n_docs, dim) - 0.5) / dim

    @staticmethod
    def _sigmoid(x):
        # Numerically stable sigmoid
        # clip to avoid overflow
        x = np.clip(x, -8, 8)
        return 1.0 / (1.0 + np.exp(-x))

    def _forward_context(self, doc_vec, context_ids):
        # Average context word embeddings and combine with doc vector via average (Le & Mikolov also consider concatenation)
        ctx_vec = self.W_in[context_ids].mean(axis=0) if len(context_ids) > 0 else np.zeros(self.dim, dtype=np.float32)
        h = (ctx_vec + doc_vec) / 2.0
        return h, ctx_vec

    def train_on_example(self, vocab: 'Vocab', doc_id, context_ids, target_id, lr):
        """
        One CBOW+doc example with negative sampling:
        - Positive pair: (h -> target)
        - Negatives: (h -> negative words)
        Update: gradient ascent on log-sigmoid(pos) + sum log-sigmoid(-neg)
        """
        doc_vec = self.D[doc_id]
        h, ctx_vec = self._forward_context(doc_vec, context_ids)

        # Positive
        u_pos = self.W_out[target_id]
        score_pos = np.dot(h, u_pos)
        sig_pos = self._sigmoid(score_pos)

        # Negatives
        neg_ids = vocab.sample_negative(self.neg_k)
        U_neg = self.W_out[neg_ids]
        scores_neg = U_neg @ h  # shape (K,)
        sig_neg = self._sigmoid(-scores_neg)  # for log-sigmoid(-score)

        # Gradients
        # dL/dh = (1 - sig_pos) * u_pos  +  sum_{neg} ((1 - sig_neg_k) * (-u_neg_k))
        # But because we used -scores for sig_neg, derivative sign works out to:
        dL_dh = (1.0 - sig_pos) * u_pos + np.sum((1.0 - sig_neg)[:, None] * (-U_neg), axis=0)

        # Update output vectors
        # For positive: dL/du_pos = (1 - sig_pos) * h
        self.W_out[target_id] += lr * ((1.0 - sig_pos) * h)
        # For negatives: dL/du_neg = (1 - sig_neg_k) * (-h)
        self.W_out[neg_ids] += lr * ((1.0 - sig_neg)[:, None] * (-h))

        # Backprop to ctx and doc
        # h = (ctx_vec + doc_vec)/2 => dL/dctx_vec = dL/dh * 1/2, dL/ddoc = dL/dh * 1/2
        d = 0.5 * dL_dh
        # Update doc vector
        self.D[doc_id] += lr * d
        # Update input word vectors (average over context words)
        if len(context_ids) > 0:
            grad_ctx = d / len(context_ids)
            self.W_in[context_ids] += lr * grad_ctx

    def train(self, data, vocab: 'Vocab', epochs=5, lr_start=0.025, lr_end=0.0001, report_every=100000):
        total_steps = epochs * len(data)
        for ep in range(1, epochs + 1):
            random.shuffle(data)
            t0 = time.time()
            for step, (doc_id, ctx, tgt) in enumerate(data):
                # linear LR decay across total steps
                gstep = (ep - 1) * len(data) + step + 1
                lr = lr_start + (lr_end - lr_start) * (gstep / total_steps)
                self.train_on_example(vocab, doc_id, ctx, tgt, lr)
                if report_every and (gstep % report_every == 0):
                    elapsed = time.time() - t0
                    print(f"[epoch {ep}/{epochs}] step {gstep}/{total_steps}  lr={lr:.5f}  elapsed={elapsed:.1f}s")
                    t0 = time.time()

    def infer_paragraph(self, tokens, vocab: 'Vocab', iters=100, lr=0.05, window_size=5):
        """
        Infer a paragraph vector for a new paragraph with word vectors frozen.
        Optimize only the doc vector to maximize likelihood of observed words.
        """
        # Prepare training windows for this paragraph
        ids = [vocab.word2id[t] for t in tokens if t in vocab.word2id]
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)
        examples = []
        L = len(ids)
        for i in range(L):
            target = ids[i]
            left = max(0, i - window_size)
            right = min(L, i + window_size + 1)
            ctx = ids[left:i] + ids[i+1:right]
            if ctx:
                examples.append((np.array(ctx, dtype=np.int64), target))

        # Initialize doc vector
        dv = (np.random.rand(self.dim) - 0.5) / self.dim
        for it in range(iters):
            random.shuffle(examples)
            for ctx, tgt in examples:
                # forward
                ctx_vec = self.W_in[ctx].mean(axis=0) if len(ctx) > 0 else np.zeros(self.dim, dtype=np.float32)
                h = (ctx_vec + dv) / 2.0
                # positive
                u_pos = self.W_out[tgt]
                score_pos = float(np.dot(h, u_pos))
                sig_pos = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, score_pos))))
                # negatives
                neg_ids = vocab.sample_negative(5)
                U_neg = self.W_out[neg_ids]
                scores_neg = U_neg @ h
                sig_neg = 1.0 / (1.0 + np.exp(np.clip(scores_neg, -8, 8)))  # sigmoid(scores)
                # gradient wrt h same as train, but only update dv
                dL_dh = (1.0 - sig_pos) * u_pos + np.sum((1.0 - (1.0 - sig_neg))[:, None] * (-U_neg), axis=0)
                d = 0.5 * dL_dh
                dv += lr * d
        return dv

# ------------------------------
# Orchestration
# ------------------------------

def train_pvdm(train_path, test_path=None, out_dir="pvdm_outputs", dim=100, window=5, min_count=5, sample=1e-3,
               epochs=5, neg_k=5, lr_start=0.025, lr_end=0.0001, lowercase=True, seed=42, infer_iters=200):
    os.makedirs(out_dir, exist_ok=True)

    print("Loading data...")
    train_paras = load_paragraphs(train_path, lowercase=lowercase)
    print(f"Loaded {len(train_paras)} training paragraphs.")
    if test_path and os.path.exists(test_path):
        test_paras = load_paragraphs(test_path, lowercase=lowercase)
        print(f"Loaded {len(test_paras)} test paragraphs.")
    else:
        test_paras = None

    print("Building vocab...")
    vocab = Vocab(min_count=min_count, sample=sample)
    vocab.build(train_paras)
    print(f"Vocab size: {len(vocab.id2word)} (total tokens in corpus after filtering: {vocab.total_tokens})")

    print("Building training windows...")
    data = build_cbow_windows(train_paras, vocab, window_size=window)
    print(f"Training examples: {len(data)}")

    print("Initializing model...")
    model = PVDM(vocab_size=len(vocab.id2word), n_docs=len(train_paras), dim=dim, lr=lr_start,
                 neg_k=neg_k, context_mode='avg', seed=seed)

    print("Training...")
    model.train(data, vocab, epochs=epochs, lr_start=lr_start, lr_end=lr_end, report_every=max(100000, len(data)//5))

    # Save artifacts
    np.save(os.path.join(out_dir, "word_vectors.npy"), model.W_in)
    np.save(os.path.join(out_dir, "word_out_vectors.npy"), model.W_out)
    np.save(os.path.join(out_dir, "doc_vectors.npy"), model.D)
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"id2word": vocab.id2word}, f, ensure_ascii=False, indent=2)

    # Also TSV for doc vectors (easy inspection)
    with open(os.path.join(out_dir, "doc_vectors.tsv"), "w", encoding="utf-8") as f:
        for i in range(model.D.shape[0]):
            f.write("\t".join(map(str, model.D[i].tolist())) + "\n")
    print(f"Saved outputs to {out_dir}/")

    # Inference for test paragraphs
    if test_paras is not None:
        print("Inferring paragraph vectors for test set...")
        test_vecs = []
        for tokens in test_paras:
            dv = model.infer_paragraph(tokens, vocab, iters=infer_iters, lr=0.05, window_size=window)
            test_vecs.append(dv)
        test_vecs = np.stack(test_vecs, axis=0)
        np.save(os.path.join(out_dir, "test_doc_vectors.npy"), test_vecs)
        with open(os.path.join(out_dir, "test_doc_vectors.tsv"), "w", encoding="utf-8") as f:
            for i in range(test_vecs.shape[0]):
                f.write("\t".join(map(str, test_vecs[i].tolist())) + "\n")
        print("Saved test paragraph vectors.")

    # Minimal report
    print("Done.")
    return out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="Path to train.txt (one paragraph per line)")
    ap.add_argument("--test", default="", help="Optional path to test.txt (one paragraph per line)")
    ap.add_argument("--out_dir", default="pvdm_outputs")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=5)
    ap.add_argument("--sample", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--neg_k", type=int, default=5)
    ap.add_argument("--lr_start", type=float, default=0.025)
    ap.add_argument("--lr_end", type=float, default=0.0001)
    ap.add_argument("--lowercase", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--infer_iters", type=int, default=200)
    args = ap.parse_args()

    train_pvdm(
        train_path=args.train,
        test_path=(args.test if args.test else None),
        out_dir=args.out_dir,
        dim=args.dim,
        window=args.window,
        min_count=args.min_count,
        sample=args.sample,
        epochs=args.epochs,
        neg_k=args.neg_k,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        lowercase=args.lowercase,
        seed=args.seed,
        infer_iters=args.infer_iters
    )

if __name__ == "__main__":
    main()
