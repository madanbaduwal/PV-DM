# PV-DM (Paragraph Vector – Distributed Memory) in NumPy

This repository contains a **from-scratch implementation of PV-DM** (Paragraph Vectors, Distributed Memory model) introduced by [Le & Mikolov, ICML 2014]. The model learns dense vector representations for entire paragraphs/documents, similar to how word2vec learns word embeddings.  

##  Features
- Pure **NumPy** implementation (no TensorFlow/PyTorch).  
- **CBOW-style training** with paragraph vectors + context word vectors to predict target words.  
- **Negative sampling** and **subsampling** of frequent words (like word2vec).  
- Supports **paragraph vector inference** on unseen documents.  
- Saves learned **word vectors** and **doc vectors** for downstream tasks.  

---

##  Input Format
- `train.txt`: one paragraph per line (used for training document vectors).  
- `test.txt`: one paragraph per line (optional; used for inference with frozen word embeddings).  

Each line is tokenized using a simple regex-based tokenizer (`[a-z0-9']+`).  

---

##  Usage

### Training
```bash
python3 main.py \
    --train train.txt \
    --test test.txt \
    --out_dir pvdm_outputs \
    --dim 128 \
    --window 5 \
    --epochs 5 \
    --neg_k 5 \
    --min_count 3 \
    --lowercase
```

### Arguments
- `--train` : Path to training file (required).  
- `--test` : Path to test file (optional).  
- `--out_dir` : Directory to save results (default: `pvdm_outputs`).  
- `--dim` : Embedding dimension (default: 100).  
- `--window` : Context window size (default: 5).  
- `--min_count` : Minimum word frequency for vocabulary (default: 5).  
- `--sample` : Subsampling threshold (default: 1e-3).  
- `--epochs` : Training epochs (default: 5).  
- `--neg_k` : Number of negative samples (default: 5).  
- `--infer_iters` : Iterations for test paragraph inference (default: 200).  

---

##  Outputs
All results are saved to `--out_dir`:
- `word_vectors.npy` – Input word embeddings  
- `word_out_vectors.npy` – Output word embeddings  
- `doc_vectors.npy` – Paragraph vectors for training documents  
- `doc_vectors.tsv` – TSV version of training paragraph vectors  
- `test_doc_vectors.npy` – Paragraph vectors for test set (if provided)  
- `test_doc_vectors.tsv` – TSV version for test set  
- `vocab.json` – Vocabulary mapping  

---

## Reference
- Quoc Le and Tomas Mikolov. **Distributed Representations of Sentences and Documents.** *ICML 2014*.  