# Named Entity Recognition Using Deep Transformers

A fine-tuned BERT-based system for Named Entity Recognition (NER), trained on the CoNLL-2003 benchmark dataset. The model identifies and classifies entities — persons, organizations, locations, and miscellaneous items — from unstructured English text, achieving an F1-score of **~91–94%**.

This repository accompanies a peer-reviewed research paper presented at an international AI conference and a project poster expo, both completed as part of a B.Tech final-year project at the Institute of Aeronautical Engineering.

---

## Highlights

- Fine-tunes `bert-base-cased` on CoNLL-2003 using the BIO tagging scheme
- WordPiece tokenization with subword-to-label alignment
- Entity-level evaluation (not just token-level) via `seqeval`
- Training pipeline built on Hugging Face `Trainer`, with early stopping and learning-rate scheduling
- Visualization utilities for loss curves, F1-score trends, and confusion matrices
- Ready-to-use inference script for tagging entities in new sentences

---

## Research Publication

This project was developed into a research paper, **"Named Entity Recognition Using Deep Transformers,"** authored by Kornu Kavya, Bandi Jeevani, Kuriyan Meghana, and Dr. A Naresh Kumar. The paper was presented at the **CIRF International Virtual Conference on AI, Data Science and Cybersecurity (CIRF IVC ADSC 2026)**, organized by the Computational Intelligence Research Foundation (CIRF), Chennai, India, on March 28, 2026.

The work was also presented as a project poster/expo, walking through the data pipeline (Dataset → Preprocessing → BERT Model → Training → Evaluation) and the resulting entity classification flow.

---

## Architecture

```
Text Input
    │
    ▼
Tokenization (WordPiece)
    │
    ▼
BERT Encoder (bert-base-cased)
    │
    ▼
Dropout Layer
    │
    ▼
Token Classification Head (Linear + Softmax)
    │
    ▼
BIO-tagged Entities (PER / ORG / LOC / MISC)
```

## Methodology

1. **Data Preparation** — Load the CoNLL-2003 dataset; clean malformed label sequences and standardize tokenization.
2. **Tokenization & Label Alignment** — Tokenize with `AutoTokenizer`; align original BIO labels to the first subword of each word, masking subsequent subwords with `-100`.
3. **Model Fine-tuning** — Fine-tune `bert-base-cased` with a token classification head using the Hugging Face `Trainer`, AdamW optimizer, and cross-entropy loss.
4. **Evaluation** — Compute entity-level precision, recall, and F1-score with `seqeval`; track metrics across epochs to guide early stopping.
5. **Inference** — Run the trained model on new text and aggregate BIO predictions into full entity spans.

---

## Results

| Epoch | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| 1     | ~0.93     | ~0.92  | ~0.930   |
| 2     | ~0.94     | ~0.94  | ~0.942   |
| 3     | ~0.94     | ~0.94  | ~0.943   |

**Final test-set F1-score: ~91.3%**, with overall token classification accuracy of ~92.2% and balanced accuracy of ~88.7%.

The model shows strong precision and recall on non-entity tokens (F1 ≈ 0.95) and solid performance on entity tokens (F1 ≈ 0.77), consistent with BERT's bidirectional contextual understanding outperforming traditional rule-based, HMM, CRF, and BiLSTM approaches.

---

## Project Structure

```
ner-bert-project/
├── src/
│   ├── preprocess.py    # Dataset loading, tokenization, label alignment
│   ├── train.py          # Fine-tuning pipeline with Hugging Face Trainer
│   ├── predict.py        # Inference on new text
│   └── evaluate.py       # Loss curves, F1 trends, confusion matrix plots
├── notebooks/             # Exploratory analysis (optional)
├── results/               # Saved plots and metrics
├── requirements.txt
└── README.md
```

---

## Getting Started

### Installation

```bash
git clone https://github.com/kavya-kornu/ner-bert-project.git
cd ner-bert-project
pip install -r requirements.txt
```

### Train the model

```bash
python src/train.py
```

This downloads CoNLL-2003, fine-tunes `bert-base-cased` for 3 epochs, and saves the best checkpoint to `./ner-bert-model`.

### Run inference

```bash
python src/predict.py --text "Barack Obama visited Berlin on January 20, 2017."
```

Expected output:
```
Barack Obama              PER      score=0.998
Berlin                    LOC      score=0.996
January 20, 2017          MISC     score=0.91
```

---

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `Hugging Face Datasets` · `seqeval` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn`

---

## Citation

If you use this work, please cite:

```
Kornu, K., Jeevani, B., Meghana, K., & Naresh Kumar, A. (2026).
Named Entity Recognition Using Deep Transformers.
CIRF International Virtual Conference on AI, Data Science and Cybersecurity (CIRF IVC ADSC 2026).
Computational Intelligence Research Foundation, Chennai, India.
```

---

## Author

**Kavya Kornu**
B.Tech, Computer Science and Engineering (Data Science)
Institute of Aeronautical Engineering

[GitHub](https://github.com/kavya-kornu) · [LinkedIn](https://linkedin.com/in/kavya-kornu) · kavyakornu2004@gmail.com
