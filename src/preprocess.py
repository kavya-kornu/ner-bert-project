"""
Data preprocessing for BERT-based NER.

Loads the CoNLL-2003 dataset, tokenizes sentences with WordPiece tokenization,
and aligns BIO entity labels to subword tokens.
"""

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_CHECKPOINT = "bert-base-cased"
LABEL_LIST = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC",
]


def load_conll2003():
    """Load the CoNLL-2003 NER dataset (train / validation / test splits)."""
    return load_dataset("conll2003")


def get_tokenizer(checkpoint: str = MODEL_CHECKPOINT):
    return AutoTokenizer.from_pretrained(checkpoint)


def tokenize_and_align_labels(examples, tokenizer, label_all_tokens: bool = False):
    """
    Tokenize input sentences with WordPiece tokenization and align NER tags
    to the resulting subword tokens.

    Only the first subword of a split word receives the original label;
    subsequent subwords are assigned -100 so they are ignored by the loss
    function during training.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )

    all_labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(label[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


def prepare_datasets(tokenizer):
    """Load CoNLL-2003 and return tokenized/label-aligned train, validation, test sets."""
    raw_datasets = load_conll2003()
    tokenized_datasets = raw_datasets.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer),
        batched=True,
    )
    return tokenized_datasets


if __name__ == "__main__":
    tok = get_tokenizer()
    datasets = prepare_datasets(tok)
    print(datasets)
