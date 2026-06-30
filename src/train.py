"""
Fine-tune a pre-trained BERT model on CoNLL-2003 for token-level
Named Entity Recognition.

Usage:
    python src/train.py
"""

import numpy as np
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
from transformers import (
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)

from preprocess import MODEL_CHECKPOINT, LABEL_LIST, get_tokenizer, prepare_datasets


def compute_metrics(eval_preds):
    """Compute entity-level precision, recall, and F1 using seqeval."""
    predictions, labels = eval_preds
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [LABEL_LIST[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[l] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]

    return {
        "precision": precision_score(true_labels, true_predictions),
        "recall": recall_score(true_labels, true_predictions),
        "f1": f1_score(true_labels, true_predictions),
    }


def main():
    tokenizer = get_tokenizer(MODEL_CHECKPOINT)
    tokenized_datasets = prepare_datasets(tokenizer)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT, num_labels=len(LABEL_LIST)
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=True,  # mixed-precision training when a compatible GPU is available
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Final evaluation on the held-out test split
    test_results = trainer.predict(tokenized_datasets["test"])
    predictions = np.argmax(test_results.predictions, axis=2)
    labels = test_results.label_ids

    true_predictions = [
        [LABEL_LIST[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[l] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]

    print(classification_report(true_labels, true_predictions))

    trainer.save_model("./ner-bert-model")
    tokenizer.save_pretrained("./ner-bert-model")


if __name__ == "__main__":
    main()
