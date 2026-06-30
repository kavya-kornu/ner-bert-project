"""
Run inference with a fine-tuned BERT NER model on new, unseen text.

Usage:
    python src/predict.py --text "Barack Obama visited Berlin on January 20, 2017."
"""

import argparse
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


def load_pipeline(model_dir: str = "./ner-bert-model"):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",  # merges B-/I- subword tags into full entity spans
    )


def predict_entities(text: str, model_dir: str = "./ner-bert-model"):
    ner_pipeline = load_pipeline(model_dir)
    entities = ner_pipeline(text)
    for ent in entities:
        print(f"{ent['word']:<25} {ent['entity_group']:<8} score={ent['score']:.3f}")
    return entities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NER inference with a fine-tuned BERT model.")
    parser.add_argument("--text", type=str, required=True, help="Input sentence to analyze.")
    parser.add_argument("--model_dir", type=str, default="./ner-bert-model", help="Path to fine-tuned model.")
    args = parser.parse_args()

    predict_entities(args.text, args.model_dir)
