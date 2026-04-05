"""Example: run experiments over a CSV column of texts."""

import sys

import pandas as pd

from multimodal_analyzer import TextAnalyzer
from sample_experiments import ALL_EXPERIMENTS


def main(csv_path: str, text_column: str = "body", output_csv: str = "text_results.csv"):
    df = pd.read_csv(csv_path)
    texts = df[text_column].astype(str).tolist()

    analyzer = TextAnalyzer(model_name="Qwen/Qwen2.5-7B-Instruct")
    results = analyzer.run(
        texts=texts,
        experiments=ALL_EXPERIMENTS,
        batch_size=100,
        max_new_tokens=256,
        output_csv=output_csv,
        text_column=text_column,
    )
    print(results.head())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_text.py <csv_path> [text_column] [output_csv]")
        sys.exit(1)
    main(*sys.argv[1:])
