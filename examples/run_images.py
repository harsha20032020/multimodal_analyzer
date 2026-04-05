"""Example: run experiments over a folder of images."""

import sys

from multimodal_analyzer import ImageAnalyzer
from sample_experiments import ALL_EXPERIMENTS


def main(images_folder: str, output_csv: str = "image_results.csv"):
    analyzer = ImageAnalyzer(model_name="google/gemma-3-27b-it")
    df = analyzer.run(
        images_folder=images_folder,
        experiments=ALL_EXPERIMENTS,
        batch_size=32,
        max_new_tokens=256,
        output_csv=output_csv,
    )
    print(df.head())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_images.py <images_folder> [output_csv]")
        sys.exit(1)
    main(*sys.argv[1:])
