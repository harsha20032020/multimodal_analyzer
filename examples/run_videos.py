"""Example: run experiments over a folder of videos."""

import sys

from multimodal_analyzer import VideoAnalyzer
from sample_experiments import ALL_EXPERIMENTS


def main(videos_folder: str, output_csv: str = "video_results.csv"):
    analyzer = VideoAnalyzer(model_name="Qwen/Qwen2.5-VL-32B-Instruct")
    df = analyzer.run(
        videos_folder=videos_folder,
        experiments=ALL_EXPERIMENTS,
        max_new_tokens=256,
        max_pixels=360 * 420,
        fps=1.0,
        output_csv=output_csv,
    )
    print(df.head())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_videos.py <videos_folder> [output_csv]")
        sys.exit(1)
    main(*sys.argv[1:])
