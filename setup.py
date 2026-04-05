from setuptools import find_packages, setup

setup(
    name="multimodal-analyzer",
    version="0.1.0",
    description="Experiment-driven text/image/video analysis with vLLM + lm-format-enforcer.",
    packages=find_packages(exclude=("examples", "examples.*")),
    python_requires=">=3.10",
    install_requires=[
        "lm-format-enforcer>=0.10.6",
        "transformers>=4.45,<5",
        "pydantic>=2",
        "pandas",
        "pillow",
        "tqdm",
        "accelerate",
        "qwen-vl-utils",
    ],
)
