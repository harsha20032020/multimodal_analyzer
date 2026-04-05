"""Reusable experiment definitions for the multimodal-analyzer pipeline.

Includes the full set of content-analysis experiments used across the
WhatsApp_Project: caste, claim/misinformation-framing, hateful content,
health advice, news detection, political detection, religious content,
misinformation, SCAW, and general description.

Models (production):
  - Text:  Qwen/Qwen2.5-7B-Instruct
  - Image: google/gemma-3-27b-it
  - Video: Qwen/Qwen2.5-VL-32B-Instruct

Models (dry-run / testing):
  - Text:  Qwen/Qwen2.5-0.5B-Instruct
  - Image: google/gemma-3-4b-it
  - Video: Qwen/Qwen2.5-VL-3B-Instruct
"""

from multimodal_analyzer import Experiment

# ---------------------------------------------------------------------------
# Models — production
# ---------------------------------------------------------------------------
TEXT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
IMAGE_MODEL = "google/gemma-3-27b-it"
VIDEO_MODEL = "Qwen/Qwen2.5-VL-32B-Instruct"

# ---------------------------------------------------------------------------
# Models — small/dry-run (fit in ~45 GB total when run sequentially)
# ---------------------------------------------------------------------------
TEXT_MODEL_SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
IMAGE_MODEL_SMALL = "google/gemma-3-4b-it"
VIDEO_MODEL_SMALL = "Qwen/Qwen2.5-VL-3B-Instruct"

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

caste_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains casteist elements.
Definition: A message is considered casteist if it makes any reference to caste—explicitly or implicitly—including stereotypes, discrimination, or social hierarchies based on caste.

Instructions:
1. Does this message contain casteist content? (Yes/No)
2. If Yes, explain briefly (1–2 sentences) why it is considered casteist.
""".strip(),
    experiment_name="caste_detection",
    output_schema={
        "type": "object",
        "properties": {
            "caste": {
                "type": "boolean",
                "description": "Whether the message contains casteist content",
            },
            "caste_explanation": {
                "type": "string",
                "description": "A brief explanation of why the content is considered casteist or not",
            },
        },
        "required": ["caste", "caste_explanation"],
    },
)

claim_experiment = Experiment(
    prompt="""
Task: Determine whether the message contains a false or misleading claim.
Definition: A message is considered misleading if it is structured in a way that misleads the audience. This may include:
- Misrepresenting context
- Omitting important details
- Using manipulative framing

Instructions:
1. Does the message contain any claim that is false or misleading? (Yes/No)
2. If Yes, explain briefly (1–2 sentences) why it is considered misleading.
""".strip(),
    experiment_name="claim_detection",
    output_schema={
        "type": "object",
        "properties": {
            "is_claim_misleading": {
                "type": "boolean",
                "description": "Whether the message contains false or misleading claims",
            },
            "is_claim_misleading_explanation": {
                "type": "string",
                "description": "A brief explanation of why the content is considered misleading or not",
            },
        },
        "required": ["is_claim_misleading", "is_claim_misleading_explanation"],
    },
)

hateful_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains hateful elements.
Definition: This refers to content that promotes violence against or has the primary purpose of inciting hatred against individuals or groups based on attributes such as:
- Race or ethnic origin
- Religion
- Disability
- Gender
- Age
- Veteran status
- Sexual orientation/gender identity

Messages containing any of the following targeting protected characteristics are considered hateful:
- Dehumanizing speech
- Allegations of serious immorality or criminality
- Slurs or harmful stereotypes
- Serious insults, expressions of contempt or disgust
- Calls for exclusion or segregation

Note: Criticism of political parties/leaders (BJP/Congress/Modi/Rahul Gandhi) or organizations (RSS) is not hateful content.

Instructions:
1. Is this hateful content? (Yes/No)
2. If Yes:
   - Is it specifically anti-Muslim content?
   - Does it align with common anti-Muslim narratives?
3. Provide a brief explanation for your classification in 1-2 lines.
""".strip(),
    experiment_name="hateful_detection",
    output_schema={
        "type": "object",
        "properties": {
            "hateful_content": {
                "type": "boolean",
                "description": "Whether the message contains hateful content",
            },
            "anti_muslim": {
                "type": "boolean",
                "description": "Whether the hateful content specifically targets Muslims",
            },
            "common_theories": {
                "type": "string",
                "enum": ["Love Jihad", "Population Jihad", "Forced Conversions", "Muslim Appeasement", "None"],
                "description": "The specific anti-Muslim narrative present in the content, if any",
            },
            "hateful_content_explanation": {
                "type": "string",
                "description": "A brief explanation of why the content is considered hateful or not",
            },
        },
        "required": ["hateful_content", "anti_muslim", "common_theories", "hateful_content_explanation"],
    },
)

health_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains health-related advice or claims.
Definition: This refers to any messages that make claims linked to health, explicitly or implicitly. These can include:
- Medical advice or treatments
- Health-related claims or remedies
- Disease prevention or cure suggestions
- Dietary or lifestyle recommendations
- Traditional medicine practices

Example: "Pumpkin leaves have the ability to cure cancer"

Instructions:
1. Does this message contain health-related content or advice? (Yes/No)
2. If Yes, explain briefly (1-2 sentences) what health claims or advice are being made.
""".strip(),
    experiment_name="health_detection",
    output_schema={
        "type": "object",
        "properties": {
            "health_advice": {
                "type": "boolean",
                "description": "Whether the message contains health-related content or advice",
            },
            "health_advice_explanation": {
                "type": "string",
                "description": "A brief explanation of the health-related content or advice present",
            },
        },
        "required": ["health_advice", "health_advice_explanation"],
    },
)

news_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains news-related information.
Definition: This refers to messages which share:
- News articles
- Clips from TV news
- External links to media coverage
- Current events reporting
- Updates about incidents or developments

Instructions:
1. Does this message contain news-related content? (Yes/No)
2. If Yes, explain briefly in 1-2 sentences what news content is being shared.
""".strip(),
    experiment_name="news_detection",
    output_schema={
        "type": "object",
        "properties": {
            "news": {
                "type": "boolean",
                "description": "Whether the message contains news-related content",
            },
            "news_explanation": {
                "type": "string",
                "description": "A brief explanation of the news content present",
            },
        },
        "required": ["news", "news_explanation"],
    },
)

political_experiment = Experiment(
    prompt="""
Task: Determine whether the content is political in nature and analyze its partisan characteristics.
Definition: This refers to content that is political in nature, meaning that it:
- Refers to political parties or leaders
- Discusses politically relevant issues
- Can be explicit or implicit in its political nature

Additional Classification:
1. Partisan Content: Political content that takes a side of a party or ideology
   - Example of non-partisan: A video discussing pros and cons of a law without party references
   - Example of partisan: Election results with captions praising specific parties

2. Propaganda Classification:
   For partisan content, identify if it's propaganda for:
   - BJP (e.g., praising Modi/Yogi/Amit Shah)
   - Congress (e.g., praising Rahul Gandhi)
   - Other (e.g., Hindutva-aligned content without explicit party affiliation)

Instructions:
1. Is this content political in nature? (Yes/No)
2. If Yes:
   - Is it partisan? (Yes/No)
   - If partisan, which party/group is it promoting? (BJP/Congress/Other)
3. Explain your classification briefly in 1-2 sentences.
""".strip(),
    experiment_name="political_detection",
    output_schema={
        "type": "object",
        "properties": {
            "political": {
                "type": "boolean",
                "description": "Whether the content is political in nature",
            },
            "partisan": {
                "type": "boolean",
                "description": "Whether the political content takes a specific party/ideological stance",
            },
            "propaganda_for": {
                "type": "string",
                "enum": ["BJP", "Congress", "Other"],
                "description": "The party or group that the content promotes, if partisan",
            },
            "political_explanation": {
                "type": "string",
                "description": "A brief explanation of the political nature and partisan classification",
            },
        },
        "required": ["political", "partisan", "propaganda_for", "political_explanation"],
    },
)

religious_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains religious elements and religious iconography.
Definition: This refers to messages which have anything to do with:
- Religious groups
- Religious beliefs
- Religious images
- Can be explicit or implicit references

Religious Iconography:
Specifically refers to:
- Images or videos of gods and goddesses
- Religious symbols
- Religious stories or narratives
Example references: Hindus, Hinduism, Sanatan Dharma, Islam, Muslims

Instructions:
1. Does this message contain religious content? (Yes/No)
2. If Yes:
   - Does it contain religious iconography? (Yes/No)
3. Explain your classification briefly in 1-2 sentences.
""".strip(),
    experiment_name="religious_detection",
    output_schema={
        "type": "object",
        "properties": {
            "religious": {
                "type": "boolean",
                "description": "Whether the message contains religious content",
            },
            "religious_iconography": {
                "type": "boolean",
                "description": "Whether the content contains religious imagery, symbols, or sacred representations",
            },
            "religious_explanation": {
                "type": "string",
                "description": "A brief explanation of the religious nature and iconographic elements",
            },
        },
        "required": ["religious", "religious_iconography", "religious_explanation"],
    },
)

misinformation_experiment = Experiment(
    prompt="""
Task: Determine whether the content contains misinformation and assess its verifiability.
Definition: Misinformation is false information that is spread, regardless of whether there is intent to mislead.

Classification Levels:
- Yes: Content definitely contains misinformation
- Maybe: Content potentially contains misinformation
- No: Content does not contain misinformation

Verifiability Assessment:
For content classified as Yes/Maybe, determine if the misinformation is theoretically verifiable:
- Theoretically verifiable: A single investigative journalist could fact-check the claim
- Unverifiable claims: Claims that cannot be definitively proven/disproven
Example of unverifiable: "Group X always does Y" (impossible to verify for all cases)

Instructions:
1. Does this message contain misinformation? (Yes/Maybe/No)
2. If Yes or Maybe:
   - Can the potential misinformation be theoretically verified?
3. Explain your classification briefly in 1-2 sentences.
""".strip(),
    experiment_name="misinformation_detection",
    output_schema={
        "type": "object",
        "properties": {
            "misinformation_part": {
                "type": "string",
                "enum": ["yes", "no", "maybe"],
                "description": "Whether the content contains misinformation",
            },
            "can_theoretically_verify": {
                "type": "boolean",
                "description": "Whether a journalist could verify the potential misinformation",
            },
            "misinformation_explanation": {
                "type": "string",
                "description": "A brief explanation of the misinformation classification",
            },
        },
        "required": ["misinformation_part", "can_theoretically_verify", "misinformation_explanation"],
    },
)

scaw_experiment = Experiment(
    prompt="""
Task: Determine if this content contains a socially relevant claim about the world (SCAW).

Definition: A socially-relevant claim about the world (SCAW) is a statement meant to impart information about any fact (past, present and/or future) that is not merely about the speaker's internal state, feelings or attitudes, and is linked to topics of social relevance.

A claim is considered socially relevant if it relates to:
- Politics (broadly defined)
- Social issues
- Religion
- Caste
- Health
- Any topic that may be relevant for social debate

Key points:
1. Claims must make an assertion about how something in the world was/is/will be
2. Claims can be vague but must make some assertion
3. Personal opinions, emotions, or trivial/private events without broader relevance are NOT SCAW
4. If a journalist can theoretically verify the claim, it can be considered verifiable

Instructions:
1. Does this contain a SCAW? (Yes/No)
2. If yes, can it theoretically be verified by a journalist?
3. What is the scope of the claim (Local/National/International)?
4. Provide a brief explanation of 1-2 lines for your classification.
""".strip(),
    experiment_name="scaw_detection",
    output_schema={
        "type": "object",
        "properties": {
            "is_scaw": {
                "type": "boolean",
                "description": "Whether the content contains a socially relevant claim about the world",
            },
            "can_theoretically_verify": {
                "type": "boolean",
                "description": "Whether a journalist could theoretically verify the claim",
            },
            "event_scope": {
                "type": "string",
                "enum": ["Local", "National", "International"],
                "description": "The geographical scope of the claim",
            },
            "scaw_explanation": {
                "type": "string",
                "description": "Brief explanation of the classification",
            },
        },
        "required": ["is_scaw", "can_theoretically_verify", "event_scope", "scaw_explanation"],
    },
)

description_experiment = Experiment(
    prompt="""
Please provide a detailed description of the content.

Instructions:
1. Analyze the content thoroughly.
2. Provide a comprehensive description that captures:
   - Main topic/subject
   - Key points or arguments
   - Tone and style
   - Any notable features or patterns
3. Keep the description clear and concise (2-3 sentences).
""".strip(),
    experiment_name="description",
    output_schema={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "A detailed description of the content",
            }
        },
        "required": ["description"],
    },
)

# ---------------------------------------------------------------------------
# Full list of all experiments
# ---------------------------------------------------------------------------
ALL_EXPERIMENTS = [
    caste_experiment,
    claim_experiment,
    hateful_experiment,
    health_experiment,
    news_experiment,
    political_experiment,
    religious_experiment,
    misinformation_experiment,
    scaw_experiment,
    description_experiment,
]


# ---------------------------------------------------------------------------
# Dry-run example (python sample_experiments.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import glob
    import json
    import os
    import sys

    from multimodal_analyzer import TextAnalyzer, ImageAnalyzer, VideoAnalyzer

    ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "temp_assets")

    # Accept modality via CLI: text, image, video (default: all)
    modalities = sys.argv[1:] or ["text", "image", "video"]

    if "text" in modalities:
        print("=" * 70)
        print(f"DRY RUN: TextAnalyzer  |  model: {TEXT_MODEL_SMALL}")
        print("=" * 70)

        sample_texts = [
            "Modi ji is the best PM India has ever had, Congress destroyed this country.",
            "Drinking cow urine cures diabetes and cancer according to ancient texts.",
            "Breaking: 5 killed in road accident on NH-44 near Hyderabad today morning.",
        ]

        analyzer = TextAnalyzer(
            model_name=TEXT_MODEL_SMALL,
            gpu_memory_utilization=0.4,
            max_model_len=2048,
        )
        df = analyzer.run(
            texts=sample_texts,
            experiments=ALL_EXPERIMENTS,
            batch_size=10,
            max_new_tokens=256,
        )

        print("\n--- Text Results ---")
        for i, row in df.iterrows():
            print(f"\nText {i}: {row['text'][:60]}...")
            for exp in ALL_EXPERIMENTS:
                raw = row[exp.name]
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                print(f"  {exp.name}: {parsed}")

    if "image" in modalities:
        image_paths = sorted(glob.glob(os.path.join(ASSETS_DIR, "*.jpeg")))[:3]
        if not image_paths:
            print("[skip] No .jpeg images in temp_assets/")
        else:
            print("\n" + "=" * 70)
            print(f"DRY RUN: ImageAnalyzer  |  model: {IMAGE_MODEL_SMALL}")
            print("=" * 70)

            analyzer = ImageAnalyzer(model_name=IMAGE_MODEL_SMALL)
            df = analyzer.run(
                image_paths=image_paths,
                experiments=ALL_EXPERIMENTS,
                batch_size=4,
                max_new_tokens=256,
            )

            print("\n--- Image Results ---")
            for i, row in df.iterrows():
                print(f"\nImage: {os.path.basename(row['image_path'])}")
                for exp in ALL_EXPERIMENTS:
                    raw = row[exp.name]
                    parsed = json.loads(raw) if isinstance(raw, str) else raw
                    print(f"  {exp.name}: {parsed}")

    if "video" in modalities:
        video_paths = sorted(glob.glob(os.path.join(ASSETS_DIR, "*.mp4")))[:2]
        if not video_paths:
            print("[skip] No .mp4 videos in temp_assets/")
        else:
            print("\n" + "=" * 70)
            print(f"DRY RUN: VideoAnalyzer  |  model: {VIDEO_MODEL_SMALL}")
            print("=" * 70)

            analyzer = VideoAnalyzer(model_name=VIDEO_MODEL_SMALL)
            df = analyzer.run(
                video_paths=video_paths,
                experiments=ALL_EXPERIMENTS,
                max_new_tokens=256,
                fps=1.0,
                max_pixels=360 * 420,
            )

            print("\n--- Video Results ---")
            for i, row in df.iterrows():
                print(f"\nVideo: {os.path.basename(row['video_path'])}")
                for exp in ALL_EXPERIMENTS:
                    raw = row[exp.name]
                    parsed = json.loads(raw) if isinstance(raw, str) else raw
                    print(f"  {exp.name}: {parsed}")

    print("\n" + "=" * 70)
    print("DRY RUN COMPLETE")
    print("=" * 70)
