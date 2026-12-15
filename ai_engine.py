import base64
import json
from io import BytesIO
from groq import Groq

VISION_MODEL = "qwen/qwen3.8-27b"
TEXT_MODEL = "openai/gpt-oss-120b"


# Initialize Groq client
def initialize_client(api_key):
    return Groq(api_key=api_key, timeout=45.0, max_retries=0)

# Convert image into API-compatible format
def encode_image(image):
    image = image.copy().convert("RGB")
    image.thumbnail((1024, 1024))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


# Analyze reference image
def analyze_image(client, image):

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Analyze this image as a meme template. "
                            "Describe its subjects, facial expressions, "
                            "actions, setting, emotional tone, "
                            "and potential humor. "
                            "If the image contains multiple panels, "
                            "describe each panel and the relationship "
                            "between them in reading order. "
                            "Do not guess character names. Be concise and accurate."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": encode_image(image)
                        }
                    }
                ]
            }
        ],
        max_completion_tokens=2048
    )
    if response.usage:
        print(f"Model: {response.model}")
        print(f"Input tokens: {response.usage.prompt_tokens}")
        print(f"Output tokens: {response.usage.completion_tokens}")
        print(f"Total tokens: {response.usage.total_tokens}")

    return response.choices[0].message.content


# Generate meme caption variations
def generate_captions(
    client,
    image_analysis,
    message,
    humor_style,
    previous_caption="",
    feedback="",
    panel_count=0
):

    prompt = f"""
You are MemeForge, a creative AI meme generator.

Generate exactly four distinct meme variations.

Image description:
{image_analysis}

User's intended message:
{message}

Humor style:
{humor_style}

Previous selected caption:
{previous_caption or "None"}

User feedback:
{feedback or "None"}

Requirements:
- Make each variation creative and distinct.
- Match the visual context of the image.
- Follow the intended message and humor style.
- Keep the captions short, natural and funny.
- Use a maximum of 12 words per caption.
- Avoid generic or repetitive jokes. Use a setup and punchline, not an image description.
- When the user provides specific dialogue, preserve its meaning and speaker order; use short speaker labels if needed.
- Use the requested caption layout; do not promise unsupported positioning.
- Do not invent character names or identify them unless the user provided names.
- Use plain English punctuation and avoid emojis or unusual Unicode characters.
- Allow an empty top or bottom caption if appropriate.
- Prioritize the user's feedback when provided.
- Do not include explanations or hashtags.

Return only a valid JSON object:

{{
    "variations": [
        {{
            "top_text": "Top caption",
            "bottom_text": "Bottom caption"
        }}
    ]
}}

The variations array must contain exactly four objects.
"""

    if panel_count:
        prompt += (f"\nPANEL DIALOGUE MODE: There are {panel_count} reference panels in upload/reading order. "
                   f"For each variation add a panel_texts array of exactly {panel_count} strings, one short dialogue or label per panel. "
                   "Keep top_text and bottom_text empty. Preserve explicit speaker assignments. "
                   "If the user supplies exact dialogue, retain it unless feedback requests a rewrite.")

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=4096
    )

    if response.usage:
        print(f"Model: {response.model}")
        print(f"Input tokens: {response.usage.prompt_tokens}")
        print(f"Output tokens: {response.usage.completion_tokens}")
        print(f"Total tokens: {response.usage.total_tokens}")

    result = json.loads(response.choices[0].message.content)

    variations = result.get("variations", [])

    if not isinstance(variations, list) or len(variations) != 4:
        raise ValueError("The AI did not return four variations. Please try again.")

    for variation in variations:
        if not isinstance(variation, dict):
            raise ValueError("Invalid caption format.")

        for key in ["top_text", "bottom_text"]:
            if not isinstance(variation.get(key), str):
                raise ValueError("Invalid caption format.")

    if panel_count:
        for variation in variations:
            texts = variation.get("panel_texts")
            if not isinstance(texts, list) or len(texts) != panel_count or not all(isinstance(t, str) for t in texts):
                raise ValueError("The AI returned invalid panel dialogue. Please try again.")
            variation["top_text"] = variation["bottom_text"] = ""
    return variations

# Generate AI-directed visual transformations
def generate_transformations(client, image_analysis, message, humor_style, 
                             mode, previous_variation="", feedback="", panel_count=0):

    prompt = f"""
You are MemeForge, an AI creative meme director.

Generate exactly four distinct creative variations
using the available image transformation controls.

Image description:
{image_analysis}

User message:
{message}

Humor style:
{humor_style}

Generation mode:
{mode}

Previously selected variation:
{previous_variation or "None"}

User feedback:
{feedback or "None"}

Available transformation controls:

- brightness: 0.4 to 2.0 (normal = 1.0)
- contrast: 0.5 to 3.0 (normal = 1.0)
- saturation: 0.0 to 3.0 (normal = 1.0)
- sharpness: 0.0 to 4.0 (normal = 1.0)
- rotation: -30 to 30 degrees (normal = 0)
- zoom: 1.0 to 2.5 (normal = 1.0)
- stretch: 0.6 to 1.8 (normal = 1.0)
- flip: true or false

Available effects:

none, grayscale, sepia, invert, posterize,
blur, pixelate, emboss, solarize.

Requirements:

- Produce four visually distinct variations.
- Choose transformations that support the joke.
- Preserve the recognizable subject.
- Avoid unnecessary or excessive effects.
- For multi-panel images, avoid cropping away subjects or rotating excessively.
- Use plain English punctuation; avoid emojis and unverified character names.
- If feedback only requests caption changes, preserve the selected visual settings.
- If only visual changes are requested, preserve the selected captions unless asked otherwise.
- For explicit dialogue, preserve the intended words and speaker order using short speaker labels.
- Use the requested caption layout; do not promise unsupported positioning.
- Follow the user's feedback when provided.
- Treat previous settings as a starting point.
- For Image Transformation mode, leave captions empty.
- For Combined mode, generate short, funny captions.
- Each caption must contain at most 12 words.
- Only use supported transformation controls.
- Do not promise new objects or scenes.

Return only valid JSON in this format:

{{
    "variations": [
        {{
            "title": "Creative variation name",
            "top_text": "",
            "bottom_text": "",
            "settings": {{
                "brightness": 1.0,
                "contrast": 1.0,
                "saturation": 1.0,
                "sharpness": 1.0,
                "rotation": 0,
                "zoom": 1.0,
                "stretch": 1.0,
                "flip": false,
                "effect": "none"
            }}
        }}
    ]
}}

Return exactly four variation objects.
"""

    if panel_count:
        prompt += (f"\nPANEL DIALOGUE MODE: There are {panel_count} reference panels in upload/reading order. "
                   f"For each variation add a panel_texts array of exactly {panel_count} strings, one short dialogue or label per panel. "
                   "Keep top_text and bottom_text empty. Preserve explicit speaker assignments. "
                   "If the user supplies exact dialogue, retain it unless feedback requests a rewrite.")

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=4096
    )
    if response.usage:
        print(f"Model: {response.model}")
        print(f"Input tokens: {response.usage.prompt_tokens}")
        print(f"Output tokens: {response.usage.completion_tokens}")
        print(f"Total tokens: {response.usage.total_tokens}")

    result = json.loads(response.choices[0].message.content)
    variations = result.get("variations", [])

    if not isinstance(variations, list) or len(variations) != 4:
        raise ValueError("The AI did not return four transformations.")

    for variation in variations:
        if not isinstance(variation, dict):
            raise ValueError("Invalid variation format.")

        if not isinstance(variation.get("settings"), dict):
            raise ValueError("Invalid transformation settings.")

        for key in ["title", "top_text", "bottom_text"]:
            if not isinstance(variation.get(key), str):
                raise ValueError("Invalid variation format.")

        if mode == "Image Transformation":
            variation["top_text"] = ""
            variation["bottom_text"] = ""

    if panel_count:
        for variation in variations:
            texts = variation.get("panel_texts")
            if not isinstance(texts, list) or len(texts) != panel_count or not all(isinstance(t, str) for t in texts):
                raise ValueError("The AI returned invalid panel dialogue. Please try again.")
            variation["top_text"] = variation["bottom_text"] = ""
    return variations
