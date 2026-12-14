import base64
import json

from io import BytesIO
from groq import Groq

VISION_MODEL = "qwen/qwen3.8-27b"
TEXT_MODEL = "openai/gpt-oss-120b"


# Initialize Groq client
def initialize_client(api_key):
    return Groq(api_key=api_key)


# Convert image into API-compatible format
def encode_image(image):

    image = image.copy().convert("RGB")
    image.thumbnail((1024, 1024))

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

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
                            "Be concise and accurate."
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

    return response.choices[0].message.content


# Generate meme caption variations
def generate_captions(
    client,
    image_analysis,
    message,
    humor_style,
    previous_caption="",
    feedback=""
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
- Avoid generic or repetitive jokes.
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

    result = json.loads(
        response.choices[0].message.content
    )

    variations = result.get("variations", [])

    if not isinstance(variations, list) or len(variations) != 4:
        raise ValueError(
            "The AI did not return four variations. Please try again."
        )

    for variation in variations:

        if not isinstance(variation, dict):
            raise ValueError("Invalid caption format.")

        for key in ["top_text", "bottom_text"]:
            if not isinstance(variation.get(key), str):
                raise ValueError("Invalid caption format.")

    return variations