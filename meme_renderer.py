from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import unicodedata
from image_transformer import transform_image

# Load a suitable meme font
def load_font(size):
    fonts = ["impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
    for font_name in fonts:
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


# Render captions onto an image
def render_meme(image, top_text="", bottom_text="", caption_scale=1.0):
    meme = image.copy().convert("RGB")
    meme.thumbnail((1600, 1600))

    w, h = meme.size
    scale = min(600 / w, 1600 / h)

    if scale > 1:
        meme = meme.resize((round(w * scale), round(h * scale)),Image.Resampling.LANCZOS)
    w, h = meme.size
    draw = ImageDraw.Draw(meme)
    margin = max(4, int(min(w, h) * 0.04))


    def add_caption(text, bottom=False):
        text = unicodedata.normalize("NFKC", text).translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."}))
        text = " ".join("".join(ch for ch in text.upper() if unicodedata.category(ch) != "Cf").split())
        if not text:
            return
        font_size = max(10, int(min(w, h) * 0.11 * max(0.65, min(1.35, float(caption_scale)))))

        for size in range(font_size, 5, -1):
            font = load_font(size)
            stroke = max(1, size // 15)
            lines = []
            line = ""

            for word in text.split():
                candidate = f"{line} {word}".strip()

                if draw.textlength(candidate, font=font) <= (w - 2 * (margin + stroke)):
                    line = candidate
                else:
                    if line:
                        lines.append(line)
                    line = word
            if line:
                lines.append(line)
            caption = "\n".join(lines)
            bbox = draw.multiline_textbbox(
                (0, 0),
                caption,
                font=font,
                stroke_width=stroke,
                spacing=3,
                align="center"
            )

            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= w - 2 * margin and th <= h * 0.30:
                break
        else:
            raise ValueError("Caption is too long for this image.")
        x = (w - tw) / 2 - bbox[0]

        if bottom:
            y = h - margin - th - bbox[1]
        else:
            y = margin - bbox[1]

        draw.multiline_text(
            (x, y),
            caption,
            font=font,
            fill="white",
            stroke_width=stroke,
            stroke_fill="black",
            spacing=3,
            align="center"
        )


    add_caption(top_text)
    add_caption(bottom_text, bottom=True)

    return meme


# Generate all meme variations
def generate_memes(image, variations):
    return [
        render_meme(
            image,
            variation["top_text"],
            variation["bottom_text"]
        )
        for variation in variations
    ]


# Export selected meme as PNG
def export_meme(meme):
    buffer = BytesIO()
    meme.save(buffer, format="PNG")
    return buffer.getvalue()

# Render variations according to generation mode
def render_variations(image, variations, mode, panels=None, layout="Horizontal"):
    memes = []
    for variation in variations:
        if panels and mode != "Image Transformation":
            texts = variation.get("panel_texts", [])
            if len(texts) != len(panels):
                raise ValueError("Missing panel captions")
            rendered = []
            for panel, text in zip(panels, texts):
                part = panel.copy()
                if mode == "Combined":
                    settings = dict(variation.get("settings", {}))
                    # Protect panel alignment and avoid excessive cropping.
                    settings["rotation"] = 0
                    settings["flip"] = False
                    part = transform_image(part, settings)
                rendered.append(render_meme(part, "", text, variation.get("caption_scale", 1.0)))
            result = combine_images(rendered, layout)
            result.thumbnail((1600, 1600))
            memes.append(result)
            continue
        result = image.copy()

        if mode in ["Image Transformation", "Combined"]:
            result = transform_image(result, variation.get("settings", {}))
        if mode in ["Caption-based", "Combined"]:
            result = render_meme(result, variation.get("top_text", ""), variation.get("bottom_text", ""), variation.get("caption_scale", 1.0))
        memes.append(result)

    return memes

# Combine multiple reference images
def combine_images(images, layout="Horizontal"):
    if not images:
        raise ValueError("No reference images provided.")

    if len(images) == 1:
        return images[0].copy()
    prepared = []

    for image in images:
        image = image.copy().convert("RGB")
        image.thumbnail((800, 800))
        prepared.append(image)

    if layout == "Horizontal":
        height = max(img.height for img in prepared)
        width = sum(img.width for img in prepared)
        canvas = Image.new("RGB", (width, height), "black")
        x = 0

        for image in prepared:
            y = (height - image.height) // 2
            canvas.paste(image, (x, y))
            x += image.width

    else:
        width = max(img.width for img in prepared)
        height = sum(img.height for img in prepared)
        canvas = Image.new("RGB", (width, height), "black")
        y = 0

        for image in prepared:
            x = (width - image.width) // 2
            canvas.paste(image, (x, y))
            y += image.height

    return canvas