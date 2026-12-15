import math
from PIL import (Image, ImageEnhance, ImageFilter, ImageOps)

# Keep AI-generated numerical values within safe limits
def limit(value, minimum, maximum, default):
    try:
        value = float(value)
        if not math.isfinite(value):
            return default
        return max(minimum, min(maximum, value))
    except (TypeError, ValueError):
        return default


# Apply AI-generated visual instructions
def transform_image(image, settings):
    result = image.copy().convert("RGB")
    result.thumbnail((1600, 1600))

    brightness = limit(settings.get("brightness"), 0.4, 2.0, 1.0)
    contrast = limit(settings.get("contrast"), 0.5, 3.0, 1.0)
    saturation = limit(settings.get("saturation"), 0.0, 3.0, 1.0)
    sharpness = limit(settings.get("sharpness"), 0.0, 4.0, 1.0)
    rotation = limit(settings.get("rotation"), -30, 30, 0)
    zoom = limit(settings.get("zoom"), 1.0, 2.5, 1.0)
    stretch = limit(settings.get("stretch"), 0.6, 1.8, 1.0)
    effect = settings.get("effect", "none")


    # Basic visual adjustments
    result = ImageEnhance.Brightness(result).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)
    result = ImageEnhance.Color(result).enhance(saturation)
    result = ImageEnhance.Sharpness(result).enhance(sharpness)


    # Zoom into the image
    if zoom > 1:
        w, h = result.size
        crop_w = max(1, int(w / zoom))
        crop_h = max(1, int(h / zoom))
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2

        result = result.crop((left, top, left + crop_w, top + crop_h))
        result = result.resize((w, h), Image.Resampling.LANCZOS)


    # Exaggerate image proportions
    if stretch != 1:
        w, h = result.size
        result = result.resize((max(1, int(w * stretch)), h), Image.Resampling.LANCZOS)


    # Rotate or flip
    if rotation != 0:
        result = result.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(0, 0, 0))
    if settings.get("flip") is True:
        result = ImageOps.mirror(result)


    # Apply special effects
    if effect == "grayscale":
        result = ImageOps.grayscale(result).convert("RGB")
    elif effect == "sepia":
        result = ImageOps.colorize(ImageOps.grayscale(result), "#35210c", "#ffe4b5")
    elif effect == "invert":
        result = ImageOps.invert(result)
    elif effect == "posterize":
        result = ImageOps.posterize(result, 3)
    elif effect == "blur":
        result = result.filter(ImageFilter.GaussianBlur(radius=5))
    elif effect == "pixelate":
        w, h = result.size
        small = result.resize((max(1, w // 16), max(1, h // 16)), Image.Resampling.BILINEAR)
        result = small.resize((w, h), Image.Resampling.NEAREST)
    elif effect == "emboss":
        result = result.filter(ImageFilter.EMBOSS)
    elif effect == "solarize":
        result = ImageOps.solarize(result, threshold=128)
    result.thumbnail((1600, 1600))
    return result