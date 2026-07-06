"""
img_preprocess.py — Shared Image Preprocessing Utilities
=========================================================
These functions must be applied IDENTICALLY during both index building and
query time. Any change to normalization requires a full reindex.
"""

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def limit_size(img: Image.Image, max_side: int = 800) -> Image.Image:
    """
    Resize an image so its longest side is at most ``max_side`` pixels,
    preserving aspect ratio. Returns the image unchanged if it is already
    small enough.

    Uses BICUBIC interpolation for good quality at reasonable speed.

    Args:
        img:      PIL Image object (any mode).
        max_side: Maximum pixel length for the longest dimension.

    Returns:
        PIL Image, resized or unchanged.
    """
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img

    scale = max_side / longest
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.BICUBIC)


def normalize_img(img: Image.Image) -> Image.Image:
    """
    Apply a consistent set of light enhancements designed to improve CLIP
    embedding quality for jewelry product photos.

    Pipeline (order matters):
        1. AutoContrast  — stretches the tonal range (1 % cutoff each end)
        2. Contrast +10% — mild contrast boost
        3. Brightness +5% — slight brightening to compensate product shadows
        4. UnsharpMask   — sharpens fine details (prongs, engravings, texture)

    This function is applied to BOTH index images and query images.
    Do NOT modify it without rebuilding the full HNSW index.

    Args:
        img: PIL Image in RGB mode.

    Returns:
        Enhanced PIL Image.
    """
    # 1. Auto-contrast (clips top and bottom 1 % of pixel values)
    img = ImageOps.autocontrast(img, cutoff=1)

    # 2. Mild contrast boost
    img = ImageEnhance.Contrast(img).enhance(1.10)

    # 3. Slight brightness lift
    img = ImageEnhance.Brightness(img).enhance(1.05)

    # 4. Unsharp mask — sharpens jewelry edges without introducing halos
    img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))

    return img


def correct_exif_rotation(img: Image.Image) -> Image.Image:
    """
    Rotate a PIL Image according to its EXIF orientation tag.
    Returns the image unchanged if no EXIF data is present.

    WhatsApp images often arrive with orientation metadata rather than
    pre-rotated pixels; skipping this step causes systematic embedding errors.

    Args:
        img: PIL Image (any mode).

    Returns:
        Correctly oriented PIL Image.
    """
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass  # No EXIF or unsupported format — safe to ignore
    return img


def prepare_query_image(img: Image.Image) -> Image.Image:
    """
    Full preprocessing pipeline for a query image received at search time.

    Steps:
        1. EXIF rotation correction
        2. Convert to RGB (handles RGBA, grayscale, CMYK inputs)
        3. limit_size (cap at 800 px longest side)
        4. normalize_img (contrast / brightness / sharpness enhancements)

    Args:
        img: Raw PIL Image as received from the upload.

    Returns:
        Preprocessed PIL Image ready for CLIP embedding.
    """
    img = correct_exif_rotation(img)
    img = img.convert("RGB")
    img = limit_size(img)
    img = normalize_img(img)
    return img
