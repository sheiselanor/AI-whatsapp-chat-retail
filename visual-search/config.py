"""
config.py — Visual Search API Configuration
============================================
All environment variables are read here. Edit etc/env or set them in your
systemd EnvironmentFile / Docker env before starting the service.
"""

import os

# ---------------------------------------------------------------------------
# Image Source Directories
# ---------------------------------------------------------------------------
# Comma-separated list of filesystem paths scanned for product images.
# Supports multiple roots (e.g. regular products, bulk products, variations).
IMAGES_ROOTS: list[str] = [
    p.strip()
    for p in os.getenv(
        "IMAGES_ROOTS",
        "/var/www/html/products/product,"
        "/var/www/html/products/bulk_product,"
        "/var/www/html/products/product_variation",
    ).split(",")
    if p.strip()
]

# ---------------------------------------------------------------------------
# Index Storage
# ---------------------------------------------------------------------------
# Directory where vx.index, vx.embeddings.npy, and vx.meta.json are saved.
INDEX_DIR: str = os.getenv("INDEX_DIR", "./index")

# ---------------------------------------------------------------------------
# CLIP Model
# ---------------------------------------------------------------------------
# SentenceTransformers model identifier.
# Changing this requires a full reindex — embedding dimensions will differ.
MODEL_NAME: str = os.getenv("MODEL_NAME", "clip-ViT-L-14")

# ---------------------------------------------------------------------------
# Search Quality
# ---------------------------------------------------------------------------
# Minimum cosine similarity (0–1) to include a result in the response.
# Lower = more results but noisier; higher = fewer but more precise.
MIN_SCORE: float = float(os.getenv("MIN_SCORE", "0.18"))

# HNSW ef parameter: higher value → more accurate search, slower queries.
HNSW_EF: int = int(os.getenv("HNSW_EF", "256"))

# Candidate pool size retrieved from HNSW before re-ranking.
TOP_K_INTERNAL: int = int(os.getenv("TOP_K_INTERNAL", "400"))

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
# Secret key required to call POST /reindex.
# MUST be changed from the default in production.
ADMIN_KEY: str = os.getenv("ADMIN_KEY", "change-me-before-production")

# ---------------------------------------------------------------------------
# Public URL Prefixes
# ---------------------------------------------------------------------------
# These are prepended to image filenames to construct the public image_url
# returned in search results. Set to match your web server's storage URLs.
PUBLIC_PREFIX_PRODUCT: str = os.getenv(
    "PUBLIC_PREFIX_PRODUCT", "https://yourdomain.com/storage/product"
)
PUBLIC_PREFIX_BULK: str = os.getenv(
    "PUBLIC_PREFIX_BULK", "https://yourdomain.com/storage/bulk_product"
)
PUBLIC_PREFIX_VARIATION: str = os.getenv(
    "PUBLIC_PREFIX_VARIATION", "https://yourdomain.com/storage/product_variation"
)

# Map bucket name → public URL prefix (used by search response builder)
BUCKET_PREFIX_MAP: dict[str, str] = {
    "product": PUBLIC_PREFIX_PRODUCT,
    "bulk_product": PUBLIC_PREFIX_BULK,
    "product_variation": PUBLIC_PREFIX_VARIATION,
}

# ---------------------------------------------------------------------------
# Automatic Reindex Scheduler
# ---------------------------------------------------------------------------
# Set ENABLE_SCHEDULER=true to trigger a daily reindex automatically.
ENABLE_SCHEDULER: bool = os.getenv("ENABLE_SCHEDULER", "false").lower() == "true"

# Time of day for the scheduled reindex, in local timezone (HH:MM, 24-hour).
REINDEX_TIME_LOCAL: str = os.getenv("REINDEX_TIME_LOCAL", "05:00")

# UTC offset for the local timezone used above.
# e.g. UTC+8 (Malaysia/Singapore) → 8
LOCAL_UTC_OFFSET_HOURS: int = int(os.getenv("LOCAL_UTC_OFFSET_HOURS", "8"))
