"""
indexer.py — HNSW Index Builder
================================
Scans all configured image directories, generates CLIP embeddings, and writes
three index files to INDEX_DIR:

    vx.index           — hnswlib binary HNSW index
    vx.embeddings.npy  — float32 NumPy array, shape (N, dim)
    vx.meta.json       — parallel metadata arrays (paths, buckets, filenames)

All three files are always rebuilt together.  Never edit them manually.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import hnswlib
from PIL import Image
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from img_preprocess import correct_exif_rotation, limit_size, normalize_img

log = logging.getLogger(__name__)

# Supported image extensions (lowercase)
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Batch size for embedding generation
BATCH_SIZE: int = 32

# Path to log images that fail to load / embed
BAD_IMAGES_LOG: str = os.path.join(
    os.getenv("INDEX_DIR", "./index"), "bad_images.jsonl"
)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def bucket_from_root(root: str) -> str:
    """Derive a bucket label from a filesystem root path string."""
    root_lower = root.rstrip("/").lower()
    if "bulk_product" in root_lower:
        return "bulk_product"
    if "product_variation" in root_lower or "variation" in root_lower:
        return "product_variation"
    return "product"


def list_image_files(roots: list[str]) -> tuple[list[str], list[str], list[str]]:
    """
    Recursively scan all root directories for supported image files.

    Uses realpath deduplication to skip symlinks that point to the same
    underlying file.

    Returns:
        paths     — absolute filesystem paths
        buckets   — bucket label for each path
        filenames — bare filename for each path
    """
    paths: list[str] = []
    buckets: list[str] = []
    filenames: list[str] = []
    seen_realpaths: set[str] = set()

    for root in roots:
        bucket = bucket_from_root(root)
        root_path = Path(root)
        if not root_path.exists():
            log.warning("IMAGES_ROOT does not exist, skipping: %s", root)
            continue

        for entry in sorted(root_path.rglob("*")):
            if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            real = str(entry.resolve())
            if real in seen_realpaths:
                continue
            seen_realpaths.add(real)
            paths.append(str(entry))
            buckets.append(bucket)
            filenames.append(entry.name)

    log.info("Found %d unique images across %d roots.", len(paths), len(roots))
    return paths, buckets, filenames


# ---------------------------------------------------------------------------
# Image loading for indexing
# ---------------------------------------------------------------------------

def load_and_preprocess(path: str) -> Image.Image | None:
    """
    Load an image from disk and apply the full indexing preprocessing pipeline.
    Returns None and logs the error if the image cannot be opened.
    """
    try:
        img = Image.open(path)
        img = correct_exif_rotation(img)
        img = img.convert("RGB")
        img = limit_size(img)
        img = normalize_img(img)
        return img
    except Exception as exc:
        return None  # caller handles logging


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(
    model: SentenceTransformer,
    images_roots: list[str],
    index_dir: str,
    model_name: str,
) -> dict[str, Any]:
    """
    Build the full HNSW index from scratch.

    Args:
        model:        Pre-loaded SentenceTransformer (CLIP) model.
        images_roots: List of filesystem paths to scan.
        index_dir:    Directory to write index files to.
        model_name:   Model identifier string (stored in metadata).

    Returns:
        Summary dict with count, dim, duration_seconds, bad_image_count.
    """
    t0 = time.time()
    Path(index_dir).mkdir(parents=True, exist_ok=True)

    bad_log_path = Path(index_dir) / "bad_images.jsonl"
    bad_log_path.unlink(missing_ok=True)

    paths, buckets, filenames = list_image_files(images_roots)
    if not paths:
        raise RuntimeError(f"No images found in: {images_roots}")

    # Embed in batches
    all_embeddings: list[np.ndarray] = []
    good_paths: list[str] = []
    good_buckets: list[str] = []
    good_filenames: list[str] = []
    bad_count = 0

    batch_imgs: list[Image.Image] = []
    batch_meta_idx: list[int] = []

    def flush_batch() -> None:
        nonlocal bad_count
        if not batch_imgs:
            return
        try:
            embs = model.encode(
                batch_imgs,
                batch_size=len(batch_imgs),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.append(embs)
            for i in batch_meta_idx:
                good_paths.append(paths[i])
                good_buckets.append(buckets[i])
                good_filenames.append(filenames[i])
        except Exception as exc:
            # Log each image in the failed batch individually
            for i in batch_meta_idx:
                _log_bad(bad_log_path, paths[i], str(exc))
                bad_count += 1
        batch_imgs.clear()
        batch_meta_idx.clear()

    log.info("Embedding %d images (batch_size=%d) ...", len(paths), BATCH_SIZE)
    for i, path in enumerate(tqdm(paths, desc="Indexing")):
        img = load_and_preprocess(path)
        if img is None:
            _log_bad(bad_log_path, path, "Failed to load / preprocess")
            bad_count += 1
            continue

        batch_imgs.append(img)
        batch_meta_idx.append(i)

        if len(batch_imgs) >= BATCH_SIZE:
            flush_batch()

    flush_batch()  # Final partial batch

    if not all_embeddings:
        raise RuntimeError("No images could be embedded.")

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    n, dim = embeddings.shape
    log.info("Embeddings complete: n=%d, dim=%d.", n, dim)

    # Build HNSW index
    log.info("Building HNSW index ...")
    idx = hnswlib.Index(space="cosine", dim=dim)
    idx.init_index(max_elements=n, ef_construction=200, M=16)
    idx.add_items(embeddings, list(range(n)))
    idx.set_ef(256)

    # Write files
    index_path = Path(index_dir) / "vx.index"
    emb_path   = Path(index_dir) / "vx.embeddings.npy"
    meta_path  = Path(index_dir) / "vx.meta.json"

    idx.save_index(str(index_path))
    np.save(str(emb_path), embeddings)

    meta = {
        "count": n,
        "dim": dim,
        "model": model_name,
        "built_at_iso": datetime.now(timezone.utc).isoformat(),
        "paths": good_paths,
        "buckets": good_buckets,
        "filenames": good_filenames,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    duration = round(time.time() - t0, 1)
    log.info(
        "Index built: %d images, %d bad, %.1fs elapsed.",
        n, bad_count, duration,
    )
    return {
        "count": n,
        "dim": dim,
        "bad_image_count": bad_count,
        "duration_seconds": duration,
    }


def _log_bad(log_path: Path, path: str, err: str) -> None:
    with open(log_path, "a") as f:
        f.write(json.dumps({"path": path, "err": err}) + "\n")
