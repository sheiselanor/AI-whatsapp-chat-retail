"""
app.py — Stock Lookup API
==========================
Lightweight Flask service that maps product stock codes to their public image
URLs. Scans configured filesystem directories at startup (and on demand via
POST /reindex) to build an in-memory index of filenames, then fuzzy-matches
incoming stock code queries through three tiers: exact → starts-with → contains.

Usage:
    python app.py                        # direct Waitress
    gunicorn -b 0.0.0.0:8080 app:app    # Docker / gunicorn
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request

# ---------------------------------------------------------------------------
# Configuration (from environment variables)
# ---------------------------------------------------------------------------
PUBLIC_BASE: str = os.getenv("PUBLIC_BASE", "https://yourdomain.com")
ADMIN_KEY: str   = os.getenv("ADMIN_KEY", "")   # empty = /reindex is open (not recommended)
PORT: int        = int(os.getenv("PORT", "8088"))

PRODUCT_DIR:           str = os.getenv("PRODUCT_DIR",           "/var/www/html/products/product")
BULK_PRODUCT_DIR:      str = os.getenv("BULK_PRODUCT_DIR",      "/var/www/html/products/bulk_product")
PRODUCT_VARIATION_DIR: str = os.getenv("PRODUCT_VARIATION_DIR", "/var/www/html/products/product_variation")

# Maps bucket name → (env-configured root, URL sub-path)
BUCKET_CONFIG: dict[str, tuple[str, str]] = {
    "product":           (PRODUCT_DIR,           "storage/product"),
    "bulk_product":      (BULK_PRODUCT_DIR,       "storage/bulk_product"),
    "product_variation": (PRODUCT_VARIATION_DIR,  "storage/product_variation"),
}

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = Flask(__name__)

# In-memory index: bucket → list of (filename, stem_normalized)
_index: dict[str, list[tuple[str, str]]] = {b: [] for b in BUCKET_CONFIG}
_resolved_roots: dict[str, str] = {}   # bucket → resolved filesystem path


# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------

def _resolve_root(base_root: str) -> str:
    """
    Handle the common deployment pattern where images are stored inside a
    sub-folder with the same name as the parent (e.g. /product/product/).

    Logic:
        - If base_root/<basename> exists and has >= as many image files as
          base_root itself, prefer the nested path.
        - Otherwise return base_root unchanged.
    """
    base = Path(base_root)
    nested = base / base.name

    def _count_images(p: Path) -> int:
        if not p.exists():
            return 0
        return sum(1 for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)

    if nested.exists() and _count_images(nested) >= _count_images(base):
        log.debug("Auto-nested: using %s instead of %s", nested, base)
        return str(nested)
    return base_root


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    """Lowercase and strip whitespace, underscores, hyphens, dots, brackets."""
    return re.sub(r"[\s_\-.()\[\]{}]", "", s).lower()


def _stem_after_digits_dot(filename: str) -> str:
    """
    Strip file extension, then remove a leading numeric prefix followed by a
    dot.  e.g. '001.GR001.jpg' → 'GR001'
    """
    stem = Path(filename).stem              # '001.GR001'
    stem = re.sub(r"^\d+\.", "", stem)     # 'GR001'
    return stem


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def _build_bucket_index(bucket: str, root: str) -> list[tuple[str, str]]:
    """Scan a single directory and return (filename, normalized_stem) pairs."""
    entries: list[tuple[str, str]] = []
    root_path = Path(root)
    if not root_path.exists():
        log.warning("Directory not found, skipping bucket '%s': %s", bucket, root)
        return entries

    for entry in root_path.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        normalized_stem = _norm(_stem_after_digits_dot(entry.name))
        entries.append((entry.name, normalized_stem))

    log.info("Bucket '%s': indexed %d files from %s.", bucket, len(entries), root)
    return entries


def _reindex_all() -> None:
    """Rebuild the full in-memory index for all buckets."""
    for bucket, (raw_root, _) in BUCKET_CONFIG.items():
        resolved = _resolve_root(raw_root)
        _resolved_roots[bucket] = resolved
        _index[bucket] = _build_bucket_index(bucket, resolved)


def _reindex_bucket(bucket: str) -> None:
    """Rebuild the in-memory index for a single bucket."""
    raw_root = BUCKET_CONFIG[bucket][0]
    resolved = _resolve_root(raw_root)
    _resolved_roots[bucket] = resolved
    _index[bucket] = _build_bucket_index(bucket, resolved)


# ---------------------------------------------------------------------------
# Matching logic
# ---------------------------------------------------------------------------

def _pick_best_match(bucket: str, stock_code: str) -> str | None:
    """
    Three-tier fuzzy match against the in-memory index for a given bucket.

    Tiers (tried in order, first hit wins):
        1. Exact      — normalized stem == normalized stock code
        2. Starts-with — normalized stem starts with normalized stock code
        3. Contains   — normalized stem contains normalized stock code

    Returns the matched filename, or None if no match found.
    """
    needle = _norm(stock_code)
    entries = _index.get(bucket, [])

    # Tier 1: exact
    for filename, stem_norm in entries:
        if stem_norm == needle:
            return filename

    # Tier 2: starts-with
    for filename, stem_norm in entries:
        if stem_norm.startswith(needle):
            return filename

    # Tier 3: contains
    for filename, stem_norm in entries:
        if needle in stem_norm:
            return filename

    return None


def _search_buckets(stock_code: str, bucket_filter: str) -> dict[str, Any] | None:
    """
    Search one or all buckets for a stock code.

    Args:
        stock_code:    The code to look up.
        bucket_filter: Specific bucket name, or 'auto' to search all in order.

    Returns:
        Match dict if found, otherwise None.
    """
    buckets_to_search: list[str] = (
        list(BUCKET_CONFIG.keys())
        if bucket_filter == "auto"
        else [bucket_filter]
    )

    for bucket in buckets_to_search:
        if bucket not in BUCKET_CONFIG:
            continue
        matched_filename = _pick_best_match(bucket, stock_code)
        if matched_filename:
            url_path = BUCKET_CONFIG[bucket][1]
            image_url = f"{PUBLIC_BASE.rstrip('/')}/{url_path}/{matched_filename}"
            return {
                "found": True,
                "stock_code": stock_code,
                "bucket": bucket,
                "matched_filename": matched_filename,
                "image_url": image_url,
                "server_root_used": _resolved_roots.get(bucket, ""),
            }

    return None


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
with app.app_context():
    log.info("Building initial file index ...")
    _reindex_all()
    log.info("Index ready.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/debug/dirs", methods=["GET"])
def debug_dirs():
    return jsonify({
        "env": {b: BUCKET_CONFIG[b][0] for b in BUCKET_CONFIG},
        "resolved": _resolved_roots,
        "public_base": PUBLIC_BASE,
        "admin_key_set": bool(ADMIN_KEY),
        "indexed_counts": {b: len(_index[b]) for b in _index},
    })


@app.route("/reindex", methods=["POST"])
def reindex():
    if ADMIN_KEY:
        provided = request.headers.get("X-Admin-Key", "")
        if provided != ADMIN_KEY:
            return jsonify({"error": "Unauthorized"}), 401

    body = request.get_json(silent=True) or {}
    bucket = body.get("bucket")

    if bucket:
        if bucket not in BUCKET_CONFIG:
            return jsonify({"error": f"Unknown bucket: {bucket}"}), 400
        _reindex_bucket(bucket)
        return jsonify({"ok": True, "bucket": bucket, "count": len(_index[bucket])})

    _reindex_all()
    return jsonify({"ok": True, "counts": {b: len(_index[b]) for b in _index}})


@app.route("/stock/<stock_code>", methods=["GET"])
@app.route("/stock", methods=["GET"])
def stock_lookup(stock_code: str = ""):
    code = stock_code or request.args.get("code", "").strip()
    if not code:
        return jsonify({"error": "stock_code or 'code' query param required"}), 400

    bucket_filter = request.args.get("type", "auto")
    result = _search_buckets(code, bucket_filter)

    if result:
        return jsonify(result)
    return jsonify({"found": False, "stock_code": code, "bucket": bucket_filter}), 404


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from waitress import serve
    log.info("Starting Stock Lookup API on port %d ...", PORT)
    serve(app, host="0.0.0.0", port=PORT)
