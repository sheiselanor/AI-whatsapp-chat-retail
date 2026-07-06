"""
app.py — Visual Search API
===========================
FastAPI service providing AI-powered image similarity search for jewelry
product catalogs.

Stack:
    - CLIP ViT-L-14 (sentence-transformers) for image embeddings
    - hnswlib HNSW index for approximate nearest-neighbor retrieval
    - OpenCV ORB for tie-breaking re-ranking (optional)
    - APScheduler for optional daily automatic reindexing

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8090
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import hnswlib
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from sentence_transformers import SentenceTransformer

import config
from img_preprocess import correct_exif_rotation, limit_size, normalize_img, prepare_query_image

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = FastAPI(title="Visual Search API", version="1.0.0")

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
_model: SentenceTransformer | None = None
_index: hnswlib.Index | None = None
_embeddings: np.ndarray | None = None          # shape (N, dim)
_meta: dict[str, Any] = {}                     # paths / buckets / filenames arrays
_index_loaded: bool = False
_reindex_lock = threading.Lock()

LOCK_FILE = Path(tempfile.gettempdir()) / "vx_reindex.lock"
LOCK_MAX_AGE_SECONDS = 6 * 3600  # auto-expire stale locks after 6 hours


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
def startup() -> None:
    global _model
    log.info("Loading CLIP model: %s", config.MODEL_NAME)
    _model = SentenceTransformer(config.MODEL_NAME)
    log.info("Model loaded.")
    _try_load_index()
    _maybe_start_scheduler()


def _try_load_index() -> None:
    """Load index files from disk if they exist."""
    global _index, _embeddings, _meta, _index_loaded

    index_path = Path(config.INDEX_DIR) / "vx.index"
    emb_path   = Path(config.INDEX_DIR) / "vx.embeddings.npy"
    meta_path  = Path(config.INDEX_DIR) / "vx.meta.json"

    if not all(p.exists() for p in [index_path, emb_path, meta_path]):
        log.warning("Index files not found in %s — call POST /reindex to build.", config.INDEX_DIR)
        return

    try:
        _embeddings = np.load(str(emb_path))
        dim = _embeddings.shape[1]

        idx = hnswlib.Index(space="cosine", dim=dim)
        idx.load_index(str(index_path), max_elements=_embeddings.shape[0])
        idx.set_ef(config.HNSW_EF)

        with open(meta_path) as f:
            _meta = json.load(f)

        _index = idx
        _index_loaded = True
        log.info("Index loaded: %d images, dim=%d.", _embeddings.shape[0], dim)
    except Exception as exc:
        log.error("Failed to load index: %s", exc)


# ---------------------------------------------------------------------------
# Scheduler (optional)
# ---------------------------------------------------------------------------
def _maybe_start_scheduler() -> None:
    if not config.ENABLE_SCHEDULER:
        return

    try:
        from apscheduler.schedulers.background import BackgroundScheduler

        h, m = map(int, config.REINDEX_TIME_LOCAL.split(":"))
        utc_h = (h - config.LOCAL_UTC_OFFSET_HOURS) % 24

        scheduler = BackgroundScheduler()
        scheduler.add_job(
            _run_reindex,
            trigger="cron",
            hour=utc_h,
            minute=m,
            id="daily_reindex",
        )
        scheduler.start()
        log.info("Scheduler enabled: daily reindex at %s local time (UTC %02d:%02d).",
                 config.REINDEX_TIME_LOCAL, utc_h, m)
    except ImportError:
        log.warning("APScheduler not installed — scheduler disabled.")


# ---------------------------------------------------------------------------
# Reindex Logic
# ---------------------------------------------------------------------------
def _run_reindex() -> dict[str, Any]:
    """Scan IMAGES_ROOTS, build embeddings, and write index files."""
    from indexer import build_index
    return build_index(
        model=_model,
        images_roots=config.IMAGES_ROOTS,
        index_dir=config.INDEX_DIR,
        model_name=config.MODEL_NAME,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _generate_query_variants(base_img: Image.Image) -> list[Image.Image]:
    """
    Create up to three variants of the query image for multi-variant CLIP
    embedding. Variants that are identical in size to the base are dropped.

    Variants:
        base            — limit_size + normalize_img (always included)
        foreground_crop — edge-detected tight crop around the subject
        center_square   — center-cropped square
    """
    variants: list[Image.Image] = [base_img]
    w, h = base_img.size

    # Foreground crop via edge detection bounding box
    try:
        import cv2
        import numpy as np_cv

        arr = np_cv.array(base_img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        coords = np_cv.column_stack(np_cv.where(edges > 0))
        if coords.size:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0)
            pad = 10
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
            crop = base_img.crop((x0, y0, x1, y1))
            if crop.size != base_img.size:
                variants.append(normalize_img(limit_size(crop)))
    except Exception:
        pass  # OpenCV unavailable or crop failed — skip variant

    # Center square crop
    side = min(w, h)
    left = (w - side) // 2
    top  = (h - side) // 2
    sq = base_img.crop((left, top, left + side, top + side))
    if sq.size != base_img.size:
        variants.append(normalize_img(limit_size(sq)))

    return variants


def _orb_score(query_img: Image.Image, candidate_path: str) -> float:
    """
    Compute an ORB feature-match score between the query image and a
    candidate image file. Returns a value in [0, 1].
    Returns 0.0 if OpenCV is unavailable or matching fails.
    """
    try:
        import cv2
        import numpy as np_cv

        q_arr = np_cv.array(query_img.convert("L"))
        c_img = Image.open(candidate_path).convert("L")
        c_arr = np_cv.array(c_img)

        orb = cv2.ORB_create(500)
        kp1, des1 = orb.detectAndCompute(q_arr, None)
        kp2, des2 = orb.detectAndCompute(c_arr, None)

        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return 0.0

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)

        good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        max_possible = min(len(kp1), len(kp2))
        return len(good) / max_possible if max_possible else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/config")
def get_config() -> dict[str, Any]:
    return {
        "model_name": config.MODEL_NAME,
        "min_score": config.MIN_SCORE,
        "hnsw_ef": config.HNSW_EF,
        "top_k_internal": config.TOP_K_INTERNAL,
        "index_loaded": _index_loaded,
        "orb_enabled": _orb_available(),
        "scheduler_enabled": config.ENABLE_SCHEDULER,
        "reindex_time_local": config.REINDEX_TIME_LOCAL if config.ENABLE_SCHEDULER else None,
    }


def _orb_available() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


@app.post("/reindex")
def reindex(request: Request, admin_key: str = Query(default="")) -> JSONResponse:
    # Accept key from header or query param
    header_key = request.headers.get("X-Admin-Key", "")
    if (header_key or admin_key) != config.ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Invalid admin key.")

    # Prevent concurrent reindex runs
    if LOCK_FILE.exists():
        age = time.time() - LOCK_FILE.stat().st_mtime
        if age < LOCK_MAX_AGE_SECONDS:
            raise HTTPException(status_code=409, detail="Reindex already running.")
        LOCK_FILE.unlink(missing_ok=True)

    if not _reindex_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Reindex already running.")

    LOCK_FILE.touch()

    def _run() -> None:
        global _index, _embeddings, _meta, _index_loaded
        try:
            result = _run_reindex()
            _try_load_index()
            log.info("Reindex complete: %s", result)
        except Exception as exc:
            log.error("Reindex failed: %s", exc)
        finally:
            _reindex_lock.release()
            LOCK_FILE.unlink(missing_ok=True)

    threading.Thread(target=_run, daemon=True).start()
    return JSONResponse({"ok": True, "message": "Reindex started in background."})


@app.post("/search")
async def search(
    file: UploadFile = File(...),
    top_k_products: int = Query(default=3, ge=1, le=20),
    k_internal: int = Query(default=0),
) -> JSONResponse:
    if not _index_loaded or _index is None:
        raise HTTPException(status_code=503, detail="Index not ready — call /reindex first.")

    # Read and preprocess query image
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    base_img = prepare_query_image(pil_img)
    variants = _generate_query_variants(base_img)

    # Embed all variants
    variant_arrays = [np.array(v) for v in variants]
    query_embeddings = _model.encode(
        variant_arrays,
        batch_size=len(variant_arrays),
        convert_to_numpy=True,
        normalize_embeddings=True,
    )  # shape: (n_variants, dim)

    # HNSW candidate retrieval — union across all variants
    k = k_internal if k_internal > 0 else config.TOP_K_INTERNAL
    k = min(k, _embeddings.shape[0])

    candidate_ids: set[int] = set()
    for qe in query_embeddings:
        labels, _ = _index.knn_query(qe, k=k)
        candidate_ids.update(labels[0].tolist())

    # Score each candidate: max cosine similarity across all variants
    candidate_ids_list = list(candidate_ids)
    cand_embs = _embeddings[candidate_ids_list]  # (n_cands, dim)
    # cosine similarity = dot product (embeddings are unit-normalised)
    sims = query_embeddings @ cand_embs.T           # (n_variants, n_cands)
    scores = sims.max(axis=0)                       # (n_cands,)

    # Build candidate list, filter by MIN_SCORE
    candidates = [
        {"idx": idx, "score": float(scores[i])}
        for i, idx in enumerate(candidate_ids_list)
        if scores[i] >= config.MIN_SCORE
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)

    # ORB re-ranking when top scores are close (only top 25 candidates)
    top25 = candidates[:25]
    if len(top25) >= 2:
        gap = top25[0]["score"] - top25[1]["score"]
        if gap < 0.03 and _orb_available():
            for c in top25:
                path = _meta["paths"][c["idx"]]
                orb_s = _orb_score(base_img, path)
                c["score"] = c["score"] + 0.15 * orb_s
            top25.sort(key=lambda x: x["score"], reverse=True)
            candidates = top25 + candidates[25:]

    # Clamp scores to [0, 1]
    for c in candidates:
        c["score"] = max(0.0, min(1.0, c["score"]))

    # Build results, deduplicate by (bucket, filename)
    seen: set[tuple[str, str]] = set()
    matches = []
    for c in candidates:
        if len(matches) >= top_k_products:
            break
        idx = c["idx"]
        bucket   = _meta["buckets"][idx]
        filename = _meta["filenames"][idx]
        key = (bucket, filename)
        if key in seen:
            continue
        seen.add(key)

        prefix = config.BUCKET_PREFIX_MAP.get(bucket, config.PUBLIC_PREFIX_PRODUCT)
        image_url = f"{prefix}/{filename}"

        matches.append({
            "bucket":     bucket,
            "filename":   filename,
            "score":      round(c["score"], 4),
            "image_url":  image_url,
            "image_path": _meta["paths"][idx],
        })

    # Confidence flags
    top_score = matches[0]["score"] if matches else 0.0
    second_score = matches[1]["score"] if len(matches) > 1 else 0.0
    confidence_threshold = max(0.22, config.MIN_SCORE)
    low_confidence = (
        top_score < confidence_threshold
        or (len(matches) > 1 and (top_score - second_score) < 0.02)
    )

    return JSONResponse({
        "matches": matches,
        "low_confidence": low_confidence,
    })
