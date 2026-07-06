#!/usr/bin/env python3
"""
demo_visual_search.py — Visual Search API Demo
===============================================
Standalone demo that exercises the Visual Search and Stock Lookup APIs
against a running local instance.  Requires both services to be running.

Usage:
    # Start the services first (in separate terminals):
    #   uvicorn app:app --host 0.0.0.0 --port 8090   (from visual-search/)
    #   python app.py                                  (from stock-lookup/)

    python demo/demo_visual_search.py --image path/to/ring.jpg

    # Or run the built-in self-test with synthetic data:
    python demo/demo_visual_search.py --self-test
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("Please install requests:  pip install requests")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
VISUAL_SEARCH_BASE = "http://localhost:8090"
STOCK_LOOKUP_BASE  = "http://localhost:8088"
ADMIN_KEY          = "change-me-before-production"   # match your etc/env


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_header(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------

def demo_health_checks() -> bool:
    """Verify both services are reachable."""
    _print_header("1. Health Checks")
    all_ok = True

    for name, url in [
        ("Visual Search API", f"{VISUAL_SEARCH_BASE}/health"),
        ("Stock Lookup API",  f"{STOCK_LOOKUP_BASE}/health"),
    ]:
        try:
            r = requests.get(url, timeout=5)
            status = "✓  OK" if r.status_code == 200 else f"✗  HTTP {r.status_code}"
            print(f"  {name:30s}  {status}")
            if r.status_code != 200:
                all_ok = False
        except requests.ConnectionError:
            print(f"  {name:30s}  ✗  Connection refused — is the service running?")
            all_ok = False

    return all_ok


def demo_config() -> None:
    """Print current Visual Search configuration."""
    _print_header("2. Visual Search Configuration")
    try:
        r = requests.get(f"{VISUAL_SEARCH_BASE}/config", timeout=5)
        _print_json(r.json())
    except Exception as exc:
        print(f"  Error: {exc}")


def demo_image_search(image_path: str, top_k: int = 4) -> None:
    """Submit a real image file to the /search endpoint."""
    _print_header(f"3. Image Search  —  {Path(image_path).name}")

    path = Path(image_path)
    if not path.exists():
        print(f"  ✗  File not found: {image_path}")
        return

    with open(path, "rb") as f:
        image_bytes = f.read()

    print(f"  File size : {len(image_bytes):,} bytes")
    print(f"  top_k     : {top_k}")
    print()

    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{VISUAL_SEARCH_BASE}/search",
            files={"file": (path.name, image_bytes, "image/jpeg")},
            params={"top_k_products": top_k},
            timeout=30,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:
        print(f"  ✗  Request failed: {exc}")
        return

    if r.status_code != 200:
        print(f"  ✗  HTTP {r.status_code}: {r.text}")
        return

    data = r.json()
    matches = data.get("matches", [])
    low_conf = data.get("low_confidence", False)

    print(f"  Response time : {elapsed_ms:.0f} ms")
    print(f"  Matches found : {len(matches)}")
    print(f"  Low confidence: {low_conf}")
    print()

    for i, m in enumerate(matches, 1):
        score_bar = "█" * int(m["score"] * 20)
        print(f"  [{i}] {m['filename']}")
        print(f"       Score  : {m['score']:.4f}  {score_bar}")
        print(f"       Bucket : {m['bucket']}")
        print(f"       URL    : {m['image_url']}")
        print()


def demo_stock_lookup(codes: list[str]) -> None:
    """Look up a list of stock codes via the Stock Lookup API."""
    _print_header("4. Stock Code Lookups")

    for code in codes:
        try:
            r = requests.get(
                f"{STOCK_LOOKUP_BASE}/stock/{code}",
                params={"type": "auto"},
                timeout=5,
            )
            data = r.json()
            if data.get("found"):
                print(f"  ✓  {code:15s}  →  {data['image_url']}")
                print(f"     matched: {data['matched_filename']}  (bucket: {data['bucket']})")
            else:
                print(f"  ✗  {code:15s}  →  not found")
        except Exception as exc:
            print(f"  ✗  {code:15s}  →  error: {exc}")
        print()


def demo_reindex() -> None:
    """Trigger a reindex on both services (requires ADMIN_KEY)."""
    _print_header("5. Trigger Reindex")

    # Visual Search — background reindex
    try:
        r = requests.post(
            f"{VISUAL_SEARCH_BASE}/reindex",
            headers={"X-Admin-Key": ADMIN_KEY},
            timeout=10,
        )
        print(f"  Visual Search reindex : HTTP {r.status_code}  {r.json()}")
    except Exception as exc:
        print(f"  Visual Search reindex : error — {exc}")

    # Stock Lookup — synchronous reindex
    try:
        r = requests.post(
            f"{STOCK_LOOKUP_BASE}/reindex",
            headers={"X-Admin-Key": ADMIN_KEY},
            json={},
            timeout=30,
        )
        print(f"  Stock Lookup reindex  : HTTP {r.status_code}  {r.json()}")
    except Exception as exc:
        print(f"  Stock Lookup reindex  : error — {exc}")


def demo_self_test() -> None:
    """
    Self-test using a synthetically generated test image (solid grey JPEG).
    Useful for verifying the pipeline works end-to-end without a real catalog.
    The result will be low-confidence since no catalog is indexed —
    the goal is to confirm the API accepts the request and returns valid JSON.
    """
    _print_header("Self-Test  —  Synthetic Image")

    try:
        from PIL import Image as PILImage

        # Create a 300×300 grey image with a white circle (simulates isolated product)
        img = PILImage.new("RGB", (300, 300), color=(180, 180, 180))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        image_bytes = buf.getvalue()
    except ImportError:
        print("  Pillow not installed — skipping synthetic image generation.")
        print("  Install with: pip install pillow")
        return

    print(f"  Synthetic image size: {len(image_bytes):,} bytes  (300×300 grey JPEG)")
    print()

    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{VISUAL_SEARCH_BASE}/search",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
            params={"top_k_products": 3},
            timeout=30,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:
        print(f"  ✗  Request failed: {exc}")
        return

    if r.status_code == 200:
        data = r.json()
        print(f"  ✓  HTTP 200  ({elapsed_ms:.0f} ms)")
        print(f"     matches       : {len(data.get('matches', []))}")
        print(f"     low_confidence: {data.get('low_confidence')}")
        print()
        print("  Full response:")
        _print_json(data)
    elif r.status_code == 503:
        print(f"  ⚠  HTTP 503 — index not built yet.")
        print("     Run:  curl -X POST http://localhost:8090/reindex -H 'X-Admin-Key: {ADMIN_KEY}'")
    else:
        print(f"  ✗  HTTP {r.status_code}: {r.text}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demo / smoke-test for the Jewelry AI Platform APIs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--image",     metavar="PATH", help="Path to a JPEG/PNG image to search.")
    parser.add_argument("--top-k",     type=int, default=4, help="Number of results to return (default: 4).")
    parser.add_argument("--stock",     nargs="+", metavar="CODE", help="Stock codes to look up.")
    parser.add_argument("--reindex",   action="store_true", help="Trigger reindex on both services.")
    parser.add_argument("--self-test", action="store_true", help="Run a self-test with a synthetic image.")
    parser.add_argument("--all",       action="store_true", help="Run all demo steps (requires --image).")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(0)

    ok = demo_health_checks()
    if not ok:
        print("\n  ⚠  One or more services are not reachable. Start them before running the demo.")
        sys.exit(1)

    if args.self_test or args.all:
        demo_self_test()

    if args.image or args.all:
        demo_config()

    if args.image:
        demo_image_search(args.image, top_k=args.top_k)

    if args.stock:
        demo_stock_lookup(args.stock)

    if args.reindex:
        demo_reindex()

    print("\nDemo complete.\n")


if __name__ == "__main__":
    main()
