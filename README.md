# Jewelry AI Platform

A production-grade AI-powered platform for jewelry retail automation. Built to handle real-time customer conversations over WhatsApp, AI-driven image-based product matching, and stock code resolution — all integrated into a single cohesive pipeline.

---

## Overview

This system was designed and built end-to-end as a freelance project for a jewelry retail business. It combines three independently deployable services that work together seamlessly:

| Service | Technology | Purpose |
|---|---|---|
| **WhatsApp AI Chatbot** | n8n + Meta Cloud API + xAI Grok | End-to-end customer service automation |
| **Visual Search API** | FastAPI + CLIP ViT-L-14 + HNSW | AI image similarity search for jewelry products |
| **Stock Lookup API** | Flask + Waitress | Stock-code-to-image-URL resolver |

---

## Architecture

```
Customer (WhatsApp)
        │
        ▼
Meta WhatsApp Business Cloud API
        │
        ▼
  n8n Workflow (371 nodes)
   ├── Text → Intent Detection (xAI Grok via OpenRouter)
   ├── Audio → Transcription (OpenAI Whisper)
   └── Image → Visual Search API (port 8090)
                      │
                      ▼
              CLIP ViT-L-14 Embeddings
              HNSW Approximate NN Index
                      │
                      ▼
           Top-K Product Matches + Scores
                      │
        ┌─────────────┤
        │             ▼
        │    Stock Lookup API (port 8088)
        │    (optional enrichment)
        │
        ▼
  AI Response Generation (Grok)
        │
        ▼
  Customer receives reply
        │
        ▼
  Airtable CRM (conversation logs + customer records)
```

---

## Services

### 1. Visual Search API (`/visual-search`)

FastAPI service that embeds product images using CLIP ViT-L-14 and serves fast approximate-nearest-neighbor queries through an HNSW index.

**Key features:**
- Multi-variant query generation (base, foreground crop, center square) for robustness against WhatsApp compression artifacts
- ORB feature re-ranking for fine jewelry disambiguation
- Confidence scoring with `low_confidence` flag
- Admin-key protected `/reindex` endpoint
- Optional APScheduler for daily automatic reindexing
- Systemd service definition included

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/config` | Current configuration |
| POST | `/search` | Search by image upload |
| POST | `/reindex` | Rebuild HNSW index (admin) |

**Example request:**
```bash
curl -X POST http://localhost:8090/search \
  -F "file=@ring.jpg" \
  -G --data-urlencode "top_k_products=4"
```

**Example response:**
```json
{
  "matches": [
    {
      "bucket": "product",
      "filename": "RING-001.jpg",
      "score": 0.8741,
      "image_url": "https://yourdomain.com/storage/product/RING-001.jpg",
      "image_path": "/var/www/html/products/RING-001.jpg"
    }
  ],
  "low_confidence": false
}
```

---

### 2. Stock Lookup API (`/stock-lookup`)

Lightweight Flask service that maps product stock codes to public image URLs via filesystem scanning and fuzzy filename matching.

**Key features:**
- Three-tier matching: exact → starts-with → contains
- Auto-nested directory detection
- Per-bucket or full reindex
- Docker-ready with volume mount support

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/debug/dirs` | Resolved directory diagnostics |
| GET | `/stock/<code>` | Lookup image URL by stock code |
| POST | `/reindex` | Rebuild in-memory index |

**Example:**
```bash
curl "http://localhost:8088/stock/GR001?type=auto"
```

```json
{
  "found": true,
  "stock_code": "GR001",
  "bucket": "product",
  "matched_filename": "001.GR001.jpg",
  "image_url": "https://yourdomain.com/storage/product/001.GR001.jpg"
}
```

---

### 3. WhatsApp AI Chatbot (n8n)

371-node n8n workflow handling the complete customer journey:

- **Dual entry points:** live Meta webhook + scheduled Airtable queue polling (every 20s)
- **Message routing:** text / image / audio (Whisper transcription)
- **13-intent classifier:** FAQ, product availability, general product, category browse, order booking, custom order, pre-order, live price, bulk order, image-link, blast template, blast catalog, fallback
- **New vs. existing customer routing** with full 5-turn chat history injection
- **Staff escalation:** AI-generated summary + random staff selection → WhatsApp template message
- **Multilingual:** responds in the customer's language (English / Malay / Chinese)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Messaging | Meta WhatsApp Business Cloud API |
| Workflow Engine | n8n |
| AI Chat | xAI Grok via OpenRouter |
| AI Audio | OpenAI Whisper v1 |
| AI Vision | CLIP ViT-L-14 (sentence-transformers) |
| Vector Index | hnswlib (HNSW) |
| Feature Matching | OpenCV ORB |
| CRM / Database | Airtable |
| Visual Search Server | FastAPI + uvicorn |
| Stock Lookup Server | Flask + Waitress |
| Deployment | Ubuntu 22.04 + systemd + Docker |

---

## Deployment

### Server Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Ubuntu 20.04 LTS | Ubuntu 22.04 LTS |
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| Disk | 50 GB | 100 GB+ |
| Python | 3.10 | 3.11 |
| GPU | — | NVIDIA CUDA (speeds up indexing) |

### Quick Start — Visual Search API

```bash
git clone https://github.com/yourname/jewelry-ai-platform
cd jewelry-ai-platform/visual-search

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp etc/env.example etc/env
nano etc/env   # set IMAGES_ROOTS, ADMIN_KEY, etc.

# Run
uvicorn app:app --host 0.0.0.0 --port 8090

# Trigger initial index build
curl -X POST http://localhost:8090/reindex -H 'X-Admin-Key: YOUR_KEY'
```

### Quick Start — Stock Lookup API

```bash
cd jewelry-ai-platform/stock-lookup

pip install -r requirements.txt
python app.py

# Or with Docker
docker build -t jewelry-stock-lookup .
docker run -d -p 8088:8080 \
  -v /var/www/html/products:/var/www/html/products:ro \
  -e PUBLIC_BASE=https://yourdomain.com \
  -e ADMIN_KEY=your-secret-key \
  jewelry-stock-lookup
```

---

## Security Notes

- `ADMIN_KEY` must be changed from the default before production deployment
- Ports 8088 and 8090 should sit behind a reverse proxy (nginx / Caddy) — not exposed directly
- Meta Page Access Token expires every 60 days — monitor and rotate proactively
- Hardcoded credentials in n8n workflow JSON should be migrated to n8n credential objects

---

## Project Structure

```
jewelry-ai-platform/
├── README.md
├── visual-search/
│   ├── app.py               # FastAPI application
│   ├── config.py            # All configuration variables
│   ├── img_preprocess.py    # Image normalization utilities
│   ├── indexer.py           # HNSW index builder
│   ├── requirements.txt
│   └── yixing-visual-search.service   # systemd service definition
├── stock-lookup/
│   ├── app.py               # Flask application
│   ├── requirements.txt
│   └── Dockerfile
├── demo/
│   └── demo_visual_search.py  # Standalone demo script
├── tests/
│   └── test_results.md      # Manual QA test case results
└── docs/
    └── architecture.md      # Full architecture documentation
```

---

## License

MIT License — see `LICENSE` for details.

---

## Author

Built end-to-end as a client project. System design, API development, n8n workflow engineering, and deployment by [Your Name].
