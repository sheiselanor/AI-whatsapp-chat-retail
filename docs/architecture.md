# Architecture Documentation — Jewelry AI Platform

## 1. System Overview

This platform automates jewelry retail customer service over WhatsApp. Three independently deployable services work together:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Customer (WhatsApp)                         │
└──────────────────────────────┬──────────────────────────────────┘
                               │  text / image / audio
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              Meta WhatsApp Business Cloud API                   │
│                    (webhook → n8n)                              │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    n8n Workflow Engine                           │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  Text path   │  │  Audio path  │  │     Image path       │  │
│  │              │  │              │  │                      │  │
│  │ Intent       │  │ Whisper      │  │  Visual Search API   │  │
│  │ Detection    │  │ Transcription│  │  (port 8090)         │  │
│  │ (13 intents) │  │ → text path  │  │  ↓                   │  │
│  └──────┬───────┘  └──────────────┘  │  Stock Lookup API   │  │
│         │                            │  (port 8088)         │  │
│         ▼                            └──────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              xAI Grok (via OpenRouter)                   │   │
│  │              Response Generation                         │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Airtable CRM                                │   │
│  │   Customers table · Chat logs table · Staff table        │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
                    Customer receives reply
```

---

## 2. Service Interaction Map

### Message flow for each input type

**Text message**
```
Customer → Meta webhook → n8n
  → (new customer?) → welcome flow
  → (existing)      → load 5-turn chat history → intent detection
                    → route to one of 13 intent handlers
                    → Grok generates reply
                    → Meta API sends reply
                    → Airtable logs exchange
```

**Audio message**
```
Customer → Meta webhook → n8n
  → download audio from Meta CDN
  → Whisper transcription → treat as text
  → (same as text path above)
```

**Image message**
```
Customer → Meta webhook → n8n
  → download image from Meta CDN
  → POST /search to Visual Search API
    → CLIP ViT-L-14 embedding (multi-variant)
    → HNSW nearest-neighbor search
    → Optional: ORB re-ranking
    → Returns top-K matches with scores
  → (optional) GET /stock/<code> to Stock Lookup API
    → Returns public image URL for enrichment
  → Score-based routing (high / medium / low confidence)
  → Grok formats product reply with image URLs
  → Meta API sends reply
  → Airtable logs exchange
```

---

## 3. Visual Search API — Design Decisions

### Why CLIP ViT-L-14?

CLIP (Contrastive Language-Image Pretraining) learns a joint embedding space for images and text, making it effective for visual similarity even on domain-specific images it was never fine-tuned on. ViT-L-14 (Large, 14px patch size) was chosen for its balance of embedding quality and inference speed. A custom fine-tuned model would require labelled training data the client did not have.

### Why HNSW?

Hierarchical Navigable Small World graphs provide sub-linear approximate nearest-neighbor search with controllable accuracy/speed tradeoff via the `ef` parameter. For a catalog of ~2,000 images in 512-dimensional space, an exact KNN search would be fast enough, but HNSW scales gracefully to 100,000+ images without changes to the API.

### Multi-variant query generation

WhatsApp compresses images before delivery, which shifts pixel statistics and degrades raw CLIP scores. By generating three query variants (base normalized, foreground-cropped, center-square) and taking the maximum cosine similarity across all three, the system becomes more robust to:
- Heavy JPEG compression
- Inconsistent backgrounds (table, hand, shop floor)
- Partial product visibility (only clasp, only band)
- Varying crops and aspect ratios

### ORB tie-breaking re-ranking

When the top-2 cosine similarity scores are within 0.03 of each other, ORB (Oriented FAST and Rotated BRIEF) feature point matching is used to re-rank the top-25 candidates. ORB is invariant to rotation and scale and runs in milliseconds on CPU. It captures fine structural details (prong arrangement, engraving patterns) that CLIP's global embedding misses. The ORB score (0–1) is weighted at 0.15 and added to the cosine score, keeping the cosine score dominant.

### Confidence scoring

Two conditions trigger `low_confidence: true`:
1. Top score < `max(0.22, MIN_SCORE)` — no strongly similar product in catalog
2. Score gap between rank-1 and rank-2 < 0.02 — result is ambiguous

The n8n workflow routes to different response templates based on confidence, so customers receive appropriately hedged replies rather than overconfident wrong matches.

---

## 4. Stock Lookup API — Design Decisions

### Why a separate service?

The Visual Search API returns image filenames, not public URLs. URL construction depends on deployment-specific web server paths that are more naturally handled as configuration than as part of the search algorithm. The Stock Lookup API also serves as a standalone utility for direct product code lookups from the chatbot without involving the visual search at all (e.g. when a customer types a stock code).

### Three-tier fuzzy matching

Jewelry stock codes can be entered by customers with inconsistent formatting (spaces, hyphens, case). The three-tier match (exact → starts-with → contains) handles:
- `GR001` matching `001.GR001.jpg` (leading numeric prefix stripped)
- `gr001` matching `GR001` (case normalization)
- `GR-001` matching `GR001` (punctuation stripped)

### In-memory index

For catalogs up to ~50,000 images, a plain Python `dict` keyed on normalized stem is fast enough (sub-millisecond lookup). This avoids a database dependency and makes the service trivially deployable.

---

## 5. n8n Workflow Architecture

### Dual entry points

The workflow has two entry points that merge into the same processing pipeline:

- **Live webhook** — real-time, fires immediately when a customer sends a message
- **Schedule trigger (every 20 s)** — polls an Airtable queue table for unprocessed messages; handles retries and delayed deliveries

### Intent classification

The 13-intent classifier is implemented as a single Grok API call that returns `{"intent": "<label>"}` only. Using structured output (JSON-only) via the system prompt is more reliable than parsing free-form text. A `fallback` intent is always available as a safety net for low-confidence classifications.

### Chat history injection

The last 5 conversation turns are loaded from Airtable and formatted as:
```
👤 User: <message>
🤖 Jasmin: <reply>
```
This string is injected into every AI prompt, giving the model conversational context without requiring in-memory state in n8n (which would be lost on restart).

### Staff escalation

When intent is `fallback` or a flow cannot resolve, the system:
1. Sends the customer a polite holding reply immediately
2. Generates a 1–2 sentence AI summary of the conversation
3. Picks a random available staff member from Airtable
4. Sends a WhatsApp Business template message to that staff member with customer details and the summary

Staff selection is random. To exclude a staff member, remove their record from the Staff Airtable table.

---

## 6. Data Model

### Airtable tables

```
Customers
├── id (auto)
├── phone (E.164, primary lookup key)
├── name (from WhatsApp profile)
└── created_at

Chat Logs
├── id (auto)
├── customer_id (→ Customers)
├── user_message
├── bot_reply
├── intent
├── message_type (text / image / audio)
├── timestamp
└── processed (bool — used by schedule trigger)

Staff
├── id (WhatsApp number, numeric)
├── name
└── active
```

---

## 7. Security Architecture

### Threat model assumptions
- Ports 8088 and 8090 are internal only, behind a reverse proxy with HTTPS
- The Meta webhook endpoint is public but validated by Meta's signature header
- Airtable API keys and AI API keys are stored as n8n credential objects, not in workflow JSON

### Token lifecycle
- Meta Page Access Token: 60-day expiry. Rotate via Meta Business Manager → System Users.
- OpenRouter / OpenAI keys: no forced expiry; rotate quarterly or on suspected compromise.
- Airtable Personal Access Tokens: no forced expiry; rotate on staff offboarding.

### Admin key protection
- Both Python services require an `X-Admin-Key` header for the `/reindex` endpoint.
- The default key (`change-me-before-production`) must be changed before deployment.
- The key is stored in the systemd `EnvironmentFile` or Docker environment — never in source code.

---

## 8. Deployment Topology

```
Internet
    │
    │ HTTPS (443)
    ▼
[ nginx / reverse proxy ]
    │                       │
    │ /webhook              │ /api (optional passthrough)
    ▼                       ▼
[ n8n (cloud or self-hosted) ]     [ Product API ]

Internal network only:
    ┌──────────────────────────────────┐
    │         Ubuntu 22.04 Server      │
    │                                  │
    │  :8090  Visual Search API        │
    │         (uvicorn + systemd)      │
    │                                  │
    │  :8088  Stock Lookup API         │
    │         (waitress / Docker)      │
    │                                  │
    │  /var/www/html/products/         │
    │    product/                      │
    │    bulk_product/                 │
    │    product_variation/            │
    └──────────────────────────────────┘
```

n8n calls the internal APIs directly by IP/port. The product image directories are served by nginx as static files (public URLs) and read by the Python services from the filesystem.
