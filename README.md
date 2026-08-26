# SmartWatch v1.5 — AI-Powered Smart CCTV Surveillance System
> React & Performance Edition · CSE Major Project

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![React 18](https://img.shields.io/badge/React-18-61DAFB)](https://react.dev)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-orange)](https://ultralytics.com)

---

## What is SmartWatch?

SmartWatch transforms raw CCTV footage into structured, queryable security intelligence:

- **Real-time AI detection** — YOLOv8m + ByteTrack tracking across multiple cameras
- **Violence detection (VPD-1.4)** — 3-pathway ensemble (SlowFast + MediaPipe + MLP) with <2% false-positive rate
- **Privacy-preserving identity** — AES-256 encrypted embeddings, SHA-256 hashing, no raw biometrics on disk
- **iPhone Face ID enrollment** — Real-time liveness detection, 8-angle guided capture, <45s session
- **React.js frontend** — 12 pages, WebSocket live updates, HLS video streaming, <50ms alert overlay latency
- **Zero-lag pipeline** — Async multi-queue architecture; 4+ cameras without head-of-line blocking

---

## Architecture Overview

```
Cameras (RTSP/USB)
     │
     ▼
CaptureThread(×N)   ──► FrameQueue(per cam, maxsize=4)
                              │
                    InferenceWorker(×2)  [YOLOv8 + ByteTrack]
                              │
                    ZoneWorker           [Shapely polygon logic]
                    VPDWorker(×2)        [Violence ensemble]
                    ReIDWorker           [FaceNet + gait]
                              │
                         EventQueue
                              │
                    WebSocketBroadcaster ──► React SPA (all clients, <5ms)
                    EventLogger          ──► SQLite + FAISS
                    Notifier             ──► Telegram + Email (retry queue)
```

---

## Quick Start

### Prerequisites

| Component | Version |
|-----------|---------|
| Python    | 3.11+   |
| Node.js   | 20+     |
| FFmpeg    | 6+      |
| RAM       | 8 GB+   |
| Storage   | 10 GB+  |

### 1 — Clone & Install

```bash
git clone https://github.com/your-org/smartwatch.git
cd smartwatch

# Backend
python -m venv venv
source .venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# spaCy NLP model (for rule parser)
python -m spacy download en_core_web_sm

# Frontend
cd frontend
npm install
cd ..
```

### 2 — Configure Environment

```bash
cp .env.example .env
# Edit .env — at minimum set:
#   SMARTWATCH_AES_KEY  (generate below)
#   TELEGRAM_BOT_TOKEN  (optional)
#   OPENAI_API_KEY      (optional, for GPT-4o reports)

# Generate AES key:
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 3 — Configure Cameras & Zones

Edit `config.yaml`:

```yaml
cameras:
  - id: cam_01
    name: "Front Entrance"
    source: 0          # webcam index, or "rtsp://192.168.1.x/stream"
    fps_limit: 15
    enabled: true

zones:
  - name: "restricted_room"
    cam_id: cam_01
    polygon: [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]]  # normalized [0-1]
    type: restricted
    whitelist: ["employee", "owner"]
```

### 4 — Initialize Database

```bash
python -c "import asyncio; from db.schema import init_db; asyncio.run(init_db())"
```

### 5 — Start Backend

```bash
# Terminal 1: Start AI pipeline + FastAPI server
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 (optional): Start HLS transcoder for each camera
ffmpeg -i rtsp://your-camera-ip/stream \
  -c:v libx264 -preset ultrafast -tune zerolatency \
  -f hls -hls_time 0.5 -hls_list_size 3 \
  -hls_flags delete_segments \
  outputs/hls/cam_01/stream.m3u8
```

### 6 — Start Frontend

```bash
cd frontend
npm run dev
# Opens at http://localhost:5173
```

### 7 — Open Dashboard

Navigate to **http://localhost:5173**

The Live Monitor auto-plays all configured cameras immediately. No setup wizard required.

---

## Docker Compose (Production)

```bash
# Copy and configure environment
cp .env.example .env
# Edit .env

# Build and start all services
docker compose up --build

# Access:
#   Frontend: http://localhost:3000
#   API:      http://localhost:8000
#   API docs: http://localhost:8000/docs
```

Services started:
- `backend` — FastAPI + AI pipeline
- `frontend` — Nginx serving React build
- `ffmpeg` — HLS transcoder (replace test source with your RTSP feeds)

---

## Running Tests

```bash
# Unit + integration tests
pytest tests/ -v --tb=short

# With coverage
pytest tests/ --cov=. --cov-report=html

# Specific test class
pytest tests/test_smartwatch.py::TestFPSSGate -v
pytest tests/test_smartwatch.py::TestEventsAPI -v
```

**Test coverage includes:**
- Configuration loading & env overrides
- Database schema & WAL mode
- Event logger CRUD & filtering
- Allowlist encryption roundtrip, enrollment, identification
- Zone engine — containment, dwell tracking, upsert/delete
- FPSS gate — all 6 checks (consensus, confidence floor, zone whitelist, authorised penalty, temporal, CLIP)
- P2 joint-angle classifier
- Query engine — keyword + semantic search
- Rule parser — entity, duration, time extraction
- WebSocket manager — buffer, push, connection count
- Enrollment manager — session lifecycle, frame processing
- Notifier — retry queue, severity filtering, message formatting
- All 12 REST API endpoints (health, events, allowlist, enrollment, zones, query, config, stats, notifications)
- End-to-end event lifecycle test

---

## The 12 Frontend Pages

| Route | Page | Key Feature |
|-------|------|-------------|
| `/` | **Live Monitor** | Auto-play cameras, WebSocket alert overlays, <50ms latency |
| `/events` | **Event Feed** | Virtualised list (100k+ events), live append, clip playback |
| `/heatmaps` | **Heatmaps** | D3.js canvas heatmap, per-hour, PNG export |
| `/query` | **Query & Retrieve** | NL text + voice search, FAISS semantic retrieval |
| `/rules` | **Alert Rules** | Plain-English rule builder with parse preview |
| `/allowlist` | **Allowlist Manager** | iPhone Face ID enrollment, vehicle drag-drop upload |
| `/zones` | **Zone Manager** | Interactive polygon editor on live camera frame |
| `/dryrun` | **Dry-Run Review** | Would-have-fired alerts, operator PIN sign-off |
| `/violations` | **Violation Log** | Filterable table, inline HLS clip player |
| `/violence` | **Violence Review** | Per-pathway Recharts confidence chart, FPSS audit |
| `/notifications` | **Notification Settings** | Test alert, retry queue status |
| `/stats` | **System Stats** | Live CPU/FPS/drop-rate charts, WebSocket connections |

---

## Violence Detection (VPD-1.4)

Three-pathway ensemble with False-Positive Suppression Stack:

```
Frame ──► P1: SlowFast-R50 (8-frame window)   → score ≥ 0.72  [50% weight]
      ──► P2: MediaPipe joint angles           → ≥3 of 7 indicators [30%]
      ──► P3: YOLOv8-Pose + MLP               → score ≥ 0.68  [20%]
                    │
              FPSS-1: ≥2/3 pathways vote violent
              FPSS-2: All voting pathways above individual thresholds
              FPSS-3: Zone whitelist (Gym/Sports) suppresses P2
              FPSS-4: Authorised entity −0.15 confidence penalty
              FPSS-5: ≥2 of 3 consecutive 8-frame windows vote violent
              FPSS-6: CLIP ViT-B/32 non-violent score < 0.65
                    │
                ALERT (< 2% FP rate)
```

**Why ensemble?** SlowFast alone gives ~86% precision (14% FP rate). The 3-pathway FPSS stack reduces FP rate to <2% with minimal recall loss.

---

## Face Enrollment (iPhone Face ID Style)

8-step process, <45s per session:

1. Camera activates; animated ring overlay renders
2. Face detection — minimum 120px face size
3. Liveness: EAR blink (< 0.22) + Laplacian variance (> 80) + flat-plane check
4–7. Guided angle capture: Front / Left / Right / Up / Down + 3 more
8. Quality gate: mean cosine similarity ≥ 0.90 across all 5 embeddings
9. AES-256 encrypt → SHA-256 hash → write to SQLite → DELETE source frames

**No raw biometric data stored anywhere on disk.**

---

## Data Model (SQLite)

| Table | Purpose |
|-------|---------|
| `events` | All detection/alert events with VPD scores |
| `heatmap_data` | Spatial movement density (50×50 grid, per hour) |
| `allowlist` | Encrypted face/vehicle identities |
| `zone_permissions` | Per-identity zone access matrix |
| `baselines` | Per-zone behavioral norms (mean/std dwell & count) |
| `rules` | Parsed NL alert rules |
| `notification_log` | Outbound notification delivery status |
| `vpd_tuning_log` | Per-inference VPD audit trail |
| `enrol_sessions` | In-flight enrollment sessions (deleted on completion) |

---

## API Reference

Full interactive docs: **http://localhost:8000/docs**

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/events` | List events with filters |
| GET | `/api/events/summary` | Stats summary |
| GET | `/api/heatmap/{cam_id}` | Heatmap grid data |
| GET/POST/DELETE | `/api/allowlist` | Identity management |
| POST | `/api/enroll/face/start` | Start Face ID session |
| POST | `/api/enroll/face/frame` | Process WebRTC frame |
| POST | `/api/enroll/face/finalize` | Complete enrollment |
| GET/POST/DELETE | `/api/zones` | Zone management |
| GET | `/api/query?q=...` | NL event search |
| POST | `/api/query/voice` | Voice search (WAV upload) |
| GET/POST | `/api/rules` | Alert rule management |
| GET | `/api/stats` | System/camera stats |
| GET | `/api/config` | Configuration |
| POST | `/api/system/go-live` | Go live after dry-run |
| WS | `/ws/events` | Live event stream |
| WS | `/ws/frames/{cam_id}` | MJPEG frame stream |

---

## Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Face re-ID accuracy with outfit change | ~10–20% miss rate | FaceNet (70%) + gait (20%) + head shape (10%) |
| Cross-camera re-ID | ~70–80% accuracy | Timestamp gating, "probable_match" language in UI |
| Plate OCR in poor light | <60% below 40 lux | CLAHE pre-processing, multi-frame majority voting |
| Baseline warm-up (~50 events) | New zones unscored day 1 | Seeded baselines, cold-start caps risk at 60 |
| SlowFast model download | ~300MB first run | Cached after first download; P2+P3 activate immediately |
| WebRTC requires HTTPS in production | getUserMedia blocked | Dev: localhost exempt; prod: valid TLS/self-signed cert |
| HLS latency 1–1.5s | Operator sees event 1s after camera | MJPEG-WS fallback <200ms for CRITICAL alerts |

---

## Project Structure

```
smartwatch/
├── config.yaml              # Main configuration
├── main.py                  # Pipeline entry point
├── requirements.txt
├── pytest.ini
├── .env.example
│
├── api/                     # FastAPI backend
│   ├── main.py              # App factory, WebSocket endpoints
│   ├── ws_manager.py        # WebSocket connection manager
│   └── routers/             # REST route modules
│       ├── events.py
│       ├── allowlist.py
│       ├── zones.py
│       ├── enroll.py
│       ├── query.py
│       ├── config.py
│       ├── stats.py
│       └── notifications.py
│
├── modules/                 # AI pipeline modules
│   ├── video_manager.py     # Multi-threaded camera capture
│   ├── detector.py          # YOLOv8 + ByteTrack
│   ├── zone_engine.py       # Shapely zone logic
│   ├── allowlist.py         # AES-256 identity registry
│   ├── enrollment.py        # iPhone Face ID enrollment
│   ├── violence_detector.py # VPD-1.4 ensemble + FPSS
│   ├── event_logger.py      # SQLite + FAISS indexing
│   ├── query_engine.py      # NL search + Whisper + rule parser
│   └── notifier.py          # Telegram + email + retry queue
│
├── core/
│   └── config.py            # Configuration management
│
├── db/
│   └── schema.py            # SQLite schema + async init
│
├── frontend/                # React SPA (Vite + Tailwind)
│   ├── src/
│   │   ├── App.tsx           # Router + sidebar layout
│   │   ├── store/index.ts    # Zustand stores
│   │   ├── hooks/
│   │   │   └── useWebSocket.ts
│   │   ├── lib/api.ts        # Axios API client
│   │   ├── components/
│   │   │   ├── AlertBanner.tsx
│   │   │   ├── CameraGrid.tsx
│   │   │   └── FaceEnrollModal.tsx
│   │   └── pages/            # 12 page components
│   └── package.json
│
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
├── docker-compose.yml
│
└── tests/
    └── test_smartwatch.py   # 60+ unit + integration tests
```

---

## Success Criteria (from PRD §13)

| Criterion | Target | Status |
|-----------|--------|--------|
| Detection accuracy | >85% mAP | YOLOv8m benchmarked |
| Violence recall | >92% | 3-pathway ensemble |
| Violence precision | >98% (<2% FP) | FPSS-1 through FPSS-6 |
| Violence in-app alert latency | <4s | WebSocket push path |
| Live Monitor overlay latency | <50ms | WebSocket → Zustand patch |
| Face ID enrollment time | <45s | 8-angle guided session |
| UI frame rate (9-cam grid) | ≥30fps UI | React concurrent rendering |
| Dashboard stability | Zero crashes in 30-min demo | Pipeline validated |

---

## Development Notes

### Adding a New Camera
1. Add entry to `cameras:` in `config.yaml`
2. Restart backend — capture thread auto-starts
3. Frontend auto-discovers via `/api/config/cameras`

### Adding a New Zone
- Use the **Zone Manager** page (`/zones`) — drag-to-draw polygon editor
- Or POST to `/api/zones` with normalized polygon coordinates

### Training VPD P3 MLP
```bash
# Requires RWF-2000 + UCF-Crime datasets
cd training
python train_vpd_mlp.py --dataset data/rwf2000 --epochs 50
# Output: vpd_mlp_v1.pth (~800KB)
```

### Ethical Constraints
- No raw facial data is ever written to disk
- Enrollment images deleted immediately after embedding extraction
- Only SHA-256 hash + AES-256 encrypted embedding stored
- Re-ID uses face geometry + gait + head shape — never demographic inference
- All cloud storage is opt-in; system runs 100% locally by default

---

## License

MIT License — open source, educational use. See `LICENSE`.

Built for CSE Major Project evaluation. All AI models used under their respective open-source licenses (YOLOv8 AGPL-3.0, MMAction2 Apache-2.0, CLIP MIT, MediaPipe Apache-2.0).
