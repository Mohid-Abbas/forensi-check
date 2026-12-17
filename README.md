# ForensiCheck

ForensiCheck screens still images for signs of AI generation. The FastAPI backend combines noise, frequency, recompression and edge measurements with an optional fine-tuned Vision Transformer (ViT). The React dashboard shows the resulting scores, report and overlay.

Treat a verdict as screening evidence. The overlay visualizes noise, edges and recompression differences. It cannot identify where an AI edit occurred. Natural textures, editing and image compression can affect these signals.

## Architecture

```mermaid
flowchart TD
    A[User / Client] -->|Upload Image| B[Frontend<br/>React + TypeScript + Vite]
    B -->|POST /analyze| C[FastAPI Backend<br/>Uvicorn]
    
    subgraph Frontend [Frontend Layer]
        B
        B1[Upload Panel]
        B2[Result Panel]
        B3[Heatmap Viewer]
        B --> B1
        B --> B2
        B --> B3
    end
    
    subgraph Backend [Backend Services]
        C --> D[Preprocess<br/>Resize + Normalize]
        D --> E[Noise Stream<br/>High-pass Residual + Entropy]
        D --> F[ViT Stream<br/>Vision Transformer Inference]
        E --> G[Fusion<br/>Weighted Score + Verdict]
        F --> G
        G --> H[Heatmap Generator]
        G --> I[Report Builder]
    end
    
    subgraph Data [Data & Models]
        J[(Dataset<br/>real / ai)]
        K[(Model Weights<br/>forensic_vit_best.pth)]
        L[(Benchmark Reports<br/>CSV)]
    end
    
    J -->|Training| F
    K -->|Load| F
    G -->|KPI| L
    
    style Frontend fill:#bbdefb,stroke:#01579b,stroke-width:2px,color:#000000
    style Backend fill:#e1bee7,stroke:#4a148c,stroke-width:2px,color:#000000
    style Data fill:#c8e6c9,stroke:#1b5e20,stroke-width:2px,color:#000000
    style B fill:#e3f2fd,stroke:#01579b,color:#000000
    style C fill:#f3e5f5,stroke:#4a148c,color:#000000
    style D fill:#f3e5f5,stroke:#4a148c,color:#000000
    style E fill:#f3e5f5,stroke:#4a148c,color:#000000
    style F fill:#f3e5f5,stroke:#4a148c,color:#000000
    style G fill:#f3e5f5,stroke:#4a148c,color:#000000
    style H fill:#f3e5f5,stroke:#4a148c,color:#000000
    style I fill:#f3e5f5,stroke:#4a148c,color:#000000
    style J fill:#dcedc8,stroke:#1b5e20,color:#000000
    style K fill:#dcedc8,stroke:#1b5e20,color:#000000
    style L fill:#dcedc8,stroke:#1b5e20,color:#000000
```

## Repository Structure

- `backend/app/main.py`: FastAPI API entrypoint (`/health`, `/analyze`).
- `backend/app/services/noise_stream.py`: high-pass residual and entropy analysis.
- `backend/app/services/vit_stream.py`: optional ViT inference and a score-weighted edge map.
- `backend/app/services/fusion.py`: weighted score fusion and verdict.
- `backend/app/services/heatmap.py`: forensic heatmap overlay generation.
- `backend/scripts/benchmark_dataset.py`: KPI benchmark script.
- `frontend/src`: React + TypeScript dashboard.

## Local Development

### Backend

Use Python 3.11 in a clean virtual environment to keep the headless OpenCV package separate from any other OpenCV installs. From the repository root in PowerShell, run

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional, if you have trained weights in backend/models
# $env:FORENSICHECK_VIT_WEIGHTS = "models/forensic_vit_best.pth"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

On macOS or Linux, use

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional for a local checkpoint
# export FORENSICHECK_VIT_WEIGHTS=models/forensic_vit_best.pth
python -m uvicorn app.main:app --reload --port 8000
```

Leave `FORENSICHECK_VIT_WEIGHTS` unset to run offline in neutral mode. The API returns `Inconclusive` without loading the ViT or downloading weights. A configured missing or incompatible checkpoint produces HTTP 503. Restart the API after changing the checkpoint or environment.

For the commands below, activate the environment first. In PowerShell use `.\.venv\Scripts\Activate.ps1` from the backend directory.

## Train Your Model (Recommended)

Place labeled images in:

- `backend/dataset/real`
- `backend/dataset/ai`

From the backend directory, run the training script. Make sure the destination has room for a complete new checkpoint before replacing an existing one.

```bash
python scripts/train_vit.py --data-dir dataset --output models/forensic_vit_best.pth --epochs 6 --batch-size 16
```

Evaluate using a separate dataset with the same folder structure. Keep training images out of the evaluation set.

```bash
python scripts/evaluate_vit.py --data-dir test_dataset --weights models/forensic_vit_best.pth
```

Inspect checkpoint class mapping:

```bash
python scripts/inspect_checkpoint.py --weights models/forensic_vit_best.pth
```

Raw checkpoints default to AI class index 0, matching the training script. To override the index, set `FORENSICHECK_AI_CLASS_INDEX` to 0 or 1 before starting the API or evaluator.

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

For local development, the default API URL is `http://localhost:8000`. To change it, set this in `frontend/.env.local` before starting or building Vite.

```bash
VITE_API_BASE=http://localhost:8000
```

## Verification

In the backend environment, run `python -m pip install -r requirements-dev.txt` followed by `python -m pytest -q` from `backend/`. Tests use generated images and small test models. Run `npm run build` from `frontend/` to type-check and build the dashboard.

## API Contract

Send a still JPEG, PNG or WebP in the multipart field `file`. The file limit is 10 MiB and the decoded image limit is 25 megapixels. The API applies EXIF orientation and scales the longest side to at most 2048 pixels. Invalid images return HTTP 400 and oversized images return HTTP 413.

`POST /analyze` (multipart image upload) returns:

- `authenticity_score` (0-100)
- `ai_probability` (0-1)
- `verdict` (`Authentic`, `AI-Generated` or `Inconclusive`)
- `model_calibrated` (whether a complete checkpoint was loaded)
- `decision_band` (distance from the decision threshold, always low in neutral mode)
- `forensic_report`
- `noise_signal`, `ela_signal`, `edge_signal`, `cnn_signal` (explainability signals)
- `heatmap` (base64 PNG overlay)
- `latency_ms`

The `ai_probability` field is a weighted score. Loading a checkpoint does not establish statistical calibration. In neutral mode, `cnn_signal.value` is a placeholder of 0.5. Changing the dashboard threshold only affects the preview.

## KPI Evaluation

1. Start the backend with a checkpoint. Use held-out labeled samples in `backend/test_dataset/real` and `backend/test_dataset/ai`.
2. Run:

```bash
python backend/scripts/benchmark_dataset.py --api-url http://localhost:8000 --dataset-dir backend/test_dataset --output backend/reports/benchmark.csv
```

Tracks:

- Detection accuracy target: **>90%**
- Latency target: **<3 seconds** per image
- Explainability target: at least two technical signals in every response

The benchmark reports inconclusive samples separately and excludes them from accuracy. For threshold calibration, use a separate validation run with both classes and no inconclusive results. Re-evaluate on held-out images after adjusting the threshold.

```bash
python backend/scripts/calibrate_thresholds.py --benchmark backend/reports/benchmark.csv
```

Performance tuning env vars:

- `FORENSICHECK_NOISE_WEIGHT` (default `0.35`)
- `FORENSICHECK_VIT_WEIGHT` (default `0.65`)
- `FORENSICHECK_AUTHENTIC_THRESHOLD` (default `50`)

## Deployment

### Docker Compose

By default Compose starts in neutral mode. To use a local model, put the checkpoint in `backend/models/` and set `FORENSICHECK_VIT_WEIGHTS=models/forensic_vit_best.pth` in a root `.env` file. The backend mounts the model directory read-only. Nginx forwards dashboard requests under `/api/` to the backend service.

```bash
docker compose up --build
```

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`

### Suggested Cloud Split

- Frontend: Vercel (static build).
- Backend: Render/Fly.io/other Python host with model-weight environment config.

## Social Impact (SDG 16)

ForensiCheck supports **UN SDG 16 (Peace, Justice, and Strong Institutions)** by helping journalists, moderators, and OSINT analysts detect digital forgery and reduce misinformation harm.
