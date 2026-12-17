#!/usr/bin/env python3
"""
GitHub Issue Creator Script for ForensiCheck
Adds issues one by one with random delays (3-8 minutes) to simulate natural contribution activity.
Includes network waiting logic and progress saving for resilience.
"""

import os
import time
import random
import json
import socket
import requests
from github import Github
from datetime import datetime

# Configuration
GITHUB_TOKEN = os.getenv('GITHUB_TOKEN')  # Set your GitHub token as environment variable
REPO_NAME = 'Mohid-Abbas/forensi-check'  # Repository name
MIN_DELAY = 3 * 60  # Minimum delay in seconds (3 minutes)
MAX_DELAY = 8 * 60  # Maximum delay in seconds (8 minutes)
PROGRESS_FILE = 'issue_creation_progress.json'  # File to track progress
NETWORK_CHECK_INTERVAL = 30  # Check network every 30 seconds when disconnected

# All issues data for ForensiCheck
ISSUES_DATA = [
    # COMPLETED ISSUES (15)
    {
        'title': 'Implement FastAPI Backend with CORS Middleware',
        'body': '''## Description
Created FastAPI application with CORS middleware for cross-origin requests and health check endpoint.

## Implementation Details
- Set up FastAPI application with title and version
- Configured CORS middleware with wildcard origins for development
- Implemented /health endpoint for service health monitoring
- Added proper middleware configuration for API accessibility
- Supports multipart file uploads for image analysis

## Code Reference
```python
app = FastAPI(title="ForensiCheck API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health() -> dict:
    return {"ok": True}
```

## Files Changed
- `backend/app/main.py`

## Status
✅ Completed''',
        'labels': ['completed', 'backend', 'api'],
        'state': 'closed'
    },
    {
        'title': 'Implement Image Preprocessing Pipeline',
        'body': '''## Description
Created image preprocessing pipeline to decode uploaded images and convert to multiple color formats.

## Implementation Details
- Implemented PIL-based image decoding from bytes
- Added RGB to BGR conversion for OpenCV processing
- Created grayscale conversion for noise analysis
- Used dataclass for structured image data storage
- Supports multiple color formats for different analysis streams

## Code Reference
```python
@dataclass
class PreprocessedImage:
    rgb: np.ndarray
    bgr: np.ndarray
    gray: np.ndarray

def decode_image(file_bytes: bytes) -> PreprocessedImage:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    rgb = np.array(image, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return PreprocessedImage(rgb=rgb, bgr=bgr, gray=gray)
```

## Files Changed
- `backend/app/services/preprocess.py`

## Status
✅ Completed''',
        'labels': ['completed', 'preprocessing', 'image-processing'],
        'state': 'closed'
    },
    {
        'title': 'Implement Noise Stream Analysis',
        'body': '''## Description
Created sensor-noise residual extraction stream with entropy and frequency analysis for AI detection.

## Implementation Details
- Implemented Gaussian blur-based residual extraction
- Added Shannon entropy calculation for noise patterns
- Created FFT-based high-frequency ratio analysis
- Combined entropy and frequency metrics for AI probability
- Returns residual image for heatmap visualization

## Code Reference
```python
def run_noise_stream(gray: np.ndarray) -> NoiseStreamResult:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    residual = cv2.subtract(gray, blurred)
    residual_u8 = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    entropy = _shannon_entropy(residual_u8)
    
    fft = np.fft.fftshift(np.fft.fft2(residual.astype(np.float32)))
    mag = np.log1p(np.abs(fft))
    high_freq_ratio = high_energy / total_energy
    
    ai_noise_probability = float(np.clip((entropy - 4.0) / 4.0 * 0.6 + high_freq_ratio * 0.8, 0.0, 1.0))
```

## Files Changed
- `backend/app/services/noise_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'forensics', 'noise-analysis'],
        'state': 'closed'
    },
    {
        'title': 'Implement ViT-Based Neural Stream',
        'body': '''## Description
Created Vision Transformer-based neural stream for AI-generated image detection with confidence mapping.

## Implementation Details
- Integrated pre-trained ViT-B-16 model from torchvision
- Added custom checkpoint loading for fine-tuned forensic models
- Implemented image transformation pipeline (resize, normalize)
- Created edge-based confidence map generation
- Added calibration status tracking for reliable predictions

## Code Reference
```python
class ViTClassifier:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.is_calibrated = False
        weights_path = os.getenv("FORENSICHECK_VIT_WEIGHTS", "").strip()
        if weights_path and os.path.exists(weights_path):
            self.model.heads.head = torch.nn.Linear(self.model.heads.head.in_features, 2)
            loaded = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state, strict=False)
            self.is_calibrated = True
```

## Files Changed
- `backend/app/services/vit_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'ai', 'deep-learning'],
        'state': 'closed'
    },
    {
        'title': 'Implement Artifact Stream Analysis',
        'body': '''## Description
Created ELA (Error Level Analysis) and edge artifact detection stream for compression artifact identification.

## Implementation Details
- Implemented JPEG recompression-based ELA map generation
- Added Canny edge detection for boundary analysis
- Created Laplacian-based edge artifact scoring
- Combined ELA and edge metrics for AI probability
- Generated anomaly map for heatmap visualization

## Code Reference
```python
def _compute_ela_map(bgr: np.ndarray, jpeg_quality: int = 90) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    diff = cv2.absdiff(bgr, recompressed)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    return cv2.normalize(diff_gray.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)

def run_artifact_stream(bgr: np.ndarray, gray: np.ndarray) -> ArtifactStreamResult:
    ela_map = _compute_ela_map(bgr)
    ela_score = float(np.mean(ela_map))
    edges = cv2.Canny(gray, 80, 170).astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
```

## Files Changed
- `backend/app/services/artifact_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'forensics', 'artifact-detection'],
        'state': 'closed'
    },
    {
        'title': 'Implement Multi-Stream Score Fusion',
        'body': '''## Description
Created weighted score fusion system combining noise, neural, and artifact streams for final verdict.

## Implementation Details
- Implemented configurable weight system via environment variables
- Added dynamic weight adjustment based on model calibration
- Created weighted average fusion algorithm
- Implemented authenticity score calculation (0-100)
- Added decision band classification (high/medium/low confidence)

## Code Reference
```python
def fuse_scores(
    noise_ai_probability: float,
    vit_ai_probability: float,
    artifact_ai_probability: float,
    vit_calibrated: bool,
) -> FusionResult:
    noise_weight = NOISE_WEIGHT
    vit_weight = VIT_WEIGHT if vit_calibrated else 0.20
    artifact_weight = 0.25
    total_weight = noise_weight + vit_weight + artifact_weight
    ai_probability = max(0.0, min(1.0, (
        (noise_weight * noise_ai_probability)
        + (vit_weight * vit_ai_probability)
        + (artifact_weight * artifact_ai_probability)
    ) / max(total_weight, 1e-6)))
    authenticity_score = (1.0 - ai_probability) * 100.0
```

## Files Changed
- `backend/app/services/fusion.py`

## Status
✅ Completed''',
        'labels': ['completed', 'fusion', 'algorithm'],
        'state': 'closed'
    },
    {
        'title': 'Implement Forensic Heatmap Generation',
        'body': '''## Description
Created heatmap overlay generation combining multiple analysis signals for explainable visualization.

## Implementation Details
- Implemented multi-signal heatmap combination (confidence, residual, anomaly)
- Added color mapping using JET colormap for visual clarity
- Created weighted overlay blending with original image
- Implemented base64 encoding for API response
- Supports explainable AI visualization

## Code Reference
```python
def generate_overlay_base64(
    rgb: np.ndarray, residual: np.ndarray, confidence_map: np.ndarray, artifact_map: np.ndarray
) -> str:
    residual_map = cv2.normalize(residual.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    combined = np.clip(0.45 * confidence_map + 0.30 * residual_map + 0.25 * artifact_map, 0.0, 1.0)
    heat_u8 = (combined * 255).astype(np.uint8)
    heat_colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base, 0.65, heat_colored, 0.35, 0)
```

## Files Changed
- `backend/app/services/heatmap.py`

## Status
✅ Completed''',
        'labels': ['completed', 'visualization', 'heatmap'],
        'state': 'closed'
    },
    {
        'title': 'Implement Forensic Report Generation',
        'body': '''## Description
Created comprehensive forensic report generation with calibration and confidence notes.

## Implementation Details
- Implemented dynamic report building based on analysis results
- Added calibration status notes for model transparency
- Created decision confidence warnings for low-confidence results
- Combined statistical and neural signal explanations
- Provides human-readable forensic analysis summary

## Code Reference
```python
def build_report(
    verdict: str, noise_detail: str, vit_detail: str, model_calibrated: bool, decision_band: str
) -> str:
    calibration_note = (
        "" if model_calibrated
        else " Neural model is in neutral mode because no forensic checkpoint is loaded."
    )
    confidence_note = (
        " Decision confidence is low; treat this as a screening result."
        if decision_band == "low"
        else ""
    )
    return (
        f"Verdict: {verdict}. "
        f"Statistical signal: {noise_detail} "
        f"Neural signal: {vit_detail}"
        f"{calibration_note}{confidence_note} "
        "This result combines sensor-noise residual, ELA/edge artifact checks, and transformer-based image forensics."
    )
```

## Files Changed
- `backend/app/services/report.py`

## Status
✅ Completed''',
        'labels': ['completed', 'reporting', 'documentation'],
        'state': 'closed'
    },
    {
        'title': 'Implement Configuration Management',
        'body': '''## Description
Created environment-based configuration system for weights and thresholds.

## Implementation Details
- Implemented environment variable parsing with fallback defaults
- Added float conversion with error handling
- Configured NOISE_WEIGHT, VIT_WEIGHT, and AUTHENTIC_THRESHOLD
- Supports runtime configuration without code changes
- Provides flexible tuning for different deployment scenarios

## Code Reference
```python
def get_float_env(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default

NOISE_WEIGHT = get_float_env("FORENSICHECK_NOISE_WEIGHT", 0.35)
VIT_WEIGHT = get_float_env("FORENSICHECK_VIT_WEIGHT", 0.65)
AUTHENTIC_THRESHOLD = get_float_env("FORENSICHECK_AUTHENTIC_THRESHOLD", 50.0)
```

## Files Changed
- `backend/app/services/config.py`

## Status
✅ Completed''',
        'labels': ['completed', 'configuration', 'environment'],
        'state': 'closed'
    },
    {
        'title': 'Implement Main Analysis Endpoint',
        'body': '''## Description
Created main /analyze endpoint with multipart file upload and multi-stream processing pipeline.

## Implementation Details
- Implemented file upload validation (content-type, empty check)
- Added latency tracking for performance monitoring
- Integrated all analysis streams (noise, artifact, ViT)
- Created comprehensive response with all signals and heatmap
- Added proper error handling for invalid inputs

## Code Reference
```python
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)) -> AnalyzeResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")
    
    started = time.perf_counter()
    data = await file.read()
    image = decode_image(data)
    noise = run_noise_stream(image.gray)
    artifacts = run_artifact_stream(image.bgr, image.gray)
    vit = get_vit_classifier().infer(image.rgb)
    fused = fuse_scores(noise.ai_noise_probability, vit.ai_probability, artifacts.ai_artifact_probability, vit.is_calibrated)
    heatmap = generate_overlay_base64(image.rgb, noise.residual, vit.confidence_map, artifacts.anomaly_map)
```

## Files Changed
- `backend/app/main.py`

## Status
✅ Completed''',
        'labels': ['completed', 'api', 'endpoint'],
        'state': 'closed'
    },
    {
        'title': 'Implement Pydantic Response Schemas',
        'body': '''## Description
Created Pydantic schemas for request/response validation and type safety.

## Implementation Details
- Defined AnalyzeResponse schema with all analysis fields
- Created Signal schema for individual forensic signals
- Added proper type hints for all fields
- Implemented automatic validation and serialization
- Supports API documentation generation

## Code Reference
```python
from pydantic import BaseModel

class Signal(BaseModel):
    name: str
    value: float
    detail: str

class AnalyzeResponse(BaseModel):
    authenticity_score: float
    ai_probability: float
    verdict: str
    decision_band: str
    model_calibrated: bool
    forensic_report: str
    noise_signal: Signal
    ela_signal: Signal
    edge_signal: Signal
    cnn_signal: Signal
    heatmap: str
    latency_ms: float
```

## Files Changed
- `backend/app/schemas.py`

## Status
✅ Completed''',
        'labels': ['completed', 'validation', 'schemas'],
        'state': 'closed'
    },
    {
        'title': 'Implement Shannon Entropy Calculation',
        'body': '''## Description
Created Shannon entropy calculation for noise pattern analysis in forensic detection.

## Implementation Details
- Implemented histogram-based probability distribution
- Added log-entropy calculation with zero-probability handling
- Used NumPy for efficient vectorized operations
- Provides statistical measure of noise uniformity
- Higher entropy indicates synthetic generation patterns

## Code Reference
```python
def _shannon_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    prob = hist / np.maximum(hist.sum(), 1.0)
    nz = prob[prob > 0]
    return float(-(nz * np.log2(nz)).sum())
```

## Files Changed
- `backend/app/services/noise_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'algorithm', 'statistics'],
        'state': 'closed'
    },
    {
        'title': 'Implement ViT Classifier Caching',
        'body': '''## Description
Added LRU caching for ViT classifier to avoid redundant model loading and improve performance.

## Implementation Details
- Implemented @lru_cache decorator for singleton pattern
- Cached classifier instance across multiple requests
- Reduced memory usage by preventing duplicate model loading
- Improved response time for subsequent requests
- Maintains thread-safe access to model instance

## Code Reference
```python
from functools import lru_cache

@lru_cache(maxsize=1)
def get_vit_classifier() -> ViTClassifier:
    return ViTClassifier()
```

## Files Changed
- `backend/app/services/vit_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'optimization', 'caching'],
        'state': 'closed'
    },
    {
        'title': 'Implement Neutral Mode for Uncalibrated Model',
        'body': '''## Description
Added neutral mode for ViT stream when no forensic checkpoint is loaded to avoid misleading predictions.

## Implementation Details
- Implemented calibration status tracking
- Added neutral probability (0.5) for uncalibrated models
- Created informative detail messages explaining neutral mode
- Prevents false confidence from untrained models
- Returns "Inconclusive" verdict when not calibrated

## Code Reference
```python
if self.is_calibrated:
    with torch.inference_mode():
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
    ai_probability = float(probs[self.ai_class_index])
else:
    # Without a forensic checkpoint, avoid random/unreliable class decisions.
    ai_probability = 0.5
    detail = (
        "ViT checkpoint not loaded; neural stream is running in neutral mode "
        "(ai_probability=0.50). Set FORENSICHECK_VIT_WEIGHTS for calibrated predictions."
    )
```

## Files Changed
- `backend/app/services/vit_stream.py`, `backend/app/services/fusion.py`

## Status
✅ Completed''',
        'labels': ['completed', 'safety', 'reliability'],
        'state': 'closed'
    },
    {
        'title': 'Implement Edge-Based Confidence Mapping',
        'body': '''## Description
Created edge-based confidence map generation for explainable AI visualization.

## Implementation Details
- Implemented Laplacian edge detection for feature extraction
- Added edge map normalization to 0-1 range
- Combined edge strength with AI probability for confidence
- Clipped values to ensure valid probability range
- Provides spatial explanation of AI decision regions

## Code Reference
```python
def infer(self, rgb: np.ndarray) -> VitResult:
    # ... inference code ...
    
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges = cv2.Laplacian(gray, cv2.CV_32F)
    edge_map = cv2.normalize(np.abs(edges), None, 0.0, 1.0, cv2.NORM_MINMAX)
    confidence_map = np.clip(edge_map * max(ai_probability, 0.35), 0.0, 1.0)
    return VitResult(
        ai_probability=ai_probability,
        detail=detail,
        confidence_map=confidence_map,
        is_calibrated=self.is_calibrated,
    )
```

## Files Changed
- `backend/app/services/vit_stream.py`

## Status
✅ Completed''',
        'labels': ['completed', 'visualization', 'explainability'],
        'state': 'closed'
    },
    
    # UNCOMPLETED ISSUES (4)
    {
        'title': 'Add Batch Analysis Support',
        'body': '''## Description
Implement batch image analysis endpoint for processing multiple images at once.

## Requirements
- Add POST /analyze-batch endpoint accepting multiple files
- Implement parallel processing for batch efficiency
- Add batch result aggregation and summary statistics
- Implement progress tracking for long-running batches
- Add batch size limits and rate limiting
- Support CSV/JSON export of batch results

## Priority
High

## Labels
feature, batch, performance''',
        'labels': ['feature', 'batch', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Implement Model Training Pipeline',
        'body': '''## Description
Add comprehensive model training pipeline for fine-tuning ViT on forensic datasets.

## Requirements
- Implement training script with data augmentation
- Add validation split and early stopping
- Implement learning rate scheduling
- Add model checkpointing and resumption
- Implement training metrics logging (TensorBoard/MLflow)
- Add hyperparameter tuning support

## Priority
High

## Labels
feature, training, machine-learning''',
        'labels': ['feature', 'training', 'machine-learning'],
        'state': 'open'
    },
    {
        'title': 'Add Video Frame Analysis',
        'body': '''## Description
Implement video analysis capability for detecting AI-generated content in videos.

## Requirements
- Add video upload and frame extraction
- Implement frame-by-frame analysis
- Add temporal consistency checking
- Implement video-level verdict aggregation
- Add frame-level timeline visualization
- Support common video formats (MP4, AVI, MOV)

## Priority
Medium

## Labels
feature, video, analysis''',
        'labels': ['feature', 'video', 'analysis'],
        'state': 'open'
    },
    {
        'title': 'Implement API Authentication and Rate Limiting',
        'body': '''## Description
Add authentication system and rate limiting for production deployment.

## Requirements
- Implement API key authentication
- Add JWT token support for user sessions
- Implement rate limiting per user/IP
- Add usage analytics and monitoring
- Implement admin dashboard for key management
- Add request quota management

## Priority
High

## Labels
feature, security, authentication''',
        'labels': ['feature', 'security', 'authentication'],
        'state': 'open'
    },
    
    # OPEN ISSUES (25) - Mix of bugs and features
    {
        'title': 'Fix AI Photo Prediction Accuracy',
        'body': '''## Bug Description
The current model does not predict AI-generated photos correctly. The ViT model needs better fine-tuning on forensic datasets.

## Current Behavior
The ViT stream uses pre-trained weights without proper forensic fine-tuning:
```python
self.model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
```

## Expected Behavior
- Train ViT model on labeled real vs AI-generated image datasets
- Implement proper data augmentation for forensic features
- Add class-balanced training to handle real/AI distribution
- Implement fine-tuning with appropriate learning rate
- Add validation on held-out forensic test set
- Achieve >90% accuracy on AI-generated image detection

## Proposed Implementation
```python
# Training script needed
def train_vit(data_dir, output_path, epochs=10, batch_size=16):
    train_dataset = ForensicDataset(data_dir, split='train')
    val_dataset = ForensicDataset(data_dir, split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
    model.heads.head = torch.nn.Linear(model.heads.head.in_features, 2)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
```

## Files Affected
- `backend/scripts/train_vit.py` (new)
- `backend/app/services/vit_stream.py`

## Priority
Critical

## Labels
bug, accuracy, model-training''',
        'labels': ['bug', 'accuracy', 'model-training'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Input Size Validation',
        'body': '''## Bug Description
No validation for image size. Very large images can cause memory issues or slow processing.

## Current Behavior
No size check in preprocessing:
```python
def decode_image(file_bytes: bytes) -> PreprocessedImage:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    rgb = np.array(image, dtype=np.uint8)
    # No size validation
```

## Expected Behavior
- Add maximum image size validation (e.g., 10MB file, 4096x4096 pixels)
- Implement automatic resizing for oversized images
- Add aspect ratio preservation during resize
- Return informative error messages for invalid inputs
- Add size limits configuration via environment variables

## Proposed Implementation
```python
MAX_IMAGE_SIZE = 4096
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

def decode_image(file_bytes: bytes) -> PreprocessedImage:
    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError(f"Image file too large (max {MAX_FILE_SIZE/1024/1024}MB)")
    
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    width, height = image.size
    
    if width > MAX_IMAGE_SIZE or height > MAX_IMAGE_SIZE:
        # Resize while preserving aspect ratio
        ratio = min(MAX_IMAGE_SIZE / width, MAX_IMAGE_SIZE / height)
        new_size = (int(width * ratio), int(height * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    
    rgb = np.array(image, dtype=np.uint8)
```

## Files Affected
- `backend/app/services/preprocess.py`

## Priority
High

## Labels
bug, validation, performance''',
        'labels': ['bug', 'validation', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Image Format Support',
        'body': '''## Bug Description
Limited image format support. Only basic formats are handled, may fail on some image types.

## Current Behavior
Basic PIL conversion without format-specific handling:
```python
image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
```

## Expected Behavior
- Add support for PNG, JPEG, WebP, TIFF, BMP
- Implement format-specific error handling
- Add EXIF data preservation for JPEG
- Support animated GIFs (first frame only)
- Add format detection and validation

## Proposed Implementation
```python
SUPPORTED_FORMATS = ['PNG', 'JPEG', 'WEBP', 'TIFF', 'BMP']

def decode_image(file_bytes: bytes) -> PreprocessedImage:
    try:
        image = Image.open(io.BytesIO(file_bytes))
        
        # Validate format
        if image.format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported image format: {image.format}")
        
        # Handle EXIF for JPEG
        if image.format == 'JPEG':
            image = ImageOps.exif_transpose(image)
        
        image = image.convert("RGB")
        rgb = np.array(image, dtype=np.uint8)
```

## Files Affected
- `backend/app/services/preprocess.py`

## Priority
Medium

## Labels
bug, compatibility, feature''',
        'labels': ['bug', 'compatibility', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Error Handling in Analysis Pipeline',
        'body': '''## Bug Description
No comprehensive error handling. Corrupted images or processing failures cause unhandled exceptions.

## Current Behavior
No try-catch blocks in analysis pipeline:
```python
image = decode_image(data)
noise = run_noise_stream(image.gray)
artifacts = run_artifact_stream(image.bgr, image.gray)
vit = get_vit_classifier().infer(image.rgb)
```

## Expected Behavior
- Add try-catch blocks around each analysis stream
- Implement graceful degradation on partial failures
- Add detailed error messages for debugging
- Return partial results when some streams fail
- Log all errors for monitoring

## Proposed Implementation
```python
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)) -> AnalyzeResponse:
    try:
        data = await file.read()
        image = decode_image(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decoding failed: {str(e)}")
    
    try:
        noise = run_noise_stream(image.gray)
    except Exception as e:
        noise = NoiseStreamResult(residual=np.zeros_like(image.gray), entropy=0.0, 
                                high_freq_ratio=0.0, ai_noise_probability=0.5, 
                                detail=f"Noise analysis failed: {str(e)}")
    
    try:
        artifacts = run_artifact_stream(image.bgr, image.gray)
    except Exception as e:
        artifacts = ArtifactStreamResult(ela_score=0.0, edge_artifact_score=0.0,
                                       ai_artifact_probability=0.5, ela_detail="", 
                                       edge_detail="", anomaly_map=np.zeros_like(image.gray))
```

## Files Affected
- `backend/app/main.py`

## Priority
High

## Labels
bug, error-handling, reliability''',
        'labels': ['bug', 'error-handling', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Request Size Limit',
        'body': '''## Bug Description
No request size limit. Large file uploads could exhaust server memory.

## Current Behavior
No size limit on file uploads:
```python
data = await file.read()
# No size check
```

## Expected Behavior
- Add maximum request size limit (e.g., 50MB)
- Implement streaming upload for large files
- Add request timeout configuration
- Return 413 error for oversized requests
- Log oversized request attempts

## Proposed Implementation
```python
from fastapi import Request

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, file: UploadFile = File(...)):
    # Check content-length header
    content_length = request.headers.get('content-length')
    if content_length and int(content_length) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Request too large (max 50MB)")
    
    data = await file.read()
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")
```

## Files Affected
- `backend/app/main.py`

## Priority
High

## Labels
bug, security, performance''',
        'labels': ['bug', 'security', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing CORS Origin Whitelist',
        'body': '''## Bug Description
CORS configured with wildcard origins. Security risk for production deployment.

## Current Behavior
Wildcard CORS configuration:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
```

## Expected Behavior
- Implement origin whitelist configuration
- Add environment-specific CORS settings
- Implement credential support properly
- Add pre-flight request caching
- Configure allowed headers explicitly

## Proposed Implementation
```python
import os
from app.services.config import get_float_env

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,
)
```

## Files Affected
- `backend/app/main.py`

## Priority
High

## Labels
bug, security''',
        'labels': ['bug', 'security'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Response Compression',
        'body': '''## Bug Description
No response compression. Heatmap base64 strings are large and slow to transfer.

## Current Behavior
No compression middleware:
```python
return AnalyzeResponse(
    # ... includes large base64 heatmap
    heatmap=heatmap,
)
```

## Expected Behavior
- Add gzip compression middleware
- Implement compression for large responses
- Add compression level configuration
- Monitor compression ratio
- Improve response times for large images

## Proposed Implementation
```python
from fastapi.middleware.gzip import GZipMiddleware

app.add_middleware(GZipMiddleware, minimum_size=1000)
```

## Files Affected
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, performance, optimization''',
        'labels': ['bug', 'performance', 'optimization'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Logging System',
        'body': '''## Bug Description
No logging system. Difficult to debug issues and monitor production performance.

## Current Behavior
No logging in the application:
```python
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # No logging
```

## Expected Behavior
- Add structured logging (Python logging)
- Log request/response times
- Log analysis results and errors
- Implement log levels (DEBUG, INFO, WARNING, ERROR)
- Add log rotation for production

## Proposed Implementation
```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    logger.info(f"Analysis request started: {file.filename}")
    started = time.perf_counter()
    # ... analysis code
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(f"Analysis completed: {file.filename}, verdict={fused.verdict}, latency={elapsed_ms:.2f}ms")
```

## Files Affected
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, logging, monitoring''',
        'labels': ['bug', 'logging', 'monitoring'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Metrics Collection',
        'body': '''## Bug Description
No metrics collection. Cannot monitor system performance and usage patterns.

## Current Behavior
No metrics tracking:
```python
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # No metrics
```

## Expected Behavior
- Add request count tracking
- Implement latency percentiles tracking
- Add error rate monitoring
- Track model inference times per stream
- Integrate with monitoring system (Prometheus/DataDog)

## Proposed Implementation
```python
from prometheus_client import Counter, Histogram
import time

analysis_requests = Counter('forensic_analysis_requests_total', 'Total analysis requests')
analysis_latency = Histogram('forensic_analysis_latency_seconds', 'Analysis latency')

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    analysis_requests.inc()
    with analysis_latency.time():
        # ... analysis code
```

## Files Affected
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, monitoring, performance''',
        'labels': ['bug', 'monitoring', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Database Persistence',
        'body': '''## Bug Description
No database for storing analysis history. Cannot track usage or audit results.

## Current Behavior
No database integration:
```python
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # Results not persisted
```

## Expected Behavior
- Add database for analysis history
- Store analysis results with timestamps
- Implement user/session tracking
- Add audit trail for forensic investigations
- Support history query API

## Proposed Implementation
```python
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

Base = declarative_base()

class AnalysisRecord(Base):
    __tablename__ = 'analyses'
    id = Column(Integer, primary_key=True)
    filename = Column(String)
    verdict = Column(String)
    authenticity_score = Column(Float)
    ai_probability = Column(Float)
    timestamp = Column(DateTime)
```

## Files Affected
- `backend/app/database.py` (new)
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, database, feature''',
        'labels': ['bug', 'database', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Unit Tests',
        'body': '''## Bug Description
No unit tests. Code changes can introduce regressions without detection.

## Current Behavior
No test files exist:
```python
# No tests directory
```

## Expected Behavior
- Add pytest configuration
- Write unit tests for all service modules
- Add integration tests for API endpoints
- Implement test coverage reporting
- Add CI/CD test automation
- Target minimum 80% code coverage

## Proposed Implementation
```python
# tests/test_noise_stream.py
import pytest
import numpy as np
from app.services.noise_stream import run_noise_stream

def test_noise_stream():
    gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    result = run_noise_stream(gray)
    assert 0 <= result.entropy <= 8
    assert 0 <= result.high_freq_ratio <= 1
    assert 0 <= result.ai_noise_probability <= 1
```

## Files Affected
- `tests/` directory (new)

## Priority
High

## Labels
bug, testing, quality''',
        'labels': ['bug', 'testing', 'quality'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Model Version Tracking',
        'body': '''## Bug Description
No model version tracking. Difficult to track which model version produced which results.

## Current Behavior
No version information in responses:
```python
return AnalyzeResponse(
    # No model version
)
```

## Expected Behavior
- Add model version to response
- Track checkpoint hash/commit
- Implement model version comparison
- Add A/B testing support
- Support model rollback capability

## Proposed Implementation
```python
class ViTClassifier:
    def __init__(self) -> None:
        self.model_version = self._get_model_version()
    
    def _get_model_version(self) -> str:
        if self.is_calibrated and self.weights_path:
            # Return hash or commit ID
            return hashlib.sha256(open(self.weights_path, 'rb').read()).hexdigest()[:8]
        return "pretrained"

# In response
return AnalyzeResponse(
    model_version=get_vit_classifier().model_version,
)
```

## Files Affected
- `backend/app/services/vit_stream.py`
- `backend/app/schemas.py`

## Priority
Medium

## Labels
bug, versioning, feature''',
        'labels': ['bug', 'versioning', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Cache Control Headers',
        'body': '''## Bug Description
No cache control headers. Responses may be cached incorrectly by browsers/proxies.

## Current Behavior
No cache headers in responses:
```python
return AnalyzeResponse(...)
```

## Expected Behavior
- Add Cache-Control headers to prevent caching
- Add ETag for conditional requests
- Implement proper cache strategy for static assets
- Add Vary headers for content negotiation
- Configure cache for different response types

## Proposed Implementation
```python
from fastapi import Response

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    # ... analysis code
    response = AnalyzeResponse(...)
    return Response(
        content=response.model_dump_json(),
        media_type="application/json",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )
```

## Files Affected
- `backend/app/main.py`

## Priority
Low

## Labels
bug, http, caching''',
        'labels': ['bug', 'http', 'caching'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Request ID Tracking',
        'body': '''## Bug Description
No request ID for tracing. Difficult to debug distributed requests.

## Current Behavior
No request tracking:
```python
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # No request ID
```

## Expected Behavior
- Add unique request ID to each request
- Implement request ID propagation
- Add request ID to logs
- Implement request ID in response headers
- Add request ID correlation

## Proposed Implementation
```python
import uuid
from fastapi import Request

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response

@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    request_id = request.state.request_id
    logger.info(f"Analysis started", request_id=request_id)
```

## Files Affected
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, debugging, monitoring''',
        'labels': ['bug', 'debugging', 'monitoring'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Health Check Details',
        'body': '''## Bug Description
Health check endpoint returns minimal information. Cannot diagnose system issues.

## Current Behavior
Simple health check:
```python
@app.get("/health")
def health() -> dict:
    return {"ok": True}
```

## Expected Behavior
- Add model loading status
- Check GPU availability
- Add memory usage information
- Check disk space for models
- Add dependency health checks

## Proposed Implementation
```python
@app.get("/health")
def health() -> dict:
    classifier = get_vit_classifier()
    return {
        "ok": True,
        "model_loaded": classifier.is_calibrated,
        "device": str(classifier.device),
        "model_version": classifier.model_version if hasattr(classifier, 'model_version') else None,
        "gpu_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
```

## Files Affected
- `backend/app/main.py`

## Priority
Medium

## Labels
bug, monitoring, infrastructure''',
        'labels': ['bug', 'monitoring', 'infrastructure'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Timeout Configuration',
        'body': '''## Bug Description
No timeout configuration. Long-running requests can hang indefinitely.

## Current Behavior
No timeout handling:
```python
data = await file.read()
# No timeout
```

## Expected Behavior
- Add read timeout for file uploads
- Implement processing timeout
- Add timeout for model inference
- Return 408 error on timeout
- Configure timeout via environment variables

## Proposed Implementation
```python
from fastapi.concurrency import run_in_threadpool

TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT", "30"))

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        data = await asyncio.wait_for(file.read(), timeout=TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=408, detail="Request timeout")
    
    try:
        result = await asyncio.wait_for(
            run_in_threadpool(process_analysis, data),
            timeout=TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=408, detail="Analysis timeout")
```

## Files Affected
- `backend/app/main.py`

## Priority
High

## Labels
bug, performance, reliability''',
        'labels': ['bug', 'performance', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Image Metadata Extraction',
        'body': '''## Bug Description
No metadata extraction. Cannot detect metadata-based AI generation artifacts.

## Current Behavior
No metadata analysis:
```python
image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
# Metadata ignored
```

## Expected Behavior
- Extract EXIF metadata from images
- Detect metadata anomalies (missing, inconsistent)
- Check for AI generation tool signatures
- Add metadata-based probability score
- Include metadata in forensic report

## Proposed Implementation
```python
from PIL import ExifTags

def extract_metadata(image_bytes: bytes) -> dict:
    image = Image.open(io.BytesIO(image_bytes))
    exif = {}
    if hasattr(image, '_getexif'):
        for tag, value in image._getexif().items():
            exif[ExifTags.TAGS.get(tag, tag)] = value
    return exif

def detect_metadata_anomalies(exif: dict) -> float:
    # Check for missing common fields
    # Check for inconsistent timestamps
    # Check for AI tool signatures
    return anomaly_score
```

## Files Affected
- `backend/app/services/metadata_stream.py` (new)
- `backend/app/main.py`

## Priority
Medium

## Labels
feature, forensics, metadata''',
        'labels': ['feature', 'forensics', 'metadata'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Noise Pattern Analysis',
        'body': '''## Description
Implement advanced noise pattern analysis to detect AI generation artifacts beyond simple entropy.

## Requirements
- Add PRNU (Photo Response Non-Uniformity) analysis
- Implement frequency domain noise pattern matching
- Add sensor noise fingerprint detection
- Implement noise consistency checking across image regions
- Add noise-based AI generation detection
- Include noise pattern visualization

## Priority
Medium

## Labels
feature, forensics, noise-analysis''',
        'labels': ['feature', 'forensics', 'noise-analysis'],
        'state': 'open'
    },
    {
        'title': 'Add Missing GAN Fingerprint Detection',
        'body': '''## Description
Implement GAN fingerprint detection to identify specific AI generation models.

## Requirements
- Add GAN artifact pattern recognition
- Implement frequency domain GAN signature detection
- Add model-specific fingerprint database
- Implement GAN version identification
- Add GAN fingerprint confidence scoring
- Include detected GAN model in report

## Priority
Medium

## Labels
feature, forensics, gan-detection''',
        'labels': ['feature', 'forensics', 'gan-detection'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Face Analysis Integration',
        'body': '''## Description
Integrate face detection and analysis for AI-generated face detection.

## Requirements
- Add face detection using MediaPipe or MTCNN
- Implement face quality assessment
- Add face consistency analysis
- Implement deepfake detection features
- Add face landmark-based AI detection
- Include face-specific forensic signals

## Priority
Low

## Labels
feature, forensics, face-detection''',
        'labels': ['feature', 'forensics', 'face-detection'],
        'state': 'open'
    },
    {
        'title': 'Add Missing API Documentation',
        'body': '''## Bug Description
Limited API documentation. Difficult for external developers to integrate.

## Current Behavior
Only auto-generated Swagger docs from FastAPI.

## Expected Behavior
- Add detailed API documentation
- Include request/response examples
- Add authentication documentation
- Add error response documentation
- Include integration guides
- Add SDK documentation

## Files Affected
- `docs/` directory

## Priority
Medium

## Labels
bug, documentation, feature''',
        'labels': ['bug', 'documentation', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Docker Optimization',
        'body': '''## Bug Description
Docker image not optimized. Large image size and slow build times.

## Current Behavior
Basic Dockerfile without optimization:
```dockerfile
FROM python:3.11
COPY requirements.txt .
RUN pip install -r requirements.txt
```

## Expected Behavior
- Use multi-stage builds
- Implement layer caching
- Minimize image size with alpine base
- Add .dockerignore for smaller builds
- Optimize dependency installation
- Add build argument configuration

## Proposed Implementation
```dockerfile
FROM python:3.11-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /root/.local /root/.local
COPY . .
ENV PATH=/root/.local/bin:$PATH
```

## Files Affected
- `backend/Dockerfile`

## Priority
Low

## Labels
bug, docker, optimization''',
        'labels': ['bug', 'docker', 'optimization'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Environment-Specific Configurations',
        'body': '''## Bug Description
No separation between development, staging, and production configurations.

## Current Behavior
Single configuration for all environments.

## Expected Behavior
- Add environment-specific config files
- Implement configuration validation
- Add secrets management integration
- Separate development and production settings
- Add configuration documentation

## Files Affected
- `backend/app/services/config.py`

## Priority
Medium

## Labels
bug, configuration, infrastructure''',
        'labels': ['bug', 'configuration', 'infrastructure'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Backup and Recovery System',
        'body': '''## Bug Description
No automated backup system. Risk of data loss for analysis history.

## Current Behavior
No database backup or recovery mechanisms.

## Expected Behavior
- Implement automated database backups
- Add backup scheduling
- Implement backup retention policies
- Add disaster recovery procedures
- Implement backup verification
- Add restore testing

## Files Affected
- (infrastructure level)

## Priority
Low

## Labels
bug, reliability, infrastructure''',
        'labels': ['bug', 'reliability', 'infrastructure'],
        'state': 'open'
    }
]

# ──────────────────────────────────────────────────────────────────────────
# Network Check Functions
# ──────────────────────────────────────────────────────────────────────────
    }
}

class Renderer:
    def __init__(self, W, H, palette='neon'):
        self.W = W
        self.H = H
        self.set_palette(palette)
        # ... existing code
    
    def set_palette(self, palette_name):
        colors = COLOR_PALETTES[palette_name]
        self.C_CYAN = colors['left_arm']
        self.C_MAGENTA = colors['right_arm']
        self.C_GOLD = colors['legs']
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, customization, feature''',
        'labels': ['bug', 'customization', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Trail Length Configuration',
        'body': '''## Bug Description
Trail length is hardcoded to 45 frames. No way to adjust trail duration.

## Current Behavior
Trail maxlen is hardcoded:
```python
self.trails: dict[int, deque] = {k: deque(maxlen=45) for k in EXTREMITIES}
```

## Expected Behavior
- Add configurable trail length
- Implement trail length based on velocity
- Add trail length presets (short, medium, long)
- Implement trail fade curve customization
- Add trail length adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, trail_length=45):
        self.W = W
        self.H = H
        self.trail_length = trail_length
        self.trails: dict[int, deque] = {k: deque(maxlen=trail_length) for k in EXTREMITIES}
        # ... existing code
    
    def set_trail_length(self, length):
        self.trail_length = length
        for k in EXTREMITIES:
            self.trails[k] = deque(maxlen=length)
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, configuration, feature''',
        'labels': ['bug', 'configuration', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Bloom Intensity Control',
        'body': '''## Bug Description
Bloom intensity is hardcoded. No way to adjust glow strength.

## Current Behavior
Bloom weights are hardcoded:
```python
self.canvas += blur_big * 0.20 + blur_med * 0.15
```

## Expected Behavior
- Add configurable bloom intensity
- Implement bloom intensity presets
- Add bloom intensity adjustment with keyboard
- Implement bloom radius configuration
- Add bloom quality settings

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, bloom_intensity=0.35):
        self.W = W
        self.H = H
        self.bloom_intensity = bloom_intensity
        # ... existing code
    
    def _bloom_pass(self):
        c8 = np.clip(self.canvas, 0, 255).astype(np.uint8)
        blur_big  = cv2.GaussianBlur(c8, (55, 55), 0).astype(np.float32)
        blur_med  = cv2.GaussianBlur(c8, (21, 21), 0).astype(np.float32)
        self.canvas += blur_big * (self.bloom_intensity * 0.57) + blur_med * (self.bloom_intensity * 0.43)
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, customization, feature''',
        'labels': ['bug', 'customization', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Gravity Configuration',
        'body': '''## Bug Description
Gravity is hardcoded to 0.05. No way to adjust or disable gravity.

## Current Behavior
Gravity is hardcoded:
```python
SPARK_GRAVITY = 0.05
self.vel[:n, 1] += SPARK_GRAVITY
```

## Expected Behavior
- Add configurable gravity strength
- Implement gravity direction control
- Add zero-gravity mode for space effects
- Implement gravity based on body orientation
- Add gravity presets (earth, moon, zero)

## Proposed Implementation
```python
class ParticleEngine:
    def __init__(self, W, H, gravity=0.05):
        self.W = W
        self.H = H
        self.gravity = gravity
        # ... existing code
    
    def update(self):
        if self.n == 0:
            return
        n = self.n
        self.pos[:n]    += self.vel[:n]
        self.vel[:n]    *= SPARK_FRICTION
        self.vel[:n, 1] += self.gravity
        self.life[:n]   -= 1
        # ... existing code
```

## Files Affected
- `src/particle_engine.py`

## Priority
Low

## Labels
bug, physics, configuration''',
        'labels': ['bug', 'physics', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Friction Configuration',
        'body': '''## Bug Description
Friction is hardcoded to 0.87. No way to adjust particle decay rate.

## Current Behavior
Friction is hardcoded:
```python
SPARK_FRICTION = 0.87
self.vel[:n] *= SPARK_FRICTION
```

## Expected Behavior
- Add configurable friction coefficient
- Implement friction presets (air, water, vacuum)
- Add friction based on particle size
- Implement variable friction for different effects
- Add friction adjustment with keyboard

## Proposed Implementation
```python
class ParticleEngine:
    def __init__(self, W, H, friction=0.87):
        self.W = W
        self.H = H
        self.friction = friction
        # ... existing code
    
    def update(self):
        if self.n == 0:
            return
        n = self.n
        self.pos[:n]    += self.vel[:n]
        self.vel[:n]    *= self.friction
        self.vel[:n, 1] += SPARK_GRAVITY
        self.life[:n]   -= 1
        # ... existing code
```

## Files Affected
- `src/particle_engine.py`

## Priority
Low

## Labels
bug, physics, configuration''',
        'labels': ['bug', 'physics', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Canvas Decay Configuration',
        'body': '''## Bug Description
Canvas decay is hardcoded to 0.80. No way to adjust trail fade speed.

## Current Behavior
Canvas decay is hardcoded:
```python
self.canvas *= 0.80
```

## Expected Behavior
- Add configurable canvas decay rate
- Implement decay presets (fast, medium, slow)
- Add decay based on particle count
- Implement variable decay for different effects
- Add decay adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, canvas_decay=0.80):
        self.W = W
        self.H = H
        self.canvas_decay = canvas_decay
        # ... existing code
    
    def frame(self, lm_dict, engine, bg_frame=None):
        # Decay the persistent canvas
        self.canvas *= self.canvas_decay
        np.clip(self.canvas, 0, 255, out=self.canvas)
        # ... existing code
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Smoothing Window Configuration',
        'body': '''## Bug Description
Smoothing window is hardcoded to 6 frames. No way to adjust smoothing strength.

## Current Behavior
Smoothing window is hardcoded:
```python
self.smoother = Smoother(window=6)
```

## Expected Behavior
- Add configurable smoothing window size
- Implement smoothing presets (light, medium, heavy)
- Add adaptive smoothing based on movement speed
- Implement per-joint smoothing configuration
- Add smoothing adjustment with keyboard

## Proposed Implementation
```python
class Smoother:
    def __init__(self, window=6):
        self._h: dict[int, deque] = {}
        self._w = window
    
    def set_window(self, window):
        self._w = window
        # Clear existing history with new window size
        for k in self._h:
            self._h[k] = deque(maxlen=window)

class KineticGhostApp:
    def __init__(self, smoothing_window=6):
        # ... existing code
        self.smoother = Smoother(window=smoothing_window)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, smoothing, configuration''',
        'labels': ['bug', 'smoothing', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Visibility Threshold Configuration',
        'body': '''## Bug Description
Visibility threshold is hardcoded to 0.45. No way to adjust landmark filtering sensitivity.

## Current Behavior
Visibility threshold is hardcoded:
```python
if lm.visibility > 0.45:
```

## Expected Behavior
- Add configurable visibility threshold
- Implement adaptive threshold based on lighting
- Add threshold presets (strict, medium, lenient)
- Implement per-joint threshold configuration
- Add threshold adjustment with keyboard

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self, visibility_threshold=0.45):
        # ... existing code
        self.visibility_threshold = visibility_threshold
    
    def _extract_landmarks(self, results) -> dict:
        out = {}
        if not results.pose_landmarks:
            return out
        for idx, lm in enumerate(results.pose_landmarks.landmark):
            if lm.visibility > self.visibility_threshold:
                rx = int(lm.x * self.W)
                ry = int(lm.y * self.H)
                sx, sy = self.smoother(idx, rx, ry)
                out[idx] = (sx, sy)
        return out
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, filtering, configuration''',
        'labels': ['bug', 'filtering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Velocity Threshold Configuration',
        'body': '''## Bug Description
Velocity threshold is hardcoded to 3 pixels/frame. No way to adjust burst sensitivity.

## Current Behavior
Velocity threshold is hardcoded:
```python
if speed > 3:
    self.engine.burst(sx, sy, dx, dy, color.tolist(), speed)
```

## Expected Behavior
- Add configurable velocity threshold
- Implement threshold presets (sensitive, normal, insensitive)
- Add adaptive threshold based on particle count
- Implement per-extremity threshold configuration
- Add threshold adjustment with keyboard

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self, velocity_threshold=3):
        # ... existing code
        self.velocity_threshold = velocity_threshold
    
    def _emit_extremity_bursts(self, lm_dict: dict):
        for idx, color in EXTREMITIES.items():
            if idx not in lm_dict:
                continue
            sx, sy = lm_dict[idx]
            self.renderer.trails[idx].append((sx, sy))
            
            if idx in self.prev_lm:
                px, py = self.prev_lm[idx]
                dx, dy = sx - px, sy - py
                speed  = np.sqrt(dx**2 + dy**2)
                if speed > self.velocity_threshold:
                    self.engine.burst(sx, sy, dx, dy, color.tolist(), speed)
            
            self.prev_lm[idx] = (sx, sy)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, physics, configuration''',
        'labels': ['bug', 'physics', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Particle Size Variation',
        'body': '''## Bug Description
Particle size is random but not configurable. No way to control particle size distribution.

## Current Behavior
Particle size is random with fixed range:
```python
self.size[i:j] = np.random.uniform(0.5, 2.5, n)
```

## Expected Behavior
- Add configurable particle size range
- Implement size presets (small, medium, large)
- Add size based on particle velocity
- Implement size variation control
- Add size adjustment with keyboard

## Proposed Implementation
```python
class ParticleEngine:
    def __init__(self, W, H, size_range=(0.5, 2.5)):
        self.W = W
        self.H = H
        self.size_min, self.size_max = size_range
        # ... existing code
    
    def burst(self, cx, cy, dx, dy, color, speed):
        # ... existing code
        self.size[i:j] = np.random.uniform(self.size_min, self.size_max, n)
```

## Files Affected
- `src/particle_engine.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Particle Life Configuration',
        'body': '''## Bug Description
Particle life is hardcoded to 30-75 frames. No way to adjust particle duration.

## Current Behavior
Particle life is hardcoded:
```python
base_life = np.random.uniform(30, 75, n)
```

## Expected Behavior
- Add configurable particle life range
- Implement life presets (short, medium, long)
- Add life based on particle velocity
- Implement life variation control
- Add life adjustment with keyboard

## Proposed Implementation
```python
class ParticleEngine:
    def __init__(self, W, H, life_range=(30, 75)):
        self.W = W
        self.H = H
        self.life_min, self.life_max = life_range
        # ... existing code
    
    def burst(self, cx, cy, dx, dy, color, speed):
        # ... existing code
        base_life = np.random.uniform(self.life_min, self.life_max, n)
        self.life[i:j] = base_life
        self.maxlife[i:j] = base_life
```

## Files Affected
- `src/particle_engine.py`

## Priority
Low

## Labels
bug, physics, configuration''',
        'labels': ['bug', 'physics', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Stardust Density Configuration',
        'body': '''## Bug Description
Stardust point count is hardcoded to 90 per bone. No way to adjust density.

## Current Behavior
Stardust count is hardcoded:
```python
self._add_stardust_segment(p1, p2, color, n_pts=90, scatter=9)
```

## Expected Behavior
- Add configurable stardust density
- Implement density presets (sparse, medium, dense)
- Add density based on bone length
- Implement density variation control
- Add density adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, stardust_density=90):
        self.W = W
        self.H = H
        self.stardust_density = stardust_density
        # ... existing code
    
    def _add_stardust_segment(self, p1, p2, color, n_pts=None, scatter=9):
        if n_pts is None:
            n_pts = self.stardust_density
        # ... existing code
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Stardust Scatter Configuration',
        'body': '''## Bug Description
Stardust scatter is hardcoded to 9 pixels. No way to adjust particle spread.

## Current Behavior
Stardust scatter is hardcoded:
```python
self._add_stardust_segment(p1, p2, color, n_pts=90, scatter=9)
```

## Expected Behavior
- Add configurable stardust scatter
- Implement scatter presets (tight, medium, loose)
- Add scatter based on bone length
- Implement scatter variation control
- Add scatter adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, stardust_scatter=9):
        self.W = W
        self.H = H
        self.stardust_scatter = stardust_scatter
        # ... existing code
    
    def _add_stardust_segment(self, p1, p2, color, n_pts=90, scatter=None):
        if scatter is None:
            scatter = self.stardust_scatter
        # ... existing code
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Joint Radius Configuration',
        'body': '''## Bug Description
Joint glow radius is hardcoded to 7 pixels. No way to adjust joint size.

## Current Behavior
Joint radius is hardcoded:
```python
self._draw_joint_glow(x, y, c, radius=7)
```

## Expected Behavior
- Add configurable joint radius
- Implement radius presets (small, medium, large)
- Add radius based on joint importance
- Implement radius variation control
- Add radius adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, joint_radius=7):
        self.W = W
        self.H = H
        self.joint_radius = joint_radius
        # ... existing code
    
    def _draw_joint_glow(self, x, y, color, radius=None):
        if radius is None:
            radius = self.joint_radius
        # ... existing code
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Neon Line Thickness Configuration',
        'body': '''## Bug Description
Neon line thickness is hardcoded. No way to adjust line width.

## Current Behavior
Line thickness is hardcoded:
```python
cv2.line(tmp, i1, i2, (color * 0.25).tolist(), 14, cv2.LINE_AA)
cv2.line(tmp, i1, i2, (color * 0.55).tolist(),  7, cv2.LINE_AA)
cv2.line(tmp, i1, i2, (color * 0.90).tolist(),  3, cv2.LINE_AA)
```

## Expected Behavior
- Add configurable line thickness
- Implement thickness presets (thin, medium, thick)
- Add thickness based on bone importance
- Implement thickness variation control
- Add thickness adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, line_thickness=(14, 7, 3)):
        self.W = W
        self.H = H
        self.line_thickness = line_thickness
        # ... existing code
    
    def _draw_neon_core(self, p1, p2, color):
        tmp = np.zeros_like(self.canvas)
        i1 = (int(p1[0]), int(p1[1]))
        i2 = (int(p2[0]), int(p2[1]))
        
        thick_outer, thick_mid, thin_core = self.line_thickness
        cv2.line(tmp, i1, i2, (color * 0.25).tolist(), thick_outer, cv2.LINE_AA)
        cv2.line(tmp, i1, i2, (color * 0.55).tolist(), thick_mid, cv2.LINE_AA)
        cv2.line(tmp, i1, i2, (color * 0.90).tolist(), thin_core, cv2.LINE_AA)
        cv2.line(tmp, i1, i2, C_WHITE.tolist(), 1, cv2.LINE_AA)
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Bloom Blur Radius Configuration',
        'body': '''## Bug Description
Bloom blur radius is hardcoded to 55x55 and 21x21. No way to adjust blur strength.

## Current Behavior
Blur radius is hardcoded:
```python
blur_big  = cv2.GaussianBlur(c8, (55, 55), 0).astype(np.float32)
blur_med  = cv2.GaussianBlur(c8, (21, 21), 0).astype(np.float32)
```

## Expected Behavior
- Add configurable blur radius
- Implement blur presets (subtle, medium, strong)
- Add blur based on performance
- Implement blur variation control
- Add blur adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, blur_radius=(55, 21)):
        self.W = W
        self.H = H
        self.blur_big_radius, self.blur_med_radius = blur_radius
        # ... existing code
    
    def _bloom_pass(self):
        c8 = np.clip(self.canvas, 0, 255).astype(np.uint8)
        blur_big  = cv2.GaussianBlur(c8, (self.blur_big_radius, self.blur_big_radius), 0).astype(np.float32)
        blur_med  = cv2.GaussianBlur(c8, (self.blur_med_radius, self.blur_med_radius), 0).astype(np.float32)
        self.canvas += blur_big * 0.20 + blur_med * 0.15
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Vignette Intensity Configuration',
        'body': '''## Bug Description
Vignette intensity is hardcoded to 0.65. No way to adjust vignette strength.

## Current Behavior
Vignette intensity is hardcoded:
```python
mask = np.clip(1.0 - dist * 0.65, 0, 1).astype(np.float32)
```

## Expected Behavior
- Add configurable vignette intensity
- Implement vignette presets (subtle, medium, strong)
- Add vignette toggle
- Implement vignette shape control
- Add vignette adjustment with keyboard

## Proposed Implementation
```python
class Renderer:
    def __init__(self, W, H, vignette_intensity=0.65):
        self.W = W
        self.H = H
        self.vignette_intensity = vignette_intensity
        # ... existing code
    
    def _vignette(self, img: np.ndarray) -> np.ndarray:
        H, W = img.shape[:2]
        cx, cy = W / 2, H / 2
        Y, X   = np.ogrid[:H, :W]
        dist   = np.sqrt((X - cx)**2 + (Y - cy)**2) / np.sqrt(cx**2 + cy**2)
        mask   = np.clip(1.0 - dist * self.vignette_intensity, 0, 1).astype(np.float32)
        mask3  = mask[:, :, np.newaxis]
        return (img.astype(np.float32) * mask3).astype(np.uint8)
```

## Files Affected
- `src/renderer.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Background Brightness Configuration',
        'body': '''## Bug Description
Background brightness is hardcoded to alpha=0.12. No way to adjust background visibility.

## Current Behavior
Background brightness is hardcoded:
```python
bg = cv2.convertScaleAbs(frame, alpha=0.12, beta=0)
```

## Expected Behavior
- Add configurable background brightness
- Implement brightness presets (dim, medium, bright)
- Add brightness adjustment with keyboard
- Implement brightness based on ambient light
- Add brightness slider in UI

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self, bg_brightness=0.12):
        # ... existing code
        self.bg_brightness = bg_brightness
    
    def run(self):
        # ... existing code
        if self.bg_mode == 1:
            bg = cv2.convertScaleAbs(frame, alpha=self.bg_brightness, beta=0)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, rendering, configuration''',
        'labels': ['bug', 'rendering', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Model Complexity Selection',
        'body': '''## Bug Description
MediaPipe model complexity is hardcoded to 2 (highest). No way to balance accuracy vs performance.

## Current Behavior
Model complexity is hardcoded:
```python
self.holistic = mp_h.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=2
)
```

## Expected Behavior
- Add configurable model complexity
- Implement complexity presets (fast, balanced, accurate)
- Add complexity based on performance
- Implement automatic complexity adjustment
- Add complexity toggle with keyboard

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self, model_complexity=2):
        # ... existing code
        mp_h = mp.solutions.holistic
        self.holistic = mp_h.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=model_complexity  # 0=Lite, 1=Full, 2=High
        )
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, performance, configuration''',
        'labels': ['bug', 'performance', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Confidence Threshold Configuration',
        'body': '''## Bug Description
Detection and tracking confidence are hardcoded to 0.5. No way to adjust sensitivity.

## Current Behavior
Confidence thresholds are hardcoded:
```python
self.holistic = mp_h.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=2
)
```

## Expected Behavior
- Add configurable confidence thresholds
- Implement threshold presets (strict, medium, lenient)
- Add adaptive threshold based on lighting
- Implement separate detection/tracking thresholds
- Add threshold adjustment with keyboard

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self, detection_confidence=0.5, tracking_confidence=0.5):
        # ... existing code
        mp_h = mp.solutions.holistic
        self.holistic = mp_h.Holistic(
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=2
        )
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, ai, configuration''',
        'labels': ['bug', 'ai', 'configuration'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Camera Selection',
        'body': '''## Bug Description
Camera is hardcoded to index 0. No way to select different cameras.

## Current Behavior
Camera index is hardcoded:
```python
self.cap = cv2.VideoCapture(0)
```

## Expected Behavior
- Add camera selection via command line
- Implement camera detection and listing
- Add camera switching with keyboard
- Implement camera preference saving
- Add camera resolution detection

## Proposed Implementation
```python
def list_cameras():
    available_cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cameras.append(i)
            cap.release()
    return available_cameras

def __init__(self, camera_index=0):
    cameras = list_cameras()
    if camera_index not in cameras:
        print(f"Camera {camera_index} not found. Available cameras: {cameras}")
        camera_index = cameras[0] if cameras else 0
    
    self.cap = cv2.VideoCapture(camera_index)
```

## Files Affected
- `src/kinetic_ghost.py`, `main.py`

## Priority
Medium

## Labels
bug, hardware, feature''',
        'labels': ['bug', 'hardware', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Resource Cleanup on Exit',
        'body': '''## Bug Description
Resources may not be properly cleaned up if application crashes unexpectedly.

## Current Behavior
Cleanup only in normal exit path:
```python
self.cap.release()
cv2.destroyAllWindows()
```

## Expected Behavior
- Implement try-finally for resource cleanup
- Add signal handler for graceful shutdown
- Implement context manager pattern
- Add cleanup confirmation
- Log cleanup operations

## Proposed Implementation
```python
import signal
import sys

class KineticGhostApp:
    def __init__(self):
        # ... existing code
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        print("\\nShutting down gracefully...")
        self.cleanup()
        sys.exit(0)
    
    def cleanup(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
    
    def run(self):
        try:
            # ... existing code
        finally:
            self.cleanup()
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
High

## Labels
bug, error-handling, reliability''',
        'labels': ['bug', 'error-handling', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Exception Handling in Main Loop',
        'body': '''## Bug Description
No exception handling in main loop. Single frame error crashes entire application.

## Current Behavior
No error handling in main loop:
```python
while self.cap.isOpened():
    ok, frame = self.cap.read()
    if not ok:
        continue
    # No try-except around processing
```

## Expected Behavior
- Add try-except around frame processing
- Implement error logging
- Add recovery from transient errors
- Implement error reporting to user
- Add error statistics tracking

## Proposed Implementation
```python
def run(self):
    error_count = 0
    max_errors = 10
    
    while self.cap.isOpened():
        try:
            ok, frame = self.cap.read()
            if not ok:
                continue
            
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.holistic.process(rgb)
            
            lm_dict = self._extract_landmarks(results)
            self._emit_extremity_bursts(lm_dict)
            
            self.engine.update()
            display = self.renderer.frame(lm_dict, self.engine, bg_frame=bg)
            
            cv2.imshow('KineticGhost', display)
            error_count = 0  # Reset on success
            
        except Exception as e:
            error_count += 1
            print(f"Error in frame processing: {e}")
            if error_count >= max_errors:
                print("Too many errors, shutting down...")
                break
            continue
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
High

## Labels
bug, error-handling, reliability''',
        'labels': ['bug', 'error-handling', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Memory Leak Prevention',
        'body': '''## Bug Description
Potential memory leak from persistent canvas and particle arrays over long sessions.

## Current Behavior
Canvas and arrays persist without cleanup:
```python
self.canvas = np.zeros((H, W, 3), dtype=np.float32)
self.pos = np.zeros((n, 2), dtype=np.float32)
```

## Expected Behavior
- Implement periodic memory cleanup
- Add memory usage monitoring
- Implement canvas reset on overflow
- Add particle array recycling
- Implement memory usage warnings

## Proposed Implementation
```python
import psutil
import gc

class Renderer:
    def __init__(self, W, H):
        self.W = W
        self.H = H
        self.canvas = np.zeros((H, W, 3), dtype=np.float32)
        self.frame_count = 0
    
    def frame(self, lm_dict, engine, bg_frame=None):
        self.frame_count += 1
        
        # Periodic canvas reset to prevent accumulation
        if self.frame_count % 1000 == 0:
            self.canvas *= 0.1  # Heavy decay
            gc.collect()
        
        # ... existing code

class KineticGhostApp:
    def run(self):
        while self.cap.isOpened():
            # ... existing processing
            
            # Memory monitoring
            if self.frame_count % 100 == 0:
                mem_usage = psutil.Process().memory_info().rss / 1024 / 1024
                if mem_usage > 1000:  # 1GB
                    print(f"High memory usage: {mem_usage:.1f}MB")
                    gc.collect()
```

## Files Affected
- `src/renderer.py`, `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, memory, performance''',
        'labels': ['bug', 'memory', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Add Missing GPU Acceleration Support',
        'body': '''## Bug Description
No GPU acceleration. All processing is CPU-bound, limiting performance.

## Current Behavior
All operations use CPU:
```python
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
results = self.holistic.process(rgb)
```

## Expected Behavior
- Add CUDA support for OpenCV operations
- Implement GPU-accelerated MediaPipe
- Add GPU memory management
- Implement CPU fallback for unsupported GPUs
- Add GPU usage monitoring

## Proposed Implementation
```python
def __init__(self, use_gpu=True):
    # ... existing code
    
    if use_gpu:
        try:
            # Try to use CUDA for MediaPipe
            self.holistic = mp_h.Holistic(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                model_complexity=2,
                enable_gpu=True  # If supported
            )
            print("GPU acceleration enabled")
        except:
            print("GPU not available, falling back to CPU")
            self.holistic = mp_h.Holistic(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                model_complexity=2
            )
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, performance, gpu''',
        'labels': ['bug', 'performance', 'gpu'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Thread Safety',
        'body': '''## Bug Description
No thread safety for shared resources. Potential race conditions in multi-threaded scenarios.

## Current Behavior
No thread safety mechanisms:
```python
self.canvas = np.zeros((H, W, 3), dtype=np.float32)
self.n = j  # Shared state without locks
```

## Expected Behavior
- Add thread locks for shared resources
- Implement thread-safe particle updates
- Add thread-safe canvas operations
- Implement thread pool for parallel processing
- Add thread safety documentation

## Proposed Implementation
```python
import threading

class ParticleEngine:
    def __init__(self, W, H):
        self.W = W
        self.H = H
        self.lock = threading.Lock()
        # ... existing code
    
    def burst(self, cx, cy, dx, dy, color, speed):
        with self.lock:
            # ... existing burst code
    
    def update(self):
        with self.lock:
            # ... existing update code
    
    def render_to(self, canvas: np.ndarray):
        with self.lock:
            # ... existing render code
```

## Files Affected
- `src/particle_engine.py`, `src/renderer.py`

## Priority
Low

## Labels
bug, threading, reliability''',
        'labels': ['bug', 'threading', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Input Validation',
        'body': '''## Bug Description
No input validation for configuration parameters. Invalid values can cause crashes.

## Current Behavior
No validation of parameters:
```python
def __init__(self, window=6):
    self._w = window  # No validation
```

## Expected Behavior
- Add parameter validation
- Implement range checking
- Add type checking
- Implement default value fallback
- Add validation error messages

## Proposed Implementation
```python
class Smoother:
    def __init__(self, window=6):
        if not isinstance(window, int) or window < 1:
            raise ValueError(f"Window must be positive integer, got {window}")
        if window > 20:
            print(f"Warning: Large window size ({window}) may cause lag")
        
        self._h: dict[int, deque] = {}
        self._w = window

class ParticleEngine:
    def __init__(self, W, H, max_sparks=60000):
        if not isinstance(max_sparks, int) or max_sparks < 1:
            raise ValueError(f"max_sparks must be positive integer, got {max_sparks}")
        if max_sparks > 100000:
            print(f"Warning: Large max_sparks ({max_sparks}) may cause performance issues")
        
        self.W = W
        self.H = H
        self.max_sparks = max_sparks
```

## Files Affected
- `src/particle_engine.py`, `src/renderer.py`, `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, validation, reliability''',
        'labels': ['bug', 'validation', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Logging System',
        'body': '''## Bug Description
No logging system. Difficult to debug issues and track application state.

## Current Behavior
Only print statements:
```python
print("═══════════════════════════════════════")
print("  KineticGhost.ai  |  Cinematic Mode  ")
```

## Expected Behavior
- Implement proper logging system
- Add log levels (DEBUG, INFO, WARNING, ERROR)
- Add log file output
- Implement log rotation
- Add performance logging

## Proposed Implementation
```python
import logging

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('kinetic_ghost.log'),
            logging.StreamHandler()
        ]
    )

class KineticGhostApp:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing KineticGhost")
        # ... existing code
    
    def run(self):
        self.logger.info("Starting main loop")
        while self.cap.isOpened():
            # ... existing code
            self.logger.debug(f"Processing frame, particles: {self.engine.n}")
```

## Files Affected
- `src/kinetic_ghost.py`, `main.py`

## Priority
Medium

## Labels
bug, logging, debugging''',
        'labels': ['bug', 'logging', 'debugging'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Command Line Arguments',
        'body': '''## Bug Description
No command line argument support. All configuration is hardcoded.

## Current Behavior
No argument parsing:
```python
if __name__ == "__main__":
    try:
        app = KineticGhostApp()
        app.run()
```

## Expected Behavior
- Add argparse for command line arguments
- Implement help documentation
- Add argument validation
- Implement config file support
- Add argument aliases

## Proposed Implementation
```python
import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description='KineticGhost - Real-time generative motion art',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index to use')
    parser.add_argument('--resolution', type=str, default='auto',
                       choices=['auto', '720p', '1080p', '4K'],
                       help='Output resolution')
    parser.add_argument('--model-complexity', type=int, default=2,
                       choices=[0, 1, 2],
                       help='MediaPipe model complexity (0=Lite, 1=Full, 2=High)')
    parser.add_argument('--max-particles', type=int, default=60000,
                       help='Maximum number of particles')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    try:
        app = KineticGhostApp(args)
        app.run()
    except Exception as e:
        print(f"Error starting KineticGhost: {e}")
```

## Files Affected
- `main.py`, `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, cli, feature''',
        'labels': ['bug', 'cli', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Configuration File Support',
        'body': '''## Bug Description
No configuration file support. All settings must be changed in code.

## Current Behavior
No config file loading:
```python
def __init__(self):
    self.cap = cv2.VideoCapture(0)
    # All settings hardcoded
```

## Expected Behavior
- Add JSON/YAML configuration file support
- Implement config file validation
- Add default configuration
- Implement config file hot-reload
- Add config file generation

## Proposed Implementation
```python
import json
from pathlib import Path

DEFAULT_CONFIG = {
    "camera": 0,
    "resolution": "auto",
    "model_complexity": 2,
    "max_particles": 60000,
    "trail_length": 45,
    "bloom_intensity": 0.35,
    "canvas_decay": 0.80,
    "smoothing_window": 6
}

def load_config(config_path="config.json"):
    if Path(config_path).exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        # Merge with defaults
        return {**DEFAULT_CONFIG, **config}
    return DEFAULT_CONFIG

class KineticGhostApp:
    def __init__(self, config):
        self.config = config
        self.cap = cv2.VideoCapture(config["camera"])
        # ... use config values
```

## Files Affected
- `src/kinetic_ghost.py`, `main.py`

## Priority
Medium

## Labels
bug, configuration, feature''',
        'labels': ['bug', 'configuration', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Preset System',
        'body': '''## Bug Description
No preset system for different visual styles. Users must manually configure all parameters.

## Current Behavior
No presets available:
```python
# All parameters must be set individually
```

## Expected Behavior
- Add visual style presets (cinematic, minimal, explosive, ethereal)
- Implement preset loading/saving
- Add preset switching with keyboard
- Implement preset sharing
- Add preset validation

## Proposed Implementation
```python
PRESETS = {
    'cinematic': {
        'trail_length': 45,
        'bloom_intensity': 0.35,
        'canvas_decay': 0.80,
        'stardust_density': 90,
        'particle_life': (30, 75)
    },
    'minimal': {
        'trail_length': 20,
        'bloom_intensity': 0.20,
        'canvas_decay': 0.90,
        'stardust_density': 50,
        'particle_life': (20, 40)
    },
    'explosive': {
        'trail_length': 60,
        'bloom_intensity': 0.50,
        'canvas_decay': 0.70,
        'stardust_density': 120,
        'particle_life': (40, 100)
    }
}

def load_preset(preset_name):
    return PRESETS.get(preset_name, PRESETS['cinematic'])
```

## Files Affected
- `src/kinetic_ghost.py`, `src/renderer.py`, `src/particle_engine.py`

## Priority
Low

## Labels
bug, presets, feature''',
        'labels': ['bug', 'presets', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Keyboard Shortcut Documentation',
        'body': '''## Bug Description
No on-screen keyboard shortcut documentation. Users must read code to discover controls.

## Current Behavior
No on-screen help:
```python
print("  b = toggle bg    |  q = quit        ")
```

## Expected Behavior
- Add on-screen keyboard shortcut overlay
- Implement help toggle with 'h' key
- Add shortcut categories
- Implement shortcut customization
- Add shortcut hints

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.show_help = False
        self.shortcuts = {
            'q': 'Quit',
            'b': 'Toggle background',
            'h': 'Toggle help',
            'f': 'Toggle fullscreen',
            '1-4': 'Switch presets'
        }
    
    def _draw_help(self, display):
        if not self.show_help:
            return
        
        overlay = display.copy()
        y = 30
        for key, desc in self.shortcuts.items():
            text = f"{key}: {desc}"
            cv2.putText(overlay, text, (20, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 30
        
        cv2.addWeighted(display, 0.7, overlay, 0.3, 0, display)
    
    def run(self):
        # ... existing code
        elif key == ord('h'):
            self.show_help ^= 1
        
        self._draw_help(display)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, ui, documentation''',
        'labels': ['bug', 'ui', 'documentation'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Status Display',
        'body': '''## Bug Description
No status display showing current settings and performance metrics.

## Current Behavior
No status information on screen:
```python
cv2.imshow('KineticGhost', display)
```

## Expected Behavior
- Add on-screen status display
- Show current preset name
- Display performance metrics
- Show particle count
- Display current settings

## Proposed Implementation
```python
def _draw_status(self, display):
    status_text = [
        f"FPS: {self.fps:.1f}",
        f"Particles: {self.engine.n}",
        f"Preset: {self.current_preset}",
        f"Resolution: {self.W}x{self.H}"
    ]
    
    y = 30
    for text in status_text:
        cv2.putText(display, text, (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 20
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, ui, monitoring''',
        'labels': ['bug', 'ui', 'monitoring'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Screenshot Functionality',
        'body': '''## Bug Description
No screenshot functionality. Users cannot save artistic creations.

## Current Behavior
No screenshot capture:
```python
# No way to save current frame
```

## Expected Behavior
- Add screenshot capture with 's' key
- Implement automatic screenshot naming
- Add screenshot format selection
- Implement screenshot directory
- Add screenshot quality settings

## Proposed Implementation
```python
import os
from datetime import datetime

class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.screenshot_dir = "screenshots"
        os.makedirs(self.screenshot_dir, exist_ok=True)
    
    def take_screenshot(self, display):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.screenshot_dir}/kinetic_ghost_{timestamp}.png"
        cv2.imwrite(filename, display)
        print(f"Screenshot saved: {filename}")
    
    def run(self):
        # ... existing code
        elif key == ord('s'):
            self.take_screenshot(display)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, feature, export''',
        'labels': ['bug', 'feature', 'export'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Pause/Resume Functionality',
        'body': '''## Bug Description
No pause functionality. Application runs continuously without ability to pause.

## Current Behavior
No pause control:
```python
while self.cap.isOpened():
    # Continuous processing
```

## Expected Behavior
- Add pause with 'p' key
- Implement pause indicator
- Add resume functionality
- Implement pause during screenshot
- Add pause state tracking

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.paused = False
    
    def run(self):
        while self.cap.isOpened():
            if self.paused:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('p'):
                    self.paused ^= 1
                elif key == ord('q'):
                    break
                continue
            
            # ... existing processing
            
            elif key == ord('p'):
                self.paused ^= 1
            
            # Draw pause indicator
            if self.paused:
                cv2.putText(display, "PAUSED", (self.W//2 - 50, self.H//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, ui, feature''',
        'labels': ['bug', 'ui', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Mirror Toggle',
        'body': '''## Bug Description
Mirror effect is always enabled. No way to disable horizontal flip.

## Current Behavior
Mirror is always on:
```python
frame = cv2.flip(frame, 1)
```

## Expected Behavior
- Add mirror toggle with 'm' key
- Implement mirror state tracking
- Add mirror indicator
- Implement mirror preference saving
- Add mirror in config file

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.mirror = True
    
    def run(self):
        while self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                continue
            
            if self.mirror:
                frame = cv2.flip(frame, 1)
            
            # ... existing processing
            
            elif key == ord('m'):
                self.mirror ^= 1
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, ui, feature''',
        'labels': ['bug', 'ui', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Calibration Mode',
        'body': '''## Bug Description
No calibration mode for adjusting pose detection parameters in real-time.

## Current Behavior
No calibration interface:
```python
# Parameters must be changed in code
```

## Expected Behavior
- Add calibration mode with 'c' key
- Implement parameter sliders
- Add real-time parameter adjustment
- Implement calibration save/load
- Add calibration presets

## Proposed Implementation
```python
class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.calibration_mode = False
        self.calibration_params = {
            'visibility_threshold': 0.45,
            'velocity_threshold': 3,
            'smoothing_window': 6
        }
    
    def _draw_calibration_ui(self, display):
        if not self.calibration_mode:
            return
        
        # Draw parameter sliders
        y = 50
        for param, value in self.calibration_params.items():
            text = f"{param}: {value:.2f}"
            cv2.putText(display, text, (20, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 30
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, ui, feature''',
        'labels': ['bug', 'ui', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Edge Case Handling',
        'body': '''## Bug Description
No handling for edge cases like no person detected, partial detection, or rapid movements.

## Current Behavior
No edge case handling:
```python
lm_dict = self._extract_landmarks(results)
self._emit_extremity_bursts(lm_dict)
```

## Expected Behavior
- Add no-person detection handling
- Implement partial detection handling
- Add rapid movement smoothing
- Implement detection confidence monitoring
- Add graceful degradation

## Proposed Implementation
```python
def _extract_landmarks(self, results) -> dict:
    out = {}
    if not results.pose_landmarks:
        # No person detected
        self.no_person_frames += 1
        if self.no_person_frames > 30:
            self.engine.clear()  # Clear particles after 1 second
        return out
    
    self.no_person_frames = 0
    
    visible_count = 0
    for idx, lm in enumerate(results.pose_landmarks.landmark):
        if lm.visibility > self.visibility_threshold:
            visible_count += 1
            # ... existing processing
    
    # Partial detection warning
    if visible_count < 10:
        self.logger.warning(f"Partial detection: only {visible_count} landmarks visible")
    
    return out
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Medium

## Labels
bug, edge-cases, reliability''',
        'labels': ['bug', 'edge-cases', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Performance Profiling',
        'body': '''## Bug Description
No performance profiling. Difficult to identify bottlenecks.

## Current Behavior
No profiling:
```python
# No timing information
```

## Expected Behavior
- Add per-component timing
- Implement bottleneck identification
- Add performance report generation
- Implement profiling toggle
- Add performance optimization suggestions

## Proposed Implementation
```python
import time
from collections import defaultdict

class KineticGhostApp:
    def __init__(self):
        # ... existing code
        self.timings = defaultdict(list)
        self.profile = False
    
    def run(self):
        while self.cap.isOpened():
            frame_start = time.time()
            
            # Time each component
            mp_start = time.time()
            results = self.holistic.process(rgb)
            self.timings['mediapipe'].append(time.time() - mp_start)
            
            physics_start = time.time()
            self.engine.update()
            self.timings['physics'].append(time.time() - physics_start)
            
            render_start = time.time()
            display = self.renderer.frame(lm_dict, self.engine, bg_frame=bg)
            self.timings['render'].append(time.time() - render_start)
            
            frame_time = time.time() - frame_start
            self.timings['total'].append(frame_time)
```

## Files Affected
- `src/kinetic_ghost.py`

## Priority
Low

## Labels
bug, profiling, performance''',
        'labels': ['bug', 'profiling', 'performance'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Cross-Platform Compatibility',
        'body': '''## Bug Description
No cross-platform compatibility. May have issues on different operating systems.

## Current Behavior
No platform-specific handling:
```python
# Assumes Windows/Linux behavior
```

## Expected Behavior
- Add platform detection
- Implement platform-specific paths
- Add platform-specific key bindings
- Implement platform-specific camera handling
- Add cross-platform testing

## Proposed Implementation
```python
import platform
import os

class KineticGhostApp:
    def __init__(self):
        self.platform = platform.system()
        # ... existing code
        
        # Platform-specific configurations
        if self.platform == 'Windows':
            self.key_delay = 1
        elif self.platform == 'Darwin':  # macOS
            self.key_delay = 1
        else:  # Linux
            self.key_delay = 1
    
    def get_config_path(self):
        if self.platform == 'Windows':
            return os.path.expandvars('%APPDATA%')
        elif self.platform == 'Darwin':
            return os.path.expanduser('~/Library/Application Support')
        else:
            return os.path.expanduser('~/.config')
```

## Files Affected
- `src/kinetic_ghost.py`, `main.py`

## Priority
Low

## Labels
bug, cross-platform, compatibility''',
        'labels': ['bug', 'cross-platform', 'compatibility'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Unit Tests',
        'body': '''## Bug Description
No unit tests. Code changes can introduce regressions.

## Current Behavior
No test files:
```python
# No tests directory
```

## Expected Behavior
- Add pytest configuration
- Write unit tests for particle engine
- Add tests for renderer
- Implement integration tests
- Add test coverage reporting

## Proposed Implementation
```python
# tests/test_particle_engine.py
import pytest
import numpy as np
from src.particle_engine import ParticleEngine

def test_particle_burst():
    engine = ParticleEngine(1280, 720)
    initial_count = engine.n
    engine.burst(640, 360, 10, 10, [255, 255, 255], 5.0)
    assert engine.n > initial_count

def test_particle_update():
    engine = ParticleEngine(1280, 720)
    engine.burst(640, 360, 10, 10, [255, 255, 255], 5.0)
    initial_pos = engine.pos[0].copy()
    engine.update()
    assert not np.array_equal(engine.pos[0], initial_pos)
```

## Files Affected
- `tests/` directory (new)

## Priority
Medium

## Labels
bug, testing, quality''',
        'labels': ['bug', 'testing', 'quality'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Documentation',
        'body': '''## Bug Description
Limited documentation. Code lacks comprehensive docstrings and usage examples.

## Current Behavior
Basic docstrings only:
```python
"""
kinetic_ghost.py  — Pose pipeline + main loop
"""
```

## Expected Behavior
- Add comprehensive docstrings
- Implement usage examples
- Add API documentation
- Create architecture diagrams
- Add troubleshooting guide

## Proposed Implementation
```python
class KineticGhostApp:
    """
    Main application class for KineticGhost real-time generative motion art.
    
    This class integrates MediaPipe pose estimation with a custom particle physics
    engine to create dynamic visual effects based on human movement.
    
    Attributes:
        cap (cv2.VideoCapture): Webcam capture object
        W (int): Frame width
        H (int): Frame height
        smoother (Smoother): Moving average filter for landmark smoothing
        engine (ParticleEngine): Physics-based particle system
        renderer (Renderer): Multi-layer rendering system
        holistic (mp.solutions.holistic): MediaPipe pose estimation
    
    Example:
        >>> app = KineticGhostApp()
        >>> app.run()
    """
    
    def __init__(self, camera_index=0, resolution='auto'):
        """
        Initialize the KineticGhost application.
        
        Args:
            camera_index (int): Webcam camera index (default: 0)
            resolution (str): Output resolution - 'auto', '720p', '1080p', '4K'
        
        Raises:
            RuntimeError: If webcam cannot be opened
        """
```

## Files Affected
- `src/kinetic_ghost.py`, `src/particle_engine.py`, `src/renderer.py`, `README.md`

## Priority
Medium

## Labels
bug, documentation, quality''',
        'labels': ['bug', 'documentation', 'quality'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Installation Script',
        'body': '''## Bug Description
No installation script. Users must manually install dependencies.

## Current Behavior
Manual installation:
```bash
pip install -r requirements.txt
```

## Expected Behavior
- Add installation script
- Implement dependency checking
- Add virtual environment setup
- Implement platform-specific installation
- Add installation verification

## Proposed Implementation
```python
# install.py
import subprocess
import sys

def install_dependencies():
    """Install required dependencies with error handling."""
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        sys.exit(1)

def check_camera():
    """Check if camera is available."""
    import cv2
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("Camera detected successfully!")
        cap.release()
    else:
        print("Warning: No camera detected")

if __name__ == '__main__':
    print("Installing KineticGhost...")
    install_dependencies()
    check_camera()
    print("Installation complete!")
```

## Files Affected
- `install.py` (new)

## Priority
Low

## Labels
bug, installation, feature''',
        'labels': ['bug', 'installation', 'feature'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Requirements Version Pinning',
        'body': '''## Bug Description
Requirements are not version-pinned. May cause compatibility issues.

## Current Behavior
No version pinning:
```python
opencv-python==4.9.0.80
mediapipe==0.10.11
numpy==1.26.4
```

## Expected Behavior
- Add version pinning for stability
- Implement dependency ranges
- Add compatibility matrix
- Implement dependency resolution
- Add version update notifications

## Proposed Implementation
```python
# requirements.txt with version ranges
opencv-python>=4.8.0,<5.0.0
mediapipe>=0.10.0,<0.11.0
numpy>=1.24.0,<2.0.0
```

## Files Affected
- `requirements.txt`

## Priority
Medium

## Labels
bug, dependencies, reliability''',
        'labels': ['bug', 'dependencies', 'reliability'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Docker Support',
        'body': '''## Bug Description
No Docker support. Difficult to deploy in containerized environments.

## Current Behavior
No Docker configuration:
```python
# No Dockerfile or docker-compose.yml
```

## Expected Behavior
- Add Dockerfile for containerization
- Implement docker-compose for easy deployment
- Add GPU support in Docker
- Implement volume mounting
- Add Docker documentation

## Proposed Implementation
```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    libopencv-dev \\
    python3-opencv \\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Run application
CMD ["python", "main.py"]
```

## Files Affected
- `Dockerfile` (new), `docker-compose.yml` (new)

## Priority
Low

## Labels
bug, deployment, docker''',
        'labels': ['bug', 'deployment', 'docker'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing CI/CD Pipeline',
        'body': '''## Bug Description
No CI/CD pipeline. No automated testing or deployment.

## Current Behavior
No CI/CD configuration:
```python
# No GitHub Actions or other CI
```

## Expected Behavior
- Add GitHub Actions workflow
- Implement automated testing
- Add automated deployment
- Implement code quality checks
- Add release automation

## Proposed Implementation
```yaml
# .github/workflows/ci.yml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest
      - name: Run tests
        run: pytest
```

## Files Affected
- `.github/workflows/ci.yml` (new)

## Priority
Low

## Labels
bug, ci-cd, automation''',
        'labels': ['bug', 'ci-cd', 'automation'],
        'state': 'open'
    },
    {
        'title': 'Add Missing License File',
        'body': '''## Bug Description
No license file. Unclear licensing terms for users and contributors.

## Current Behavior
No license:
```python
# No LICENSE file
```

## Expected Behavior
- Add MIT license file
- Implement license headers in code
- Add license documentation
- Implement contributor license agreement
- Add license compliance check

## Proposed Implementation
```markdown
# LICENSE

MIT License

Copyright (c) 2024 Mohid Abbas

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
```

## Files Affected
- `LICENSE` (new)

## Priority
Medium

## Labels
bug, legal, documentation''',
        'labels': ['bug', 'legal', 'documentation'],
        'state': 'open'
    },
    {
        'title': 'Fix Missing Contributing Guidelines',
        'body': '''## Bug Description
No contributing guidelines. Difficult for new contributors to participate.

## Current Behavior
No contributing guide:
```python
# No CONTRIBUTING.md
```

## Expected Behavior
- Add CONTRIBUTING.md file
- Implement contribution guidelines
- Add code of conduct
- Implement pull request template
- Add issue templates

## Proposed Implementation
```markdown
# Contributing to KineticGhost

## How to Contribute

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Development Setup

```bash
git clone https://github.com/Mohid-Abbas/RealTime-Kinetic-GenArt.git
cd RealTime-Kinetic-GenArt
pip install -r requirements.txt
python main.py
```

## Code Style

- Follow PEP 8
- Add docstrings to new functions
- Write tests for new features
```

## Files Affected
- `CONTRIBUTING.md` (new)

## Priority
Low

## Labels
bug, documentation, community''',
        'labels': ['bug', 'documentation', 'community'],
        'state': 'open'
    },
    {
        'title': 'Add Missing Changelog',
        'body': '''## Bug Description
No changelog. Difficult to track changes between versions.

## Current Behavior
No changelog:
```python
# No CHANGELOG.md
```

## Expected Behavior
- Add CHANGELOG.md file
- Implement version tracking
- Add release notes
- Implement automated changelog generation
- Add migration guides

## Proposed Implementation
```markdown
# Changelog

## [Unreleased]

### Added
- Audio-reactive visuals
- Multi-person tracking

### Fixed
- Webcam error handling
- Memory leak prevention

### Changed
- Improved particle performance
- Updated MediaPipe version
```

## Files Affected
- `CHANGELOG.md` (new)

## Priority
Low

## Labels
bug, documentation, release''',
        'labels': ['bug', 'documentation', 'release'],
        'state': 'open'
    }
]

# ──────────────────────────────────────────────────────────────────────────
# Network Check Functions
# ──────────────────────────────────────────────────────────────────────────

def check_network_connection():
    """Check if network connection is available"""
    try:
        # Try to connect to GitHub
        response = requests.get('https://api.github.com', timeout=5)
        return response.status_code == 200
    except:
        return False

def wait_for_network():
    """Wait for network connection to be restored"""
    print(f"🌐 Network connection lost. Waiting for connection to be restored...")
    print(f"   Checking every {NETWORK_CHECK_INTERVAL} seconds...")
    
    while not check_network_connection():
        time.sleep(NETWORK_CHECK_INTERVAL)
    
    print(f"✅ Network connection restored! Resuming...")

# ──────────────────────────────────────────────────────────────────────────
# Progress Management Functions
# ──────────────────────────────────────────────────────────────────────────

def save_progress(completed_indices, current_index):
    """Save progress to file for resuming after interruption"""
    progress = {
        'completed_indices': completed_indices,
        'current_index': current_index,
        'timestamp': datetime.now().isoformat()
    }
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)

def load_progress():
    """Load progress from file if it exists"""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error loading progress file: {e}")
            return None
    return None

def clear_progress():
    """Clear progress file after successful completion"""
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

def create_labels(repo):
    """Create all required labels in the repository (optional - continues if fails)"""
    print("🏷️  Creating labels (optional - will continue if this fails)...")
    
    labels = {
        'completed': ('0E8A16', 'Completed features'),
        'open': ('B60205', 'Open issues'),
        'bug': ('D73A4A', 'Bug reports'),
        'feature': ('0075CA', 'New features'),
        'security': ('D73A4A', 'Security issues'),
        'enhancement': ('0075CA', 'Enhancements'),
        'authentication': ('5319E7', 'Authentication related'),
        'caching': ('D4A517', 'Caching features'),
        'performance': ('D4A517', 'Performance issues'),
        'integration': ('0075CA', 'Third-party integrations'),
        'automation': ('6E7781', 'Automation'),
        'frontend': ('5319E7', 'Frontend related'),
        'ux': ('0E8A16', 'User experience'),
        'error-handling': ('D4A517', 'Error handling'),
        'reliability': ('D4A517', 'Reliability features'),
        'validation': ('FBF403', 'Input validation'),
        'logging': ('FBF403', 'Logging related'),
        'monitoring': ('D4A517', 'Monitoring features'),
        'crud': ('0075CA', 'CRUD operations'),
        'database': ('5319E7', 'Database related'),
        'infrastructure': ('6E7781', 'Infrastructure'),
        'configuration': ('6E7781', 'Configuration'),
        'documentation': ('6E7781', 'Documentation'),
        'legal': ('6E7781', 'Legal'),
        'dependencies': ('FBF403', 'Dependency issues'),
        'api': ('0075CA', 'API endpoints'),
        'quality': ('FBF403', 'Quality assurance'),
    }
    
    created_count = 0
    permission_error = False
    
    for name, (color, description) in labels.items():
        try:
            repo.create_label(name, color, description)
            print(f"  ✓ Created label: {name}")
            created_count += 1
        except Exception as e:
            error_str = str(e).lower()
            if 'already exists' in error_str:
                print(f"  ⊙ Label already exists: {name}")
                created_count += 1
            elif '403' in error_str or 'forbidden' in error_str or 'permission' in error_str:
                permission_error = True
                print(f"  ✗ Permission denied for label: {name}")
            else:
                print(f"  ✗ Error creating label {name}: {e}")
    
    if permission_error:
        print(f"\n⚠️  Label creation failed due to permissions.")
        print(f"   This is usually because your GitHub token lacks 'repo' scope.")
        print(f"   Issues will still be created without custom labels.")
        print(f"   To fix this: Generate a new token with 'repo' scope at:")
        print(f"   https://github.com/settings/tokens\n")
    else:
        print(f"🏷️  Created {created_count} labels\n")

def create_issues_with_delay(repo):
    """Create issues one by one with random delays with resume capability and network waiting"""
    # Check for existing progress
    progress = load_progress()
    completed_indices = []
    start_index = 0
    
    if progress:
        completed_indices = progress.get('completed_indices', [])
        start_index = progress.get('current_index', 0)
        print(f"📋 Found saved progress. Resuming from issue {start_index + 1}")
        print(f"   Already completed: {len(completed_indices)} issues\n")
    else:
        print(f"🚀 Starting fresh issue creation process...")
    
    print(f"📊 Total issues to create: {len(ISSUES_DATA)}")
    print(f"⏱️  Random delay between issues: {MIN_DELAY/60}-{MAX_DELAY/60} minutes")
    print(f"🌐 Network check interval: {NETWORK_CHECK_INTERVAL} seconds\n")
    
    success_count = len(completed_indices)
    error_count = 0
    
    for idx, issue_data in enumerate(ISSUES_DATA):
        # Skip already completed issues
        if idx in completed_indices:
            continue
        
        # Check network connection before creating issue
        if not check_network_connection():
            wait_for_network()
            
        try:
            print(f"[{idx + 1}/{len(ISSUES_DATA)}] Creating issue: {issue_data['title']}")
            
            # Create the issue
            issue = repo.create_issue(
                title=issue_data['title'],
                body=issue_data['body'],
                labels=issue_data['labels']
            )
            
            # Close the issue if it's marked as completed
            if issue_data.get('state') == 'closed':
                issue.edit(state='closed')
                print(f"  ✓ Issue created and closed: #{issue.number}")
            else:
                print(f"  ✓ Issue created: #{issue.number}")
            
            success_count += 1
            completed_indices.append(idx)
            
            # Save progress after each successful creation
            save_progress(completed_indices, idx)
            
            # Add random delay between issues (except for the last one)
            if idx < len(ISSUES_DATA) - 1:
                delay = random.uniform(MIN_DELAY, MAX_DELAY)
                delay_minutes = delay / 60
                print(f"  ⏳ Waiting {delay_minutes:.1f} minutes before next issue...")
                time.sleep(delay)
            
        except Exception as e:
            print(f"  ✗ Error creating issue: {e}")
            print(f"  💡 Progress saved. You can resume by running the script again.")
            error_count += 1
            
            # Check if it's a network error
            error_str = str(e).lower()
            if 'network' in error_str or 'connection' in error_str or 'timeout' in error_str:
                print(f"  ⚠️  Network error detected. Waiting for connection to be restored...")
                wait_for_network()
                # Retry the same issue after network is restored
                continue
            
            # Still add delay even on error to avoid rate limiting
            if idx < len(ISSUES_DATA) - 1:
                delay = random.uniform(MIN_DELAY, MAX_DELAY)
                time.sleep(delay)
    
    # Clear progress file if all issues completed successfully
    if success_count == len(ISSUES_DATA):
        clear_progress()
        print(f"🧹 Cleared progress file (all issues completed)")
    
    print(f"\n{'='*60}")
    print(f"✅ Issue creation completed!")
    print(f"📊 Summary:")
    print(f"  - Successfully created: {success_count}")
    print(f"  - Failed: {error_count}")
    print(f"  - Remaining: {len(ISSUES_DATA) - success_count}")
    if success_count < len(ISSUES_DATA):
        print(f"  💡 Run the script again to resume from where you left off")
    print(f"{'='*60}")

def main():
    """Main function to execute the issue creation process"""
    print("="*60)
    print("🔧 GitHub Issue Creator")
    print("="*60)
    print()
    
    # Validate GitHub token
    if not GITHUB_TOKEN:
        print("❌ Error: GITHUB_TOKEN environment variable not set")
        print("Please set it using: export GITHUB_TOKEN=your_token_here")
        return
    
    # Validate repository name
    if 'YOUR_USERNAME' in REPO_NAME:
        print("❌ Error: Please update REPO_NAME with your actual GitHub username")
        print("Current value:", REPO_NAME)
        return
    
    try:
        # Initialize GitHub client
        print("🔐 Connecting to GitHub...")
        g = Github(GITHUB_TOKEN)
        
        # Test authentication
        user = g.get_user()
        print(f"👤 Authenticated as: {user.login}")
        
        # Get repository
        print(f"📂 Accessing repository: {REPO_NAME}")
        repo = g.get_repo(REPO_NAME)
        print(f"✅ Repository found: {repo.name}")
        print()
        
        # Create labels first
        create_labels(repo)
        
        # Create issues with delays
        create_issues_with_delay(repo)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please check your GitHub token and repository name")

if __name__ == "__main__":
    main()
