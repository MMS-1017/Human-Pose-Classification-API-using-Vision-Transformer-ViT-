# 🧠 Human Pose Classification API (ViT)

A deep learning REST API that classifies human poses in images using a fine-tuned **Vision Transformer (ViT)** model. The model is served through **FastAPI**, packaged with **Docker** + **Nginx**, and backed by **AWS S3** for model storage and image hosting. A **Streamlit** app is included as a simple client UI.

---

## 🚀 Overview

The API accepts one or more image URLs and returns the predicted pose label and confidence score for each image. Images can come from any publicly reachable URL, or be uploaded locally through the Streamlit UI (which uploads them to S3 and passes back a presigned URL).

Typical use cases:

- Fitness tracking 🏋️
- Surveillance systems 🎥
- Healthcare posture analysis 🧍
- Human-computer interaction 🤖

---

## 🧩 Tech Stack

- **Deep Learning**: PyTorch, Hugging Face Transformers (ViT image classification pipeline)
- **Backend**: FastAPI + Uvicorn
- **Client UI**: Streamlit
- **Storage**: AWS S3 (model artifacts + uploaded images, via `boto3`)
- **Deployment**: Docker, Docker Compose, Nginx reverse proxy
- **Data Validation**: Pydantic

---

## 🏗️ Architecture

```
Streamlit UI ──┐
                ├──▶ Nginx (:80) ──▶ FastAPI app (:5000) ──▶ ViT pipeline ──▶ Prediction
Client / curl ──┘                         │
                                           ▼
                                     AWS S3 (model download,
                                     image upload/presigned URL)
```

- On startup, `app.py` downloads the fine-tuned model `vit-human-pose-classification/` from the S3 bucket `mlops-mms` into `ml-models/` (skipped if already present locally) and loads it into a Hugging Face `image-classification` pipeline.
- `scripts/s3.py` also provides `upload_image_to_s3`, used by the Streamlit app to upload a locally chosen image and get back a presigned S3 URL that the API can fetch.

---

## 📁 Project Structure

```
.
├── app.py                # FastAPI app + model loading + /api/v1/pose_classifier endpoint
├── streamlit_app.py       # Streamlit client UI
├── scripts/
│   ├── data_model.py      # Pydantic request/response schemas
│   └── s3.py               # S3 model download + image upload helpers
├── requirements.txt
├── Dockerfile              # Builds the FastAPI app image
├── Dockerfile.nginx        # Builds the Nginx reverse-proxy image
├── nginx.conf               # Proxies :80 -> app:5000
├── docker-compose.yml       # Runs app + nginx together
├── images/                  # Sample images
└── API_testing.ipynb        # Example notebook for exercising the API
```

---

## ✅ Prerequisites

- Python 3.9–3.11
- An AWS account with:
  - An S3 bucket named `mlops-mms` (or update `bucket_name` in `scripts/s3.py`)
  - The fine-tuned model artifacts uploaded under `ml-models/vit-human-pose-classification/` in that bucket
  - AWS credentials available locally (e.g. `~/.aws/credentials`, or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` env vars) with `s3:GetObject`, `s3:ListBucket`, and `s3:PutObject` permissions
- (Optional but recommended) a CUDA-capable GPU for faster inference — the app automatically falls back to CPU if none is available

---

## 📦 Installation

### 1. Clone the repo
```bash
git clone https://github.com/MMS-1017/Human-Pose-Classification-API-using-Vision-Transformer-ViT-.git
cd Human-Pose-Classification-API-using-Vision-Transformer-ViT-
```

### 2. Create an environment
```bash
conda create -n pose-api python=3.10
conda activate pose-api
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure AWS credentials
```bash
aws configure
```
or set environment variables:
```bash
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret
export AWS_DEFAULT_REGION=your_region
```

---

## ▶️ Running the API locally

```bash
python app.py
```
or
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

On first run, the app downloads the model from S3 into `ml-models/` — this can take a while depending on model size and connection speed.

The API will be available at:
```
http://127.0.0.1:8000
```

Interactive Swagger docs:
```
http://127.0.0.1:8000/docs
```

---

## 🖥️ Running the Streamlit client

In a separate terminal (with the API already running):

```bash
python -m streamlit run streamlit_app.py
```

This opens a browser UI where you can either paste an image URL or upload a local image (which gets uploaded to S3 and classified via the API). By default it talks to the API at `http://127.0.0.1:8000/api/v1/`; edit `API_URL` in `streamlit_app.py` if your API runs elsewhere.

---

## 🐳 Docker Setup

Build and run just the API container:
```bash
docker build -t pose-api .
docker run -p 8000:5000 -v $(pwd)/.aws:/root/.aws:ro pose-api
```

Or run the full stack (FastAPI app + Nginx reverse proxy) with Docker Compose:
```bash
docker compose up --build
```

This starts:
- `app`: the FastAPI service (internal port 5000)
- `nginx`: reverse proxy exposing the app on `http://localhost`

The compose file mounts `./.aws` into the app container read-only so it can authenticate with AWS — make sure `./.aws/credentials` (and optionally `./.aws/config`) exist locally before starting.

---

## 📡 API Reference

### `GET /`
Health check.

**Response**
```json
"Hello, I am Up"
```

### `POST /api/v1/pose_classifier`

**Request body**
```json
{
  "url": ["https://example.com/pose-image.jpg"],
  "user_id": "user@example.com"
}
```
- `url`: list of one or more publicly accessible image URLs
- `user_id`: a valid email address (used for request tracking/validation)

**Response**
```json
{
  "model_name": "vit-human-pose-classification",
  "url": ["https://example.com/pose-image.jpg"],
  "labels": ["sitting"],
  "scores": [0.97],
  "prediction_time": 182
}
```
- `prediction_time` is in milliseconds.

**Example with `curl`**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/pose_classifier \
  -H "Content-Type: application/json" \
  -d '{"url": ["https://example.com/pose.jpg"], "user_id": "user@example.com"}'
```

See `API_testing.ipynb` for a runnable end-to-end example, including uploading a local image to S3 first.

---

## 🧠 Model Details

- Architecture: Vision Transformer (ViT), base checkpoint `google/vit-base-patch16-224-in21k`
- Framework: PyTorch via Hugging Face `transformers`
- Fine-tuned on a human pose classification dataset and stored in S3 as `vit-human-pose-classification/`
- Served through a Hugging Face `image-classification` pipeline, device-aware (GPU if available, otherwise CPU)

---

## 📊 Future Improvements

- Add real-time video pose classification 🎥
- Integrate CI/CD pipeline
- Model optimization (quantization / pruning)
- Add authentication & rate limiting

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

---

## 👨‍💻 Author

**Mohamed Mohsen**
AI Engineer
