# 🧠 Human Pose Classification API (ViT)

A production-ready deep learning API for **human pose classification** built using **Vision Transformers (ViT)** and deployed with a scalable backend using **FastAPI**, **Docker**, and **AWS**.

---

## 🚀 Overview

This project provides a robust pipeline to classify human poses from images using state-of-the-art transformer-based architectures. The system supports both **image URLs** and **local file uploads**, making it flexible for real-world applications like:

- Fitness tracking 🏋️  
- Surveillance systems 🎥  
- Healthcare posture analysis 🧍  
- Human-computer interaction 🤖  

---

## 🧩 Tech Stack

- **Deep Learning**: PyTorch, Hugging Face Transformers (ViT)
- **Backend**: FastAPI
- **Deployment**: Docker, Nginx, AWS
- **Data Validation**: Pydantic
- **Inference**: REST API

---

## 🏗️ Architecture

```
Client → FastAPI → Preprocessing → ViT Model → Prediction → Response
```

---

## ⚙️ Features

- ✅ Vision Transformer (ViT) for high-accuracy classification  
- ✅ RESTful API with FastAPI  
- ✅ Supports both image URLs & uploads  
- ✅ Dockerized for portability  
- ✅ Scalable deployment using AWS + Nginx  
- ✅ Input validation with Pydantic  
- ✅ Clean and modular code structure  

---

## 📦 Installation

### 1. Clone the repo
```bash
git clone https://github.com/your-username/human-pose-api.git
cd human-pose-api
```

### 2. Create environment
```bash
conda create -n pose-api python=3.10
conda activate pose-api
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Running the API

```bash
uvicorn app.main:app --reload
```

API will be available at:
```
http://127.0.0.1:8000
```

Swagger Docs:
```
http://127.0.0.1:8000/docs
```

---

## 🐳 Docker Setup

```bash
docker build -t pose-api .
docker run -p 8000:8000 pose-api
```

---

## 📡 API Endpoints

### 🔹 POST `/predict`

#### Request:
- Image file OR image URL

#### Response:
```json
{
  "pose": "sitting",
  "confidence": 0.97
}
```

---

## 🧠 Model Details

- Model: Vision Transformer (ViT)
- Framework: PyTorch
- Source: Hugging Face Transformers
- Fine-tuned on custom human pose dataset

---

## ☁️ Deployment

- Containerized using Docker  
- Reverse proxy with Nginx  
- Hosted on AWS (EC2 / ECS)  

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

---
