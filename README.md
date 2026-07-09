# FastAPI AI Wrapper API

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?style=flat&logo=docker)](https://www.docker.com/)

 **Context:** A proof-of-work containerized API demonstrating enterprise-ready backend practices. Built to showcase proficiency with Python, asynchronous programming, Pydantic validation, and Docker containerization.

## Overview

This project is a lightweight, scalable FastAPI wrapper designed to interface with external AI models (e.g., LLMs for text analysis). It currently mocks the AI processing latency and inference, focusing on clean architecture, strong typing, and deployment readiness.

### Key Features
- **Asynchronous Execution:** Built with async/await to handle high concurrency, crucial for slow AI/LLM network calls.
- **Strict Data Validation:** Utilizes Pydantic models to ensure payload integrity and generate strict JSON schemas.
- **Containerized:** Fully reproducible Docker environment ready for AWS/cloud deployment.
- **Self-Documenting:** Automatic interactive API documentation via Swagger UI.

---

## Technology Stack
- **Framework:** FastAPI (Python)
- **Server:** Uvicorn
- **Validation:** Pydantic
- **DevOps:** Docker

---

## Getting Started

### Option 1: Run via Docker

1. **Build the image:**

   docker build -t fastapi-ai-mock .

2. **Run the container:**

   docker run -d -p 8000:8000 --name ai-wrapper-api fastapi-ai-mock

3. **Access the API Documentation:** Open http://localhost:8000/docs in your browser.

### Option 2: Run Locally

1. **Clone and setup virtual environment:**

   git clone <your-repo-url>
   cd fastapi-ai-mock
   python -m venv venv

2. **Activate environment:**
   - Windows: .\venv\Scripts\Activate.ps1
   - Mac/Linux: source venv/bin/activate
3. **Install dependencies and run:**

   pip install -r requirements.txt

   python -m uvicorn main:app --reload


---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/analyze` | Accepts text payload, simulates AI inference, returns sentiment and keywords. |
| `GET`  | `/health` | Liveness probe for container orchestration monitoring. |

### Example Payload (/api/v1/analyze)

{

      "text": "The new enterprise deployment strategy drastically reduced latency.",

      "include_keywords": true
}
