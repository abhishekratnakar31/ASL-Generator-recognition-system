# SignPulse Deployment Guide (Hugging Face Spaces & Local)

This project is configured for **Local Deployment** (`./run_server.sh` or Docker) and **Hugging Face Spaces (Gradio SDK, CPU Basic 16 GB RAM Free)**.

---

## Option 1: Hugging Face Spaces (Free Cloud Deployment — 16 GB RAM)

1. Go to **[huggingface.co/spaces](https://huggingface.co/spaces)** and click **New Space**.
2. Configure the Space:
   - **Space name:** `signpulse-asl`
   - **Select the Space SDK:** **Gradio** $\rightarrow$ **Blank** *(Docker SDK is Paid on HF; Gradio SDK is Free and runs `app.py` which serves your full SignPulse FastAPI + Web UI on port `7860`!)*
   - **Space hardware:** **CPU Basic (Free tier)**
3. Push this repository to your Space's Git remote:
   ```bash
   git add .
   git commit -m "Deploy SignPulse to Hugging Face Spaces"
   git remote add hf https://huggingface.co/spaces/abhishek312004/signpulse-asl
   git push hf main --force
   ```
   *(Use your Hugging Face Access Token with `write` permission when prompted for a password.)*
4. Once the build finishes (~3–5 min), open your live Space URL (`https://abhishek312004-signpulse-asl.hf.space`) and verify `/health` and the **Video Deck** (`624.mp4` $\rightarrow$ `ACCIDENT`).

---

## Option 2: Local Deployment

### A. Direct Python Virtual Environment (Fastest for Development)
```bash
./run_server.sh
```
Open **`http://localhost:8000`** (or **`http://localhost:8000/docs`** for Swagger API).

### B. Local Docker Container
```bash
docker compose up --build -d
```
Verify health:
```bash
curl http://localhost:8000/health
```
Open **`http://localhost:8000`** in your browser.
