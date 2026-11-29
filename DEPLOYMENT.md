# SignPulse Deployment Guide (Hugging Face Spaces & Local)

This project is configured for **Local Deployment** (`./run_server.sh` or Docker) and **Hugging Face Spaces (Docker SDK, 16 GB RAM Free)**.

---

## Option 1: Hugging Face Spaces (Free Cloud Deployment — 16 GB RAM)

1. Go to **[huggingface.co/spaces](https://huggingface.co/spaces)** and click **Create new Space**.
2. Configure the Space:
   - **Space name:** `signpulse-asl`
   - **SDK:** **Docker** $\rightarrow$ **Blank**
   - **Space hardware:** **CPU basic (2 vCPU · 16 GB RAM · Free)**
3. Push this repository to your Space's Git remote:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-username>/signpulse-asl
   git push hf main
   ```
   *(Use a Hugging Face Access Token with `write` permission when prompted for a password.)*
4. In your Space's **Settings $\rightarrow$ Variables and secrets**, add:
   - **Name:** `PORT`
   - **Value:** `7860`
5. Once the Docker build finishes (~3–5 min), open your live Space URL and verify `/health` and the **Video Deck** (`624.mp4` $\rightarrow$ `ACCIDENT`).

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
