# SignPulse Deployment Guide (Instant Public URL & Local)

This project runs your **exact original SignPulse website** (`frontend/index.html` + FastAPI) locally or publicly over HTTPS with zero cloud billing setup.

---

## Option 1: Instant Free Public Website URL (Cloudflare Tunnel)

- **Cost:** `$0` (no credit card, no cloud account needed)
- **Performance:** Uses your Mac's full RAM (~21.7 ms latency, zero OOM glitches)
- **HTTPS:** Enabled automatically (webcam works from any device)

### Setup & Launch
1. **Install `cloudflared` (one-time):**
   ```bash
   brew install cloudflared
   ```
2. **Terminal 1 — Start SignPulse:**
   ```bash
   ./run_server.sh
   ```
3. **Terminal 2 — Expose as a live public HTTPS website:**
   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```
   Copy the generated `https://....trycloudflare.com` URL and open it from any browser, phone, or laptop.

---

## Option 2: Local Deployment

### Direct Python Virtual Environment
```bash
./run_server.sh
```
Open **`http://localhost:8000`** (or **`http://localhost:8000/docs`** for Swagger API).

### Local Docker Container
```bash
docker compose up --build -d
```
Open **`http://localhost:8000`**.
