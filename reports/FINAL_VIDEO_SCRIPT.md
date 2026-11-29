# Final Project Video Script — SignPulse: End-to-End ASL Recognition & Generation

**Target Duration:** ~3 to 4 minutes  
**Presenter:** Project Lead / Engineer  
**Focus:** Complete live demonstration of **SignPulse** — Overview & SOTA Leaderboard, **Model** tab (Live Camera Studio with MediaPipe WASM + draggable HUD), **Video Deck** (`624.mp4` $\rightarrow$ `ACCIDENT` across all 100 signs), **Documentation** tab (`GEN 1`–`GEN 5` timeline), FastAPI `/docs` (including Text-to-Sign `/api/v1/generate/sign`), and `52/52` passing tests.

---

## Visual Setup Before Recording
1. Start the FastAPI server (`./run_server.sh` $\rightarrow$ `http://localhost:8000`).
2. Keep `624.mp4` (`ACCIDENT`) ready on your Desktop/Downloads for drag-and-drop in the **Video Deck**.
3. Open `http://localhost:8000` in Chrome (hard refresh with `Cmd+Shift+R`).
4. Optionally open `http://localhost:8000/docs` in a second browser tab if you want to show the Swagger API endpoints (`/api/v1/generate/sign`).
5. Have your IDE terminal ready showing `52 passed` from `./.venv/bin/pytest -q`.

---

## Section-by-Section Script

### 1. Opening, Overview & SOTA Leaderboard (0:00 – 0:55)
**[VISUAL]:** Start on `http://localhost:8000` (**Overview** landing page). Scroll down smoothly to the **SOTA Leaderboard** table (`#benchmarks`) showing **Boosted Pose Transformer (Expanded Dataset)** as `PRODUCTION WINNER`.

> *"Hello everyone, and welcome to the final showcase of **SignPulse**—our end-to-end, signer-independent American Sign Language recognition and generation system.*
>
> *SignPulse is built on a decoupled two-stage kinematic architecture. Instead of relying on fragile RGB pixels that memorize room backgrounds, it extracts invariant **53-keypoint Whole-Body skeletal trajectories**—running with just **2.1 million parameters** at **21.7 milliseconds per inference (~46 FPS)** on standard CPU hardware.*
>
> *As shown here on the Overview Leaderboard, on the locked 230-clip unseen-signer WLASL-100 benchmark, our deployed **Boosted Pose Transformer** achieves **49.57% Top-1**, **79.13% Top-5**, and **84.78% Top-10 accuracy** across **96 active classes** simultaneously—a **57× improvement** over the statistical random floor."*

---

### 2. Unified Whole-Dataset Video Deck Demo (0:55 – 1:50)
**[VISUAL]:** Click **Video Deck** in the top nav bar (`http://localhost:8000/#upload`). Point out `RECOGNITION ENGINE: WHOLE DATASET (100 SIGNS)`. Drag & drop `624.mp4` (or click a benchmark demo cartridge like `"computer"` / `"drink"`) and click **Run ASL Recognition**.

> *"Let’s test the unified whole-dataset engine in the **Video Deck**. Notice the engine badge: **`WHOLE DATASET (100 SIGNS)`**—there is no cohort dropdown or category gatekeeping. Every prediction searches the entire 100-sign vocabulary at once.*
>
> *I’ll drop in a real test clip, `624.mp4`, which is an unseen signer performing the sign **ACCIDENT**, and click **Run ASL Recognition**.*
>
> *Instantly, the FastAPI backend samples 32 frames, extracts 349-D kinematic features, applies dynamic motion boundary trimming, and predicts **`ACCIDENT`** right at #1—displaying the full Top-5 probability breakdown and sub-100ms latency."*

---

### 3. Model Tab (Live Camera Studio) & FastAPI Endpoints (1:50 – 2:45)
**[VISUAL]:** Click **Model** in the top nav bar (`http://localhost:8000/#camera`). Point out the status pill (`boosted_pose_transformer_expanded (100 Classes) • Ready`), toggle the camera (or show the MediaPipe WASM 53-joint overlay & draggable Prediction HUD). Optionally flash `http://localhost:8000/docs` showing `/api/v1/generate/sign`.

> *"Next, in the **Model** tab—our Live Camera Studio—SignPulse runs MediaPipe WASM directly in the browser to track 53 upper-body and dual-hand landmarks in real time, streaming pose tensors to FastAPI with a draggable Prediction HUD.*
>
> *On the backend, FastAPI also exposes a REST API at `/docs`—including `/api/v1/predict/frames`, `/api/v1/predict/video`, and `/api/v1/generate/sign`, which aligns `all-MiniLM-L6-v2` semantic text embeddings to retrieve the closest ASL signs from an English query."*

---

### 4. Documentation Portal, Test Suite & Closing (2:45 – 3:30)
**[VISUAL]:** Click **Documentation** in the top nav bar (`http://localhost:8000/#docs`), scroll smoothly past the 5-generation timeline (`GEN 1` through `GEN 5`) and diagnostic plots, then briefly flash your IDE terminal showing `52 passed`.

> *"Finally, the built-in **Documentation** tab captures our complete 5-generation engineering journey—from ResNet-50's background shortcut failure, to our 53-joint kinematic breakthrough, to our 10-cohort curriculum study and expanded-data SOTA model—backed by **52 out of 52 passing automated tests**.*
>
> *SignPulse demonstrates that lightweight, room-invariant skeletal kinematics can deliver real-time, edge-ready ASL recognition. Thank you for watching!"*
