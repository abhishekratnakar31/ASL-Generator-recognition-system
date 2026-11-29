# Video Script — Milestone 3: 10-Cohort Curriculum, Motion Trimming & Expanded SOTA (49.57% Top-1)

*(Note: The Final Project Video script is in its own dedicated file: [FINAL_VIDEO_SCRIPT.md](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/reports/FINAL_VIDEO_SCRIPT.md).)*

**Target Duration:** ~2.5 to 3 minutes  
**Presenter:** Project Lead / Engineer  
**Focus:** Milestone 3 — Diagnosing phonological confusion via the 10-Cohort Curriculum Study, implementing Strategy 2 Dynamic Motion Boundary Trimming, expanding training data via `01b` / `02b` / `07`, and jumping from **41.74% to 49.57% Top-1** on the locked 230-clip benchmark.

---

## Visual Setup Before Recording
1. **Tab 1:** [README.md](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/README.md) scrolled to **The 10-Cohort Curriculum Separation Study** table (and [notebooks/00_master_cohort_trainer.ipynb](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/notebooks/00_master_cohort_trainer.ipynb)).
2. **Tab 2:** [src/preprocessing/pose.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/preprocessing/pose.py) showing `trim_static_pose_frames`.
3. **Tab 3:** [notebooks/07_wlasl100_boosted_master_trainer.ipynb](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/notebooks/07_wlasl100_boosted_master_trainer.ipynb) showing the 868-clip dataset assembly & final 230-clip scoreboard.
4. **Tab 4:** [models/final/production_model/production_metadata.json](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/models/final/production_model/production_metadata.json) & [ensemble_config.json](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/models/final/production_model/ensemble_config.json).

---

## Script

### 1. Diagnosing the Bottleneck: The 10-Cohort Study (0:00 – 0:55)
**[VISUAL]:** Show the 10-Cohort table in [README.md](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/README.md) (and briefly flash `00_master_cohort_trainer.ipynb`).

> *"Welcome to Milestone 3! After hitting 41.74% Top-1 across all 100 signs, we wanted to know why certain signs were still confused. To isolate the cause, we partitioned all 100 real-signer signs into **10 mutually exclusive 10-sign semantic cohorts** and trained each on Colab GPU.*
>
> *The results were crystal clear: **Cohort 1 (`The Golden 10`) hit a flawless 100.0% Top-1 accuracy** in 8.3 seconds because its signs move across distinct spatial planes—like `graduate`, `ready`, and `sandwich`. Meanwhile, **Cohort 4 (`Food & Dining`)** scored 37.5% because signs like `apple`, `candy`, and `orange` cluster near the mouth with subtle finger twists. Across all 10 cohorts, we averaged **63.2% Top-1** and **95.8% Top-5**, proving our model capacity wasn't the bottleneck—data density and rest-frame noise were."*

---

### 2. Strategy 2: Dynamic Motion Boundary Trimming (0:55 – 1:30)
**[VISUAL]:** Show `trim_static_pose_frames` in [src/preprocessing/pose.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/preprocessing/pose.py).

> *"Next, we solved **gesture boundary jitter**. Real signers often hold their hands still before and after signing, which dilutes temporal attention. We implemented **Strategy 2: Dynamic Motion Boundary Trimming** in `trim_static_pose_frames`, computing frame-by-frame joint velocity energy $E_t = \frac{1}{J}\sum \|\mathbf{v}_{j,t}\|_2$ to automatically strip static lead-in and lead-out frames and isolate the active gesture burst."*

---

### 3. Expanded Dataset & Boosted Master Trainer (1:30 – 2:45)
**[VISUAL]:** Show [notebooks/07_wlasl100_boosted_master_trainer.ipynb](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/notebooks/07_wlasl100_boosted_master_trainer.ipynb) and [production_metadata.json](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/models/final/production_model/production_metadata.json).

> *"Finally, to break out of the low-shot regime without any data leakage, we built Notebooks `01b`, `02b`, and `07` to harvest extra real-signer clips from the full WLASL archive for our exact 100 classes—expanding our training set to **868 clips** while keeping the **230 test clips across 20 unseen signers strictly locked**.*
>
> *Training our **Boosted Pose Transformer** (`PoseBoostedASLModel`) with a square-root inverse-frequency sampler and `CosineClassifier` head delivered a major leap on the exact same 230-clip locked test set:*
> - ***Top-1 Accuracy** jumped from **41.74% to 49.57%** (+7.83% over the ensemble, +6.53% over the old single model!)*
> - ***Top-3 Accuracy** reached **73.91%**, **Top-5** reached **79.13%**, and **Top-10** reached **84.78%***
> - ***Macro-F1** climbed from 0.3907 to **0.4425** across **96 active classes***
> - *And previously confused dynamic signs like **`ACCIDENT`** hit **100.0% test accuracy**.*
>
> *We then updated `pose_transformer_cosine.pt` and `ensemble_config.json` in `models/final/production_model/` so 100% of unified whole-dataset inference routes through this new SOTA checkpoint. Let's see it live in the final video!"*
