# Video Script — Milestone 2: Kinematic Pose Pivot, Multimodal Alignment & Locked Benchmark

**Target Duration:** ~2.5 to 3 minutes  
**Presenter:** Project Lead / Engineer  
**Focus:** Milestone 2 — Overcoming ResNet-50 background shortcuts via 53-keypoint Whole-Body kinematics, vision-language contrastive alignment, and the locked 230-clip unseen-signer benchmark.

---

## Visual Setup Before Recording
1. **Tab 1:** `reports/plots/03_visual_baselines_curves.png` (ResNet-50 U-turn failure)
2. **Tab 2:** `reports/visual_examples/pose_hand_check.png` & [src/preprocessing/pose.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/preprocessing/pose.py)
3. **Tab 3:** `reports/plots/04c_pose_boost_curves.png` & [src/models/multimodal/pose_multimodal_model.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/models/multimodal/pose_multimodal_model.py)
4. **Tab 4:** `reports/plots/05_final_test_comparison.png` & `05_confusion_matrix.png`

---

## Script

### 1. Hook & The ResNet-50 Failure (0:00 – 0:45)
**[VISUAL]:** Show `reports/plots/03_visual_baselines_curves.png`.

> *"Welcome to our Milestone 2 update for the **ASL Multimodal Recognition System** on WLASL-100. Our goal is strict **signer-independent** recognition—generalizing to brand-new human signers with zero data leakage.*
>
> *We started with a frozen **ResNet-50** RGB baseline, but hit a hard ceiling at **11.93% Top-1 accuracy**. As shown in the validation loss curve, loss made a dramatic **U-turn rebound from 4.4 up to 6.8**. The CNN was memorizing room walls and shirt colors instead of hand motion—a classic background shortcut failure."*

---

### 2. The 53-Keypoint Whole-Body Pivot (0:45 – 1:35)
**[VISUAL]:** Switch to `reports/visual_examples/pose_hand_check.png`, then briefly flash [src/preprocessing/pose.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/preprocessing/pose.py).

> *"To eliminate background shortcuts completely, we stripped away RGB pixels and engineered a **53-keypoint Whole-Body kinematic representation** using `rtmlib` ONNX Runtime: 11 upper-body joints plus 21 landmarks per hand.*
>
> *Every frame is converted into an invariant **349-dimensional vector** using shoulder-width centering, wrist-relative hand geometry, and inter-frame velocities.*
>
> *Training a 2-layer Self-Attention Transformer on these pure kinematics produced a **3.7× leap**: validation Top-1 surged from **11.0% to 41.28%**, and validation loss dropped smoothly to **3.08** with zero overfitting."*

---

### 3. Multimodal Alignment & Multi-Inductive Ensembling (1:35 – 2:15)
**[VISUAL]:** Show `reports/plots/04c_pose_boost_curves.png` and [src/models/multimodal/pose_multimodal_model.py](file:///Users/abhishekratnakar/ASL-Generator-recognition-system/src/models/multimodal/pose_multimodal_model.py).

> *"Next, we aligned video motion directly with English semantics using **`all-MiniLM-L6-v2`** text embeddings and a multi-positive InfoNCE contrastive loss, alongside a hyperspherical **`CosineClassifier`** head to prevent frequency bias.*
>
> *We then combined three distinct inductive biases—our Pose Transformer, a Bidirectional LSTM with attention pooling, and our Multimodal Language model—into our `ensemble_equal_three` architecture."*

---

### 4. Locked 230-Clip Benchmark Results (2:15 – 2:55)
**[VISUAL]:** Show `reports/plots/05_final_test_comparison.png` and `05_confusion_matrix.png`.

> *"Finally, we evaluated on the **locked test set of 230 clips across 20 completely unseen signers**:*
> - *Our single Pose Transformer achieved **43.04% Top-1 Accuracy**—nearly **50× above the 0.87% random floor**.*
> - *Our winning ensemble reached **76.52% Top-5** and **83.91% Top-10 Accuracy**, with **10 classes hitting a perfect 1.00 F1 score**.*
> - *And our multimodal branch achieved **70.43% Video-to-Text Recall@5** and **0.5208 MRR**.*
>
> *In Milestone 3, we'll diagnose class-level bottlenecks using semantic cohorts and push overall accuracy even higher. Thanks for watching!"*
