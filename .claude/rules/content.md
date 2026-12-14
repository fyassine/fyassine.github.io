---
paths:
  - "**/*.html"
  - "animations/**"
---
# Content rules and project facts

## Honesty (non-negotiable)
- Never invent hardware, numbers, results or probabilities. Use the project repos,
  slides or the user's words as the source; if unknown, ask or leave it out.
- Anything synthesized or schematic is labelled "illustrative" (on screen and in the
  page caption). Real model outputs are named as real.
- One number per claim, the same everywhere (grep all pages when changing one).

## Copy style
- Plain, confident, short. Lead with the outcome and why it matters, then the method.
- Overview: one-line hook + one headline number. Details only in the dialog.
- Captions under videos: at most 2 sentences saying what the animation shows.

## Projects (order on the home page)
Repos: github.com/fyassine/<repo>. Use them for real data, figures, topic names.

1. **Robotic liver ultrasound** — `liver_ultrasound_ros`, TUM CAMP practical 2025–26.
   KUKA LBR iiwa 7 (7 joints) via ROS Noetic + MoveIt; 2× Azure Kinect RGB-D
   (eye-in-hand, eye-on-base; hand-eye calibrated with easy_handeye + ArUco, AX = XB;
   needed an external USB controller); wireless Clarius probe (~10 fps requested,
   0.25 m probe-tip TF); microphone (`rear_mic_recorder`). Everything recorded with its
   own timestamps into one indexed MCAP per scan → LeRobot conversion, Foxglove, Rerun.
   Wording: "4 sensors + the robot's 7 joints, in sync" (microphone counted as a sensor).
   **Goal / why**: ultrasound quality depends on operator skill; expert scans train
   models that guide trainees and let robots take routine scans → more accessible
   ultrasound, less burden on medical staff. Reference decks: requirements, intermediate,
   final presentation (user-provided PDFs, not in the repo).
2. **Safety shield for human-robot collaboration** — `Human-Robot-Interaction`, TUM CPS
   practical 2025. Vicon 9-point human skeleton → ROS 2 → 1 kHz safety shield checks
   predicted human/robot reach sets → failsafe in < 10 ms. Real demo footage `animations/assets/hri-footage.mp4`.
3. **Early Alzheimer's prediction** (M.Sc. thesis) — `ad-early-detection`. fMRI voxel →
   BOLD → Schaefer-200 regions → connectome graphs per visit → GNN autoencoder +
   time-conditioned LSTM → conversion risk. Test AUC 0.878, +0.21 over Brain-TokenGT
   (0.667). DMN "failing regions" in the animation are illustrative (user approved).
   Never show a per-patient risk number.
4. **RecurrSens** — `RecurrSens`, clinical voice AI for recurrent laryngeal nerve
   paresis. Sustained /a:/ → log-mel → ResNet-50 → P(paresis) + Grad-CAM overlay.
   0.938 ROC-AUC on unseen speakers (models 0.725 → 0.938). Real Grad-CAM: pre-op
   P = 0.92, day 2 P = 0.99 (both paresis); healthy→paresis scene is illustrative.
5. **3D face reconstruction** — `3d-face-reconstruction`, TUM 3D Scanning & Motion
   Capture (3DSMC) 2024–25, team of 3 (Leo Keber, Neli Shahapuni; both agreed to appear
   in the video). RealSense D415 RGB-D (.bag) → dlib 68 landmarks, **50 used** (code
   uses indices 18–67: jaw + first brow point dropped; the report's "40" is wrong) →
   Procrustes → sparse fit → dense fit (point-to-point + point-to-plane + colour,
   Ceres LM, 5 blocks × 3 steps, cost 3292 → 276.42) → texture. Basel Face Model 2019:
   199 shape, 100 expression, 199 albedo, 27 SH lighting. Real report figures are in
   `animations/assets/face-*.webp` (video `face.mp4`).

## Copy & Docs Locations
- Every project's copy lives in `index.html` (`#<anchor>`, detailed + `data-simple` copy),
  its role page tile + `<dialog id="d-…">` (`robotics/`, `ml/` using `#d-thesis` for
  Alzheimer's, `vision/`), and its animation script docstring/captions. Always run
  `git grep -n "<phrase>" -- "*.html"` and edit every hit in one pass.
- Committed PDFs: `docs/{liver-report,hri-report,hri-poster,ad-thesis,face-paper}.pdf`
  and `media/cv.pdf`.

Removed on purpose: Sonetto (voice) — do not re-add. The old resume-style home page was
replaced by the projects page; contact lives in the footer.

Hero lines in use: home "Robots and models that work *with people.*"; robotics
"Robots that work next to people, and on them."; ML "Clinically validated models, from
raw signals to deployed tools."
