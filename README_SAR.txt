ECE 5578 — Baseline learning-based SAR compression experiment

Requirements: Python 3.10+, torch, numpy, pillow, matplotlib.
Install: python -m pip install torch numpy pillow matplotlib
Run in order:
  python sar_lic.py
  python sar_lic_first.py
  python merge_results.py
The two WEBP inputs must be in the same directory as the script.
Optional: open plot_sar_rd.m in MATLAB to regenerate the plot from CSV data.

Outputs in sar_results/: trained checkpoints, PNG reconstructions, rate-distortion
CSV tables, and the curve. Images are converted to 8-bit grayscale and normalized.
The learned model uses a Haar-initialized residual analysis/synthesis transform,
logistic factorized hyperprior and a two-group conditional entropy model.
Final 1.5–3 bpp points come from the main run (480 steps for high rates,
840 for 1.5 bpp). Final 0.5 and 1 bpp points come from the earlier adaptive
lambda run (160 steps per operating point, warm-started from higher rates).
The merge script selects those points because they meet the rate targets.
Quantization step is calibrated against estimated entropy rate.
Training and evaluation use the same two input images; no independent test set.
LIC rate is an entropy estimate, not an actual arithmetic-coded file size; JPEG
rate includes the JPEG file headers. Checkpoint weights and any bitstream overhead
are not included in the LIC rate. Do not claim an actual storage or transmission
advantage based solely on this comparison. The code runs on CPU.
