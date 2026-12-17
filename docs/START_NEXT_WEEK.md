# Original first-week plan — 30 Nov to 6 Dec 2026

This planning snapshot predates the three-machine implementation. Current entry points and verification scope are in the [project README](../README.md).

## Session 1 — Environment + source control
- Initialize Git on the desktop and create a Python virtual environment.
- Verify `nvidia-smi` and CUDA-enabled TensorFlow in WSL2.
- Scaffold React + TypeScript with Vite and FastAPI backend.
- Run a frontend-to-backend health-check request.

## Session 2 — Dataset
- Review and download the official AFHQ dataset, license and structure.
- Implement image resizing/normalization and class-aware data loading.
- Preview a small batch; choose first experiment configuration.

## Session 3 — Model
- Implement conditional generator/discriminator and basic sanity tests.
- Run a tiny training iteration to validate shapes, loss, and gradients.

## Session 4 — Pilot training
- Train a first short GAN experiment on the RTX 3070 Ti.
- Save checkpoint, class mapping, seed and genuine metrics.
- Inspect output diversity and artifacts; refine training settings.

## Session 5 — Cross-machine milestone
- Load the exact trained generator weights on CPU.
- Verify reproducible output and dependency compatibility.
- Make a prioritized Week 2 plan: API generation endpoint and UI.

## Success definition for Week 1
The desktop can train and save a small conditional GAN, and the generator checkpoint can load and produce images on a CPU. Image quality can improve afterward.
