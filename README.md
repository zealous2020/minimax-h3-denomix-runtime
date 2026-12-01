# minimax-h3-denomix-runtime

Reproducible `linux/amd64` container image prebaking the open-source ComfyUI + PyTorch `2.13.0+cu130` runtime tree and pinned custom nodes for MiniMax H3 DenoMix (`modern-cu130-v1`) on top of `docker.io/pytorch/pytorch@sha256:60f22fb80755fd0b470fb47928dbd55816aa9f847edd95cf43c93253507a9ddf`.

## Contents
- OS system libraries (`libxcb1`, `libgl1`, `libglib2.0-0`, `libsm6`, `libice6`, `libxext6`, `libxrender1`, `libfontconfig1`, `ffmpeg`, `build-essential`)
- `/opt/minimax-denomix-prebake/runtime-tree.tar` — SHA-256-verified archive containing `ComfyUI/` (`0.37.0` @ `73c9bad4d21e`) + 4 pinned DenoMix custom node packs and `/workspace/h3-experiment/venv`
- `/opt/minimax-denomix-prebake/manifest.json` — cryptographic integrity manifest (`schema: 1`)

No model weights, credentials, or private endpoints are included in this image.
