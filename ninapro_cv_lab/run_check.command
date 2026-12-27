#!/bin/zsh
# Double-click: starts the camera and records one guided pass of each gesture. Follow the on-screen cues.
cd "${0:A:h}" && mkdir -p sessions && .venv/bin/ninapro-cv-lab --guided-check 2>&1 | tee sessions/app.log
