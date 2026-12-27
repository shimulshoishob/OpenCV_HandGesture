#!/bin/zsh
# Double-click to start the app from Terminal (so macOS can grant it camera access); output is logged.
cd "${0:A:h}" && mkdir -p sessions && .venv/bin/ninapro-cv-lab 2>&1 | tee sessions/app.log
