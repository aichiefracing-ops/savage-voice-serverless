#!/bin/bash
# Voice refs (<voice>_ref.wav): baked into the image at /app/refs. If a network volume is
# attached and holds chief_ref.wav, it wins (lets you add voices without a rebuild).
REFDIR="${CHIEF_REF_DIR:-/app/refs}"
[ -z "$CHIEF_REF_DIR" ] && [ -f /runpod-volume/chief_ref.wav ] && REFDIR=/runpod-volume
echo "[start] voice refs from $REFDIR: $(ls "$REFDIR" | grep -c _ref.wav) voices"
: "${CHIEF_TTS_KEY:?set CHIEF_TTS_KEY in the endpoint environment variables}"
export CHIEF_REF_WAV="$REFDIR/chief_ref.wav"
export CHIEF_TTS_TURBO="${CHIEF_TTS_TURBO:-0}"
export CHIEF_VOICE_DEVICE=cuda
export PYTHONFAULTHANDLER=1
# one log per worker on the volume, so QC-FAIL / BLOWUP counts survive the worker
LOGDIR=/tmp; [ -d /runpod-volume ] && mkdir -p /runpod-volume/logs 2>/dev/null && LOGDIR=/runpod-volume/logs
LOG="$LOGDIR/serverless_$(date +%Y%m%d_%H%M%S)_$(hostname).log"
python /app/chief_voice_server.py --host 0.0.0.0 --port "${PORT:-80}" --warm 2>&1 | tee -a "$LOG"
