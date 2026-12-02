#!/bin/bash
# Voice refs (<voice>_ref.wav) live on the Savage network volume, mounted at /runpod-volume.
REFDIR="${CHIEF_REF_DIR:-/runpod-volume}"
if [ ! -f "$REFDIR/chief_ref.wav" ]; then
  echo "[start] no $REFDIR/chief_ref.wav - attach the Savage network volume (or set CHIEF_REF_DIR)" >&2
fi
: "${CHIEF_TTS_KEY:?set CHIEF_TTS_KEY in the endpoint environment variables}"
export CHIEF_REF_WAV="$REFDIR/chief_ref.wav"
export CHIEF_TTS_TURBO="${CHIEF_TTS_TURBO:-0}"
export CHIEF_VOICE_DEVICE=cuda
export PYTHONFAULTHANDLER=1
# one log per worker on the volume, so QC-FAIL / BLOWUP counts survive the worker
LOGDIR="$REFDIR/logs"; mkdir -p "$LOGDIR" 2>/dev/null || LOGDIR=/tmp
LOG="$LOGDIR/serverless_$(date +%Y%m%d_%H%M%S)_$(hostname).log"
python /app/chief_voice_server.py --host 0.0.0.0 --port "${PORT:-80}" --warm 2>&1 | tee -a "$LOG"
