# Savage Edge voice server - Runpod Serverless (Load Balancer endpoint)
# Same stack as the known-good pods: Python 3.12, torch 2.6.0+cu124, chatterbox-tts 0.1.7,
# model weights pinned to snapshot 5bb1f6ee (checksum-matched to Chief's pod).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/hf
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# setuptools<81: perth (the watermarker) still imports pkg_resources
RUN pip install "setuptools<81" chatterbox-tts==0.1.7 librosa soundfile scipy \
    && (pip uninstall -y torchvision || true)

# Bake the weights in (no 3 GB download on every cold start) and point "main" at the
# pinned snapshot so the server's normal from_pretrained() finds it offline.
ARG CB_REV=5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18
RUN python -c "from huggingface_hub import snapshot_download as s; s('ResembleAI/chatterbox', revision='${CB_REV}', allow_patterns=['*.safetensors','*.pt','tokenizer.json'])" \
    && mkdir -p /app/hf/hub/models--ResembleAI--chatterbox/refs \
    && printf '%s' "${CB_REV}" > /app/hf/hub/models--ResembleAI--chatterbox/refs/main
ENV HF_HUB_OFFLINE=1

WORKDIR /app
COPY chief_voice_server.py start.sh /app/
# voice refs: 24 kHz mono (exactly what Chatterbox resamples them to), stored as lossless
# FLAC (GitHub's web upload limit) and turned back into <voice>_ref.wav here.
COPY refs_flac/ /tmp/refs_flac/
RUN mkdir -p /app/refs && python -c "import glob,os,soundfile as sf; [sf.write('/app/refs/'+os.path.basename(f)[:-5]+'.wav', *sf.read(f, dtype='int16'), subtype='PCM_16') for f in glob.glob('/tmp/refs_flac/*.flac')]" \
    && ls -la /app/refs && rm -rf /tmp/refs_flac
RUN chmod +x /app/start.sh
EXPOSE 80
CMD ["/app/start.sh"]
