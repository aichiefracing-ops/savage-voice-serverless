"""
chief_voice_server.py — AI Chief voice sidecar.

A standalone localhost HTTP service that holds the Chatterbox model and does all
speech synthesis. The main app (AIChief.exe) talks to it over 127.0.0.1 so that
torch and PyQt never live in the same process (which crashes PyInstaller builds
on Windows).

Protocol (all local, never touches the internet):
  GET  /health                 -> {"status": "loading"|"ready"}
  POST /synth  {text, out_path} -> {"ok": true, "path": "..."} | {"ok": false, "error": "..."}

The server writes the finished WAV to the exact out_path the main app requests
(its cache path), so the main app's cache logic is unchanged.

Run standalone for testing:
  python chief_voice_server.py --port 8765
"""
import argparse
import json
import logging
import contextlib
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import gc
import numpy as np

# Import chatterbox/torch at MODULE TOP LEVEL with BARE imports (no try/except)
# so PyInstaller's static analysis reliably follows the chain and collects torch.
# This exactly mirrors the minimal voice_test build that packaged and ran. A
# try/except around these can prevent PyInstaller from following the imports.
import torch  # noqa: F401
from chatterbox.tts_turbo import ChatterboxTurboTTS  # noqa: F401
from chatterbox.tts import ChatterboxTTS  # noqa: F401

# 2026-12-01 (A5000 pod blowups, peak 38,899,072): torch runs convolutions in TF32 by
# default, and cuDNN picks different routines per card. CHIEF_STRICT_FP32=1 forces full
# fp32 everywhere - slower, but rules the GPU math in or out.
if (os.getenv("CHIEF_STRICT_FP32", "0") or "0").strip() == "1":
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        print("[voice] STRICT FP32: TF32 off for matmul + cuDNN", flush=True)
    except Exception as _e:
        print(f"[voice] STRICT FP32 not applied: {_e}", flush=True)

import soundfile as sf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [voice] %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("chief_voice")

# ── Locked Chief voice settings (from tuning) ───────────────────────────────
CHIEF_EXAGGERATION = float(os.getenv("CHIEF_EXAGGERATION", "1.0"))
CHIEF_CFG_WEIGHT = float(os.getenv("CHIEF_CFG_WEIGHT", "0.6"))
# Per-voice (exaggeration, cfg_weight). Only the regular (non-Turbo) model uses
# these; Turbo ignores them. Override with CHIEF_EXAG_<VOICE> / CHIEF_CFG_<VOICE>.
_VOICE_GEN_DEFAULT = {
    "daisy": (0.5, 0.5),   # 1.0 made her drift into a southern accent
}


def _gen_params(voice):
    v = (voice or "").strip().lower()
    ex, cfg = _VOICE_GEN_DEFAULT.get(v, (CHIEF_EXAGGERATION, CHIEF_CFG_WEIGHT))
    try:
        ex = float(os.getenv("CHIEF_EXAG_" + v.upper(), ex))
        cfg = float(os.getenv("CHIEF_CFG_" + v.upper(), cfg))
    except ValueError:
        pass
    return ex, cfg
USE_TURBO = (os.getenv("CHIEF_TTS_TURBO", "1") or "1").strip() != "0"

# Output format — match the pre-recorded WAVs
CHATTERBOX_SR = 24000
TARGET_SR = 48000
TARGET_CH = 2
TARGET_RMS = 0.133      # ~ -17.5 dBFS
PEAK_CEILING = 0.95

# ── Model (lazy, loaded once) ───────────────────────────────────────────────
_MODEL = None
_MODEL_LOCK = threading.Lock()
_SYNTH_COUNT = 0  # periodic memory housekeeping
_GEN_LOCK = threading.Lock()       # serialize generate() (warmup vs real calls)
# 2026-10-17: pod died with "Too many open files". Remote /synth requests now
# wait at most CHIEF_QUEUE_WAIT_S for the (single) synth slot, then get a fast
# 503 instead of piling up threads/sockets synthesizing for clients that
# already gave up (Chief's client times out at 10 s).
# Chief TV: N copies of the model on the GPU so N lines generate AT THE SAME TIME (the
# broadcast queues lines faster than one regular-model instance can voice them). Each
# copy is ~4 GB on a 4090. CHIEF_TTS_WORKERS=1 restores the old one-at-a-time behavior.
_N_WORKERS = max(1, int(os.getenv("CHIEF_TTS_WORKERS", "1") or "1"))
_SYNTH_SLOT = threading.BoundedSemaphore(_N_WORKERS)
_QUEUE_WAIT_S = float(os.getenv("CHIEF_QUEUE_WAIT_S", "20"))
_BUSY_COUNT = 0
_MODEL_READY = False
_FAIL_COUNT = 0                    # consecutive load failures (never latches off)
_LAST_FAIL_TS = 0.0
_RETRY_COOLDOWN_S = 20.0           # back off this long between failed load attempts
_WARMED = False


def _assets_dir():
    """Locate assets/ next to the exe or source (PyInstaller-safe)."""
    from pathlib import Path
    cands = []
    mp = getattr(sys, "_MEIPASS", None)
    if mp:
        cands.append(Path(mp))
    try:
        cands.append(Path(sys.argv[0]).resolve().parent)
    except Exception:
        pass
    try:
        cands.append(Path(__file__).resolve().parent)
        cands.append(Path(__file__).resolve().parent.parent)
    except Exception:
        pass
    try:
        cands.append(Path.cwd())
    except Exception:
        pass
    for base in cands:
        c = base / "assets"
        if c.exists():
            return c
    return None


def _reference_wav():
    from pathlib import Path
    env = (os.getenv("CHIEF_REF_WAV", "") or "").strip()
    if env:
        return Path(env)
    ad = _assets_dir()
    if ad:
        return ad / "chief_ref.wav"
    return Path("assets") / "chief_ref.wav"


def _resolve_device() -> str:
    """
    Pick the inference device.

    DEFAULT IS CPU. On a single-PC iRacing setup the GPU is owned by the sim; the
    logs showed that when a race pins the GPU, Chatterbox on the same card starves
    — synth times exploded from RTF ~0.7 to 45-600x (single callouts taking 2-20
    MINUTES, ~20 callouts failing outright), AND it stole enough GPU from iRacing
    to drop frames to ~20fps. CPU synth stays a steady RTF ~0.6-0.9 on modern
    multicore machines and never touches the sim's GPU. Users with a spare GPU
    (dual-card / separate streaming PC) can opt back in via CHIEF_VOICE_DEVICE.

        CHIEF_VOICE_DEVICE = cpu   -> force CPU (default)
                             cuda  -> force GPU (only if CUDA is actually present)
                             auto  -> GPU when available, else CPU (legacy behavior)
    """
    choice = (os.getenv("CHIEF_VOICE_DEVICE") or "cpu").strip().lower()
    try:
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if choice == "cuda":
        return "cuda" if has_cuda else "cpu"
    if choice == "auto":
        return "cuda" if has_cuda else "cpu"
    # "cpu" or anything unrecognized -> CPU (safe default)
    return "cpu"


def _load_model(force=False):
    global _MODEL, _FAIL_COUNT, _LAST_FAIL_TS
    if _MODEL is not None:
        return _MODEL
    # Back off between failed attempts so we don't hammer HuggingFace, but NEVER
    # latch off permanently: a transient first-run download failure (flaky wifi,
    # HF hiccup) must be able to recover on a later request instead of killing
    # voice for the whole session.
    if _FAIL_COUNT and not force and (time.time() - _LAST_FAIL_TS) < _RETRY_COOLDOWN_S:
        return None
    newly_loaded = False
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        try:
            device = _resolve_device()
            if USE_TURBO:
                LOG.info(f"loading Chatterbox TURBO on {device} ...")
                _MODEL = ChatterboxTurboTTS.from_pretrained(device=device)
            else:
                LOG.info(f"loading Chatterbox on {device} ...")
                _MODEL = ChatterboxTTS.from_pretrained(device=device)
            _FAIL_COUNT = 0
            newly_loaded = True
            LOG.info("Chatterbox loaded")
        except Exception as e:
            import traceback
            _FAIL_COUNT += 1
            _LAST_FAIL_TS = time.time()
            LOG.error(f"failed to load Chatterbox (attempt {_FAIL_COUNT}); will retry: {e}")
            LOG.error("full traceback:\n" + traceback.format_exc())
            _MODEL = None
    # Warm up OUTSIDE the model lock so it can't deadlock with a synth call.
    if newly_loaded:
        _warmup_model()
    return _MODEL


def _warmup_model():
    """Run one throwaway synth right after the model loads, so the first *real*
    callout isn't the slow first-inference compile (the CUDA graph build can take
    ~15s). The model is only reported READY once this finishes, so 'voice ready'
    means genuinely ready-and-fast — not 'loaded but the next line will lag 15s'."""
    global _MODEL_READY, _WARMED
    if _WARMED:
        _MODEL_READY = True
        return
    try:
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), "chief_voice_warmup.wav")
        LOG.info("warming up voice (first-inference compile)...")
        t0 = time.time()
        ok, _ = _synthesize_on(_MODEL, "Chief online.", tmp)   # direct: runs before the pool is seeded
        _WARMED = bool(ok)
        try:
            os.remove(tmp)
        except Exception:
            pass
        LOG.info(f"warmup {'complete' if ok else 'failed'} in {time.time() - t0:.1f}s")
        try:
            if torch.cuda.is_available():
                _a = torch.cuda.memory_allocated() / 1e9
                _r = torch.cuda.memory_reserved() / 1e9
                LOG.info(f"GPU VRAM after load+warmup: {_a:.2f} GB allocated, "
                         f"{_r:.2f} GB reserved — VRAM iRacing can't use while Chief runs")
        except Exception:
            pass
    except Exception as e:
        LOG.warning(f"warmup skipped: {e}")
    finally:
        # Even if the throwaway synth errored, the model itself is loaded — report
        # ready so the UI doesn't sit on 'warming up' forever.
        _MODEL_READY = True


# ── Text normalization (numbers -> words, shorthand) ────────────────────────
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def _int_to_words(n):
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else " " + _ONES[o])
    if n < 1000:
        h, rem = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if rem == 0 else " " + _int_to_words(rem))
    return str(n)


def _num_sub(m):
    try:
        return _int_to_words(int(m.group(0)))
    except Exception:
        return m.group(0)


_INT_RE = re.compile(r"(?<![\d.])\b\d{1,3}\b(?!\.?\d)")
_SHORTHAND = [
    (re.compile(r"\bP(?=\s*\d)", re.IGNORECASE), "P "),
    (re.compile(r"\bsec\b", re.IGNORECASE), "seconds"),
    (re.compile(r"\bsecs\b", re.IGNORECASE), "seconds"),
    (re.compile(r"\bmph\b", re.IGNORECASE), "miles per hour"),
    (re.compile(r"\bkph\b", re.IGNORECASE), "kilometers per hour"),
]


def _normalize_text(text):
    t = text or ""
    for pat, repl in _SHORTHAND:
        t = pat.sub(repl, t)
    t = _INT_RE.sub(_num_sub, t)
    t = re.sub(r"\.\s+(?=[A-Z][a-z]+ only\b)", ", ", t)
    t = " ".join(t.split())
    return t


def _trim_and_fade_tail(wav_np, sr):
    if wav_np is None or len(wav_np) == 0:
        return wav_np
    thresh = 0.008
    above = np.where(np.abs(wav_np) > thresh)[0]
    if len(above) == 0:
        return wav_np
    last = int(above[-1])
    keep_tail = int(0.15 * sr)
    end = min(len(wav_np), last + keep_tail)
    trimmed = wav_np[:end].copy()
    fade_len = min(int(0.08 * sr), len(trimmed))
    if fade_len > 1:
        fade = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed[-fade_len:] *= fade
    return trimmed


# A real line runs ~0.06-0.09 s per character. Anything past this is the model failing
# to stop (the squeal). Override with CHIEF_RUNAWAY_S_PER_CHAR / CHIEF_RUNAWAY_PAD_S.
def _runaway_limit_s(text):
    per = float(os.getenv("CHIEF_RUNAWAY_S_PER_CHAR", "0.12") or 0.12)
    pad = float(os.getenv("CHIEF_RUNAWAY_PAD_S", "3.0") or 3.0)
    return pad + per * len(text or "")


_BLOWUP_PEAK = float(os.getenv("CHIEF_BLOWUP_PEAK", "1.5") or 1.5)


# 2026-12-01: ported from Savage Golf's boothkit/audio_qc.py (golf dev, fixed 11/26 for the
# same "glitchy squeal" on Mack & Mully). A squealer is mostly digital silence plus one
# short near-full-volume burst (~3.5 kHz): "Amanda just off the green." came back 1.7 s
# long with 0.26 s of sound. Measure seconds of real sound (> -40 dB, after the same
# loudness normalize the line gets) against how long the text should take (~0.06 s/char).
# Golf: good takes >= 53%, squealers 14-28% -> under 40% fails. Also fails when under 30%
# of the clip itself has sound (12,009 clean cached lines on Kory's box: lowest 39%).
_QC_S_PER_CHAR = float(os.getenv("CHIEF_QC_S_PER_CHAR", "0.06") or 0.06)
_QC_MIN_COVERAGE = float(os.getenv("CHIEF_QC_MIN_COVERAGE", "0.40") or 0.40)
_QC_MIN_CLIP_FRACTION = float(os.getenv("CHIEF_QC_MIN_CLIP_FRACTION", "0.30") or 0.30)
_QC_ON = (os.getenv("CHIEF_AUDIO_QC", "1") or "1").strip() != "0"


def _audio_qc(wav_np, text, sr):
    """-> (ok, reason). Run on the raw take, before trim/resample."""
    if wav_np is None or len(wav_np) == 0:
        return False, "empty"
    if not np.all(np.isfinite(wav_np)):
        return False, "NaN samples"
    x = wav_np.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-6:
        return False, "silent"
    x = x * (TARGET_RMS / rms)
    pk = float(np.max(np.abs(x)))
    if pk > PEAK_CEILING:
        x = x * (PEAK_CEILING / pk)
    f = max(1, int(0.02 * sr)); n = len(x) // f
    if n == 0:
        return False, "too short"
    fr = np.sqrt(np.mean(x[:n * f].reshape(n, f) ** 2, axis=1))
    voiced_s = float(np.sum(fr > 0.01)) * 0.02          # -40 dB
    clip_s = len(x) / float(sr)
    expect_s = max(0.3, _QC_S_PER_CHAR * len((text or "").strip()))
    cov = voiced_s / expect_s
    frac = voiced_s / clip_s if clip_s > 0 else 0.0
    if voiced_s <= 0:
        return False, "no sound above -40 dB"
    if cov < _QC_MIN_COVERAGE:
        return False, f"sound {voiced_s:.2f}s vs {expect_s:.2f}s expected ({cov:.0%})"
    if frac < _QC_MIN_CLIP_FRACTION:
        return False, f"sound {voiced_s:.2f}s of a {clip_s:.2f}s clip ({frac:.0%})"
    return True, f"{cov:.0%}"


def _cut_runaway(wav_np, limit_s, sr):
    end = int(limit_s * sr)
    if wav_np is None or len(wav_np) <= end:
        return wav_np
    out = wav_np[:end].copy()
    fade_len = min(int(0.15 * sr), len(out))
    if fade_len > 1:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return out


def _voice_ref(voice):
    """Reference WAV for a character voice. Chatterbox clones from this per
    call, so a different reference = a different voice on the SAME model (no
    reload, no extra VRAM). Looks for <voice>_ref.wav next to chief_ref.wav;
    falls back to Chief if the character ref is not present yet."""
    from pathlib import Path
    voice = (voice or "chief").strip().lower()
    if voice in ("", "chief") or not voice.isalnum():
        return _reference_wav()
    base = _reference_wav().parent
    cand = base / ("%s_ref.wav" % voice)
    if cand.exists():
        return cand
    ad = _assets_dir()
    if ad:
        for c in (ad / "voices" / ("%s_ref.wav" % voice), ad / ("%s_ref.wav" % voice)):
            if c.exists():
                return c
    LOG.warning("voice %r ref not found — using Chief", voice)
    return _reference_wav()


# ---- Per-voice post-EQ (Chief TV) ------------------------------------------
# Applied to the GENERATED audio, after resample, before loudness normalize.
# Spec: "kind:gainDb@freqHz[/Q]" comma-separated; kind = low | high | peak.
# Override any voice with env CHIEF_EQ_<VOICE> (e.g. CHIEF_EQ_DAISY=""), or
# kill all post-EQ with CHIEF_VOICE_EQ=0.
_VOICE_EQ_DEFAULT = {
    # Daisy's ref is all 600-2500 Hz with almost no body or presence -> boxy /
    # tin-can. Add body, scoop the honk, add presence + a little air.
    "daisy": "low:+7@300,peak:-6@1100/0.7,peak:-2@2000/1.2,peak:+4@3800/0.9,high:+2@8000",
}


def _eq_biquad(kind, f, g, q, fs):
    import math
    A = 10 ** (g / 40.0); w = 2 * math.pi * f / fs; c = math.cos(w); s = math.sin(w)
    if kind == "peak":
        al = s / (2 * q)
        b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    else:
        al = s / 2 * math.sqrt(2); sA = 2 * math.sqrt(A) * al
        if kind == "low":
            b = [A*((A+1)-(A-1)*c+sA), 2*A*((A-1)-(A+1)*c), A*((A+1)-(A-1)*c-sA)]
            a = [(A+1)+(A-1)*c+sA, -2*((A-1)+(A+1)*c), (A+1)+(A-1)*c-sA]
        else:
            b = [A*((A+1)+(A-1)*c+sA), -2*A*((A-1)+(A+1)*c), A*((A+1)+(A-1)*c-sA)]
            a = [(A+1)-(A-1)*c+sA, 2*((A-1)-(A+1)*c), (A+1)-(A-1)*c-sA]
    return np.array(b) / a[0], np.array(a) / a[0]


def _voice_eq(wav_np, sr, voice):
    if (os.getenv("CHIEF_VOICE_EQ", "1") or "1").strip() == "0":
        return wav_np
    v = (voice or "").strip().lower()
    spec = os.getenv("CHIEF_EQ_" + v.upper())
    if spec is None:
        spec = _VOICE_EQ_DEFAULT.get(v, "")
    if not spec.strip():
        return wav_np
    try:
        from scipy.signal import lfilter
        y = wav_np.astype(np.float64)
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            kind, rest = part.split(":")
            g, rest = rest.split("@")
            f, _, q = rest.partition("/")
            b, a = _eq_biquad(kind.strip(), float(f), float(g), float(q or 0.8), sr)
            y = lfilter(b, a, y)
        return y.astype(np.float32)
    except Exception as e:
        LOG.warning(f"voice EQ for {v} failed ({e}); using raw audio")
        return wav_np


# ---- Hybrid: Turbo for speed, the regular model only for voices that need it --------
# The regular model is ~4-7s per line (RTF ~0.75) - the broadcast lags behind on it.
# Turbo is much faster but ignores exaggeration/cfg, and Daisy's high voice needed those.
# So: everyone on Turbo, voices in CHIEF_REGULAR_VOICES (default "daisy") on the regular
# model. Both fit on a 4090 easily. CHIEF_TTS_TURBO=0 still means "regular for everyone".
REGULAR_VOICES = {v.strip().lower() for v in
                  (os.getenv("CHIEF_REGULAR_VOICES", "daisy") or "").split(",") if v.strip()}
_MODEL_REG = None
_MODEL_REG_LOCK = threading.Lock()


def _load_regular():
    global _MODEL_REG
    if _MODEL_REG is not None:
        return _MODEL_REG
    with _MODEL_REG_LOCK:
        if _MODEL_REG is not None:
            return _MODEL_REG
        try:
            device = _resolve_device()
            LOG.info(f"loading Chatterbox (regular, for {sorted(REGULAR_VOICES)}) on {device} ...")
            _MODEL_REG = ChatterboxTTS.from_pretrained(device=device)
            LOG.info("Chatterbox regular loaded")
        except Exception as e:
            LOG.error(f"failed to load regular Chatterbox ({e}) - those voices fall back to Turbo")
            _MODEL_REG = None
    return _MODEL_REG


def _model_for(voice):
    v = (voice or "").strip().lower()
    if USE_TURBO and v in REGULAR_VOICES:
        m = _load_regular()
        if m is not None:
            return m
    return _load_model()


import queue as _queue
_POOL = _queue.Queue()          # free model instances (primary + extra copies)
_POOL_SEEDED = False
_POOL_SEED_LOCK = threading.RLock()
_REG_GEN_LOCK = threading.Lock()   # the hybrid regular model is a single shared instance
# 2026-12-01: ONE generate() on the GPU at a time, across Turbo, its extra copies AND the
# regular model - same as Chief's pod (single _GEN_LOCK). NOT proven to be the squeal fix:
# the pod blew up with TURBO=0 + 1 worker too, which was already one at a time.
# CHIEF_GPU_SERIAL=0 = old parallel behavior.
_GPU_SERIAL = (os.getenv("CHIEF_GPU_SERIAL", "1") or "1").strip() != "0"
_GPU_LOCK = threading.Lock()
# 2026-12-01: Chief's pod (clean) re-runs prepare_conditionals from the ref wav on EVERY
# line. This server cached it per voice - the main code difference left. Off by default
# (match the known-good pod); CHIEF_COND_CACHE=1 brings the speed-up back.
_COND_CACHE = (os.getenv("CHIEF_COND_CACHE", "0") or "0").strip() == "1"


def _probe_watermarker(model):
    """Log when audio is ALREADY blown up going into the Perth watermark (= the model made
    it) vs only coming out (= the watermarker did it). Logs only bad audio. Once per model."""
    wm = getattr(model, "watermarker", None)
    if wm is None or getattr(wm, "_chieftv_probe", False) or not hasattr(wm, "apply_watermark"):
        return
    orig = wm.apply_watermark

    def _peak(a):
        try:
            x = np.asarray(a, dtype=np.float64)
            if not np.all(np.isfinite(x)):
                return float("nan")
            return float(np.max(np.abs(x))) if x.size else 0.0
        except Exception:
            return -1.0

    def wrapped(wav, *a, **kw):
        pin = _peak(wav)
        try:
            out = orig(wav, *a, **kw)
        except Exception as e:
            LOG.warning(f"WM-PROBE watermark raised ({e}) - peak going IN {pin}")
            raise
        pout = _peak(out)
        if not (pin <= _BLOWUP_PEAK) or not (pout <= _BLOWUP_PEAK):
            LOG.warning(f"WM-PROBE peak in {pin} -> out {pout} "
                        f"({'MODEL made it' if not (pin <= _BLOWUP_PEAK) else 'WATERMARKER made it'})")
        return out
    try:
        wm.apply_watermark = wrapped
        wm._chieftv_probe = True
    except Exception:
        pass


def _seed_pool():
    """Put the primary model in the pool and load the extra copies (once)."""
    global _POOL_SEEDED
    with _POOL_SEED_LOCK:
        if _POOL_SEEDED:
            return
        prim = _load_model()
        if prim is None:
            return
        _POOL_SEEDED = True
        _prewarm_voices(prim)
        _POOL.put(prim)
    def _extras():
        for i in range(_N_WORKERS - 1):
            try:
                device = _resolve_device()
                LOG.info(f"loading extra voice worker {i + 2}/{_N_WORKERS} on {device} ...")
                m = (ChatterboxTurboTTS if USE_TURBO else ChatterboxTTS).from_pretrained(device=device)
                _POOL.put(m)
                LOG.info(f"voice worker {i + 2}/{_N_WORKERS} ready")
            except Exception as e:
                LOG.error(f"extra voice worker failed to load ({e}) - running with fewer workers")
                break
    if _N_WORKERS > 1:
        threading.Thread(target=_extras, daemon=True).start()


def _prewarm_voices(model):
    """Build every crew voice's conditioning up front, so the FIRST line from each voice
    isn't the slow one (a cold first line took 33s on air and timed out)."""
    names = ["chief", "darryl", "chris", "jack", "fuele", "richie", "rip", "daisy"]
    _pv = (os.getenv("CHIEF_PREWARM_VOICES", "") or "").strip()
    if _pv:  # e.g. golf instance: CHIEF_PREWARM_VOICES=narrator,caddie
        names = [x.strip().lower() for x in _pv.split(",") if x.strip()]
    else:    # also every <voice>_ref.wav sitting next to chief_ref.wav
        try:
            for f in sorted(_reference_wav().parent.glob("*_ref.wav")):
                v = f.name[:-len("_ref.wav")].lower()
                if v.isalnum() and v not in names:
                    names.append(v)
        except Exception as e:
            LOG.warning(f"prewarm scan failed: {e}")
    t0 = time.time(); n = 0
    for v in names:
        if USE_TURBO and v in REGULAR_VOICES:
            continue
        ref = _voice_ref(v)
        if ref is None or not ref.exists():
            continue
        try:
            with torch.inference_mode():
                if _cond_for(model, v, str(ref), _gen_params(v)[0]):
                    n += 1
        except Exception as e:
            LOG.warning(f"prewarm {v} skipped: {e}")
    LOG.info(f"prewarmed {n} voices in {time.time() - t0:.1f}s")


def _checkout(voice):
    """-> (model, release_fn). Exclusive use of one model instance for this line."""
    v = (voice or "").strip().lower()
    if USE_TURBO and v in REGULAR_VOICES:
        m = _load_regular()
        if m is not None:
            _REG_GEN_LOCK.acquire()
            return m, _REG_GEN_LOCK.release
    if not _POOL_SEEDED:
        _seed_pool()
    try:
        m = _POOL.get(timeout=_QUEUE_WAIT_S)
    except _queue.Empty:
        return None, (lambda: None)
    return m, (lambda: _POOL.put(m))


def _cond_for(model, voice, ref_arg, ex):
    """Speaker conditioning, CACHED per (model, voice, exaggeration). Building it means
    loading the ~1-minute ref wav + running the voice encoder on EVERY line - wasted
    time on lines that all use the same ref. Returns True if model.conds is set."""
    if not ref_arg or not hasattr(model, "prepare_conditionals"):
        return False
    cache = getattr(model, "_chieftv_conds", None)
    if cache is None:
        cache = {}
        try:
            model._chieftv_conds = cache
        except Exception:
            return False
    key = (voice, round(float(ex), 3), ref_arg)
    c = cache.get(key)
    if c is None:
        try:
            try:
                model.prepare_conditionals(ref_arg, exaggeration=ex)
            except TypeError:
                model.prepare_conditionals(ref_arg)
            c = model.conds
            cache[key] = c
        except Exception as e:
            LOG.warning(f"conditioning cache skipped for {voice}: {e}")
            return False
    model.conds = c
    return True


def _synthesize(text, out_path, voice="chief"):
    model, _release = _checkout(voice)
    if model is None:
        return False, "model unavailable"
    try:
        return _synthesize_on(model, text, out_path, voice)
    finally:
        _release()


def _synthesize_on(model, text, out_path, voice="chief"):
    if sf is None:
        return False, "soundfile unavailable"

    ref = _voice_ref(voice)
    ref_arg = str(ref) if ref and ref.exists() else None

    speak_text = _normalize_text(text)
    _ex, _cfg = _gen_params(voice)
    try:
        t0 = time.time()
        c0 = time.process_time()   # CPU time (all threads) — vs wall time = cores used
        # Serialize inference: warmup and a real callout (or two overlapping
        # callouts) must not hit the model concurrently on the GPU.
        # This model instance is ours alone for this line (pool checkout), so no global
        # lock: other workers generate other lines in parallel on their own copies.
        # 2026-12-01 (Chief TV squeal): Chatterbox sometimes never finds the end of a
        # line and runs on into screech/warble until its token limit. Audio far longer
        # than the text can be = runaway: regenerate once, and if it runs away again,
        # cut it at the limit with a fade so the junk tail never airs.
        _limit_s = _runaway_limit_s(speak_text)
        wav_np = None
        for _attempt in (1, 2):
            try:
                with (_GPU_LOCK if _GPU_SERIAL else contextlib.nullcontext()), torch.inference_mode():
                    _probe_watermarker(model)
                    _cached = _cond_for(model, voice, ref_arg, _ex) if _COND_CACHE else False
                    wav = model.generate(
                        speak_text,
                        audio_prompt_path=(None if _cached else ref_arg),
                        exaggeration=_ex,
                        cfg_weight=_cfg,
                    )
            except Exception as _ge:
                # 2026-12-01 pod log: "Audio buffer is not finite everywhere" - the model
                # made NaN/inf audio (thrown inside generate). Sampling differs each try.
                if "finite" in str(_ge).lower() and _attempt == 1:
                    LOG.warning(f"BLOWUP (non-finite audio, attempt 1) - retrying [{voice}] {speak_text[:60]!r}")
                    continue
                raise
            wav_np = wav.squeeze().detach().cpu().numpy().astype(np.float32)
            del wav  # release the generation tensor promptly
            # Same failure that slips through as finite-but-huge samples = the squeal.
            # Raw Chatterbox audio sits inside +-1; way past that is a blown-up vocoder.
            _bad = (not np.all(np.isfinite(wav_np))) or (
                len(wav_np) and float(np.max(np.abs(wav_np))) > _BLOWUP_PEAK)
            if _bad:
                _pk = float(np.nanmax(np.abs(np.nan_to_num(wav_np, nan=0.0, posinf=9e9, neginf=9e9)))) if len(wav_np) else 0.0
                LOG.warning(f"BLOWUP (peak {_pk:.2f}, attempt {_attempt}) [{voice}] {speak_text[:60]!r}")
                if _attempt == 1:
                    continue
                raise RuntimeError("model output blew up twice - line dropped instead of aired")
            if _QC_ON:
                _qok, _qwhy = _audio_qc(wav_np, speak_text, CHATTERBOX_SR)
                if not _qok:
                    LOG.warning(f"QC-FAIL ({_qwhy}, attempt {_attempt}) [{voice}] {speak_text[:60]!r}")
                    if _attempt == 1:
                        continue
                    raise RuntimeError(f"bad take twice ({_qwhy}) - line dropped instead of aired")
            wav_np = _trim_and_fade_tail(wav_np, CHATTERBOX_SR)
            _got_s = len(wav_np) / float(CHATTERBOX_SR)
            if _got_s <= _limit_s:
                break
            LOG.warning(f"RUNAWAY line ({_got_s:.1f}s audio, limit {_limit_s:.1f}s, attempt {_attempt}) "
                        f"[{voice}] {speak_text[:60]!r}")
            if _attempt == 2:
                wav_np = _cut_runaway(wav_np, _limit_s, CHATTERBOX_SR)
        gen_s = time.time() - t0
        cpu_s = time.process_time() - c0

        # 2026-12-01: track the rate we ACTUALLY have. Before, a failed resample wrote
        # 24 kHz samples into a 48 kHz header = the line played double speed, an octave up.
        _sr_now = CHATTERBOX_SR
        if TARGET_SR != CHATTERBOX_SR and len(wav_np) > 0:
            try:
                import librosa
                wav_np = librosa.resample(
                    wav_np, orig_sr=CHATTERBOX_SR, target_sr=TARGET_SR
                ).astype(np.float32)
                _sr_now = TARGET_SR
            except Exception as e:
                LOG.warning(f"resample failed ({e}); writing {CHATTERBOX_SR}")

        wav_np = _voice_eq(wav_np, _sr_now, voice)

        if len(wav_np):
            rms = float(np.sqrt(np.mean(wav_np ** 2)))
            if rms > 1e-6:
                wav_np = wav_np * (TARGET_RMS / rms)
            peak = float(np.max(np.abs(wav_np))) if len(wav_np) else 0.0
            if peak > PEAK_CEILING:
                wav_np = wav_np * (PEAK_CEILING / peak)

        if TARGET_CH == 2:
            wav_np = np.stack([wav_np, wav_np], axis=1)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        sf.write(out_path, wav_np, _sr_now, subtype="PCM_16")

        try:
            audio_s = (len(wav_np) / float(_sr_now))
            # cpu_s vs wall (gen_s) = effective CPU cores this synth used. High = the
            # voice is choking the cores iRacing's physics thread needs (lag). ~1 or
            # GPU-bound = voice isn't the CPU hog. This is how we spot core contention.
            cores_used = cpu_s / max(gen_s, 0.01)
            _gpu = ""
            try:
                if torch.cuda.is_available():
                    _gpu = f"gpu {torch.cuda.memory_reserved() / 1e9:.2f}GB :: "
            except Exception:
                pass
            LOG.info(f"synth {gen_s:.2f}s for {audio_s:.2f}s (RTF {gen_s/audio_s:.2f}) :: "
                     f"cpu {cpu_s:.1f}s (~{cores_used:.1f} cores) :: {_gpu}[{voice} ex={_ex} cfg={_cfg}] {speak_text[:42]!r}")
        except Exception:
            pass
        # Periodic housekeeping so a long-running server does not creep to OOM.
        global _SYNTH_COUNT
        _SYNTH_COUNT += 1
        if _SYNTH_COUNT % 25 == 0:
            try:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return True, out_path
    except Exception as e:
        LOG.error(f"synthesis error: {e}")
        return False, str(e)


# ── HTTP handler ────────────────────────────────────────────────────────────
class _Handler(BaseHTTPRequestHandler):
    # 2026-10-17: socket timeout. Default None let idle/scanner connections hold
    # a file descriptor forever -> "Too many open files" on the pod.
    timeout = float(os.getenv("CHIEF_SOCKET_TIMEOUT_S", "15"))

    def log_message(self, *args):
        pass  # silence default request logging

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            # RunPod load-balancer health check: 204 = still loading (no traffic yet),
            # 200 = model loaded, warmed, voices prewarmed -> route requests here.
            # (the model only enters the pool AFTER warmup + prewarm, so a non-empty
            # pool or a busy synth slot = fully ready)
            ready = bool(_MODEL_READY) and bool(_POOL_SEEDED) and (
                _POOL.qsize() > 0 or _SYNTH_SLOT._value < _N_WORKERS)
            if ready:
                self._send(200, {"status": "ready"})
            else:
                self.send_response(204)   # 204 must carry no body
                self.end_headers()
            return
        if self.path == "/health":
            # 'engine' lets the app verify it's talking to the local Chatterbox
            # sidecar and not a stale/old (ElevenLabs) one that got mispackaged.
            self._send(200, {
                "status": "ready" if _MODEL_READY else "loading",
                "engine": "chatterbox",
                "ready": bool(_MODEL_READY),
            })
        else:
            self._send(404, {"error": "not found"})

    def _authorized(self) -> bool:
        want = os.getenv("CHIEF_TTS_KEY", "")
        if not want:
            return True
        got = self.headers.get("X-API-Key") or ""
        auth = self.headers.get("Authorization") or ""
        if not got and auth.lower().startswith("bearer "):
            got = auth[7:].strip()
        return got == want

    def do_POST(self):
        if self.path != "/synth":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:
            self._send(400, {"ok": False, "error": f"bad request: {e}"})
            return
        text = data.get("text", "")
        voice = (data.get("voice") or "chief")
        out_path = data.get("out_path", "")
        if not text:
            self._send(400, {"ok": False, "error": "text required"})
            return
        # Remote mode: no out_path -> synth to a temp file and RETURN the WAV bytes
        # (cloud/home server; the client saves them to its own cache).
        if not out_path:
            import tempfile
            global _BUSY_COUNT
            if not _SYNTH_SLOT.acquire(timeout=_QUEUE_WAIT_S):
                _BUSY_COUNT += 1
                LOG.warning(f"busy: no synth slot in {_QUEUE_WAIT_S:.0f}s -> 503 "
                            f"(busy #{_BUSY_COUNT}, threads={threading.active_count()})")
                self._send(503, {"ok": False, "error": "busy"})
                return
            try:
                fd, tmp = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                ok, result = _synthesize(text, tmp, voice)
            finally:
                _SYNTH_SLOT.release()
            if not ok:
                try: os.remove(tmp)
                except Exception: pass
                self._send(500, {"ok": False, "error": result})
                return
            try:
                with open(tmp, "rb") as f:
                    body = f.read()
            finally:
                try: os.remove(tmp)
                except Exception: pass
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # Local mode: write to the shared path (existing sidecar behavior).
        ok, result = _synthesize(text, out_path, voice)
        if ok:
            self._send(200, {"ok": True, "path": result})
        else:
            self._send(500, {"ok": False, "error": result})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.getenv("CHIEF_VOICE_PORT", "8765")))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--warm", action="store_true", help="load the model immediately")
    args = ap.parse_args()

    # Report the CPU picture up front so core contention is diagnosable: if torch
    # is set to use every core, a synth can saturate the CPU iRacing needs.
    try:
        _cores = os.cpu_count() or 0
        # CAP CPU THREADS. torch defaults high on many-core machines (16 on a
        # 24-core box); that oversubscribes and a single synth then spiked ~12
        # cores at RTF 3-14, starving iRacing (frame drops) AND delaying callouts.
        # A small pool cuts the CPU spike and usually IMPROVES RTF for this model.
        # Tunable per-machine via CHIEF_VOICE_THREADS (unset/0 = auto).
        try:
            _want = int(os.getenv("CHIEF_VOICE_THREADS") or "0")
        except Exception:
            _want = 0
        _thr = _want if _want > 0 else (max(2, min(6, _cores // 3)) if _cores else 4)
        try:
            torch.set_num_threads(int(_thr))
        except Exception:
            LOG.exception("set_num_threads failed")
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        _thr = torch.get_num_threads()
        LOG.info(f"host has {_cores} CPU cores; torch capped to {_thr} threads "
                 f"(set CHIEF_VOICE_THREADS to override)")
        # Optional CPU affinity: fence the sidecar to a subset of logical cores so
        # a synth physically cannot roam onto the cores iRacing needs. OFF by
        # default (pinning can backfire on Intel P/E-core layouts); enable per rig:
        #   CHIEF_VOICE_AFFINITY=auto   -> pin to the last _thr cores
        #   CHIEF_VOICE_AFFINITY=6      -> pin to the last 6 cores
        #   CHIEF_VOICE_AFFINITY=18-23  -> pin to that explicit core range
        _aff = (os.getenv("CHIEF_VOICE_AFFINITY") or "").strip().lower()
        if _aff and _aff not in ("off", "0", "none", "false"):
            try:
                import re as _re
                _all = list(range(_cores or 0))
                if _re.fullmatch(r"\d+-\d+", _aff):
                    _a, _b = (int(x) for x in _aff.split("-"))
                    _sel = [c for c in _all if _a <= c <= _b]
                elif _re.fullmatch(r"\d+", _aff):
                    _k = max(1, min(int(_aff), len(_all)))
                    _sel = _all[-_k:]
                else:  # auto/on/true/yes
                    _k = max(1, min(int(_thr), len(_all)))
                    _sel = _all[-_k:]
                if _sel:
                    _pinned = False
                    try:
                        import psutil  # type: ignore
                        psutil.Process().cpu_affinity(_sel)
                        _pinned = True
                    except Exception:
                        try:
                            import ctypes as _ct
                            _mask = 0
                            for _c in _sel:
                                _mask |= (1 << _c)
                            _h = _ct.windll.kernel32.GetCurrentProcess()
                            _pinned = bool(_ct.windll.kernel32.SetProcessAffinityMask(_h, _mask))
                        except Exception:
                            LOG.exception("affinity: kernel32 fallback failed")
                    LOG.info(f"voice affinity CHIEF_VOICE_AFFINITY={_aff} -> cores {_sel} "
                             f"({'pinned' if _pinned else 'FAILED'})")
            except Exception:
                LOG.exception("affinity setup failed")
        # Report the resolved device up front. Default is CPU so the voice engine
        # never fights iRacing for the GPU (races starved it to RTF 45-600x and
        # dropped sim frames to ~20fps). Set CHIEF_VOICE_DEVICE=cuda/auto to opt in.
        _dev = _resolve_device()
        _choice = (os.getenv("CHIEF_VOICE_DEVICE") or "cpu").strip().lower()
        if torch.cuda.is_available():
            _gp = torch.cuda.get_device_properties(0)
            LOG.info(f"GPU present: {_gp.name}, {_gp.total_memory / 1e9:.1f} GB VRAM "
                     f"(CHIEF_VOICE_DEVICE={_choice} -> running on {_dev.upper()})")
            if _dev == "cpu":
                LOG.info("voice on CPU by design — leaving the GPU entirely to iRacing")
        else:
            LOG.info(f"GPU: none (CUDA unavailable) — voice running on {_dev.upper()}")
    except Exception:
        pass

    # Warm the model in a background thread so /health reports loading->ready.
    if args.warm:
        threading.Thread(target=_seed_pool, daemon=True).start()
        if USE_TURBO and REGULAR_VOICES:
            threading.Thread(target=_load_regular, daemon=True).start()

    class _QuietServer(ThreadingHTTPServer):
        daemon_threads = True
        def handle_error(self, request, client_address):
            # The client hung up before its audio arrived (console restarted, request
            # abandoned). Harmless - log one line instead of a full traceback.
            e = sys.exc_info()[1]
            if isinstance(e, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
                LOG.info(f"client {client_address[0]} hung up before its audio was sent ({e.__class__.__name__})")
                return
            super().handle_error(request, client_address)
    srv = _QuietServer((args.host, args.port), _Handler)
    LOG.info(f"voice sidecar listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()