"""Speaking instead of typing: the page records the microphone, cuts the recording at the speaker's pauses and sends
each piece here (16 kHz mono, 16-bit PCM); this turns it into text.

The recognizer is NVIDIA's Parakeet TDT 0.6B v3 (25 European languages, with punctuation and capitals) through
onnx-asr. It runs on the processor (int8), so it takes none of the graphics card: 6 s of speech in 0.23 s on an
i9-14900KF (28 Nov). The model (0.67 GB) comes from Hugging Face the first time, into its usual cache, so on a PC where
another program already uses it, it is already there.

Without onnx-asr and onnxruntime (pip install onnx-asr onnxruntime) speech input is off and says so."""
import os
import re
import threading
import time

MODEL = "nemo-parakeet-tdt-0.6b-v3"
REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
FILES = ["*.int8.onnx", "config.json", "vocab.txt"]
NAME = "Parakeet TDT 0.6B v3"
RATE = 16000
MAX_S = 60                 # the most one piece may hold (the page cuts at pauses, and at 25 s without one)
THREADS = 8                # of the processor's; the engine's picture reader may want 16 at the same time
IDLE_S = 20 * 60           # unused this long, the model (about 1 GB of the PC's memory) is let go
# how to install the packages on this system (Windows' Python launcher, python3 elsewhere)
INSTALL = ("py" if os.name == "nt" else "python3") + " -m pip install onnx-asr onnxruntime"

_lock = threading.Lock()   # one recognition at a time (the model is not shared between threads)
_load_lock = threading.Lock()
_model = None
_used = 0.0
STATE = {"state": "off", "why": ""}


def available():
    """Whether the packages are installed: "" when they are, else what to install."""
    try:
        import numpy  # noqa: F401
        import onnx_asr  # noqa: F401
        import onnxruntime  # noqa: F401
        return ""
    except ImportError:
        return f"Speech input needs two Python packages: {INSTALL} (then restart Rapidli)"


def status():
    why = available()
    return {"available": not why, "state": "off" if why else STATE["state"], "why": why or STATE["why"], "model": NAME,
            "install": INSTALL}


def _path():
    """The model's folder: from the Hugging Face cache, downloaded into it the first time."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(REPO, local_files_only=True, allow_patterns=FILES)
    except Exception:
        pass
    STATE.update(state="loading", why=f"downloading {NAME} (0.7 GB, once)")
    return snapshot_download(REPO, allow_patterns=FILES)


def load():
    """Loads the model (a few seconds; the first time also its download). Returns it, or raises with the reason."""
    global _model, _used
    with _load_lock:
        if _model is not None:
            return _model
        why = available()
        if why:
            raise RuntimeError(why)
        STATE.update(state="loading", why=f"getting {NAME} ready")
        try:
            import numpy as np
            import onnx_asr
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = THREADS
            t = time.time()
            m = onnx_asr.load_model(MODEL, _path(), quantization="int8", providers=["CPUExecutionProvider"], sess_options=so)
            m.recognize(np.zeros(RATE, dtype=np.float32), sample_rate=RATE)       # (the first call is slow: done here)
            print(time.strftime("%H:%M:%S"), f"speech input: {NAME} ready on the processor in {time.time() - t:.1f} s", flush=True)
        except Exception as e:
            STATE.update(state="error", why=f"{NAME} could not be loaded: {e}"[:300])
            raise RuntimeError(STATE["why"])
        _model, _used = m, time.time()
        STATE.update(state="ready", why="")
        threading.Thread(target=_let_go, daemon=True).start()
        return m


def warm():
    """Starts loading in the background (the page asks as soon as the microphone button is pressed)."""
    if _model is None and not available() and STATE["state"] != "loading":
        STATE.update(state="loading", why=f"getting {NAME} ready")
        threading.Thread(target=lambda: _quiet(load), daemon=True).start()
    return status()


def _quiet(f):
    try:
        f()
    except Exception:
        pass


def _let_go():
    global _model
    while True:
        time.sleep(60)
        with _lock:
            if _model is not None and time.time() - _used > IDLE_S:
                _model = None
                STATE.update(state="off", why="")
                print(time.strftime("%H:%M:%S"), "speech input: model let go after", IDLE_S // 60, "minutes unused", flush=True)
                return


# Parakeet puts in question marks from how a sentence sounds; a question said flatly, or cut by a pause, can still end
# in a full stop. A sentence that opens the way questions do gets its question mark (English, and the most common
# openings in Czech, Slovak and German). Left alone: "What a day.", commands ("Do it now.", "Have a look."), and a
# question word with a comma after it, which opens a clause rather than a question ("When you are done, call me.").
_AUX = re.compile(r"(?i)^(?:is|are|am|was|were|does|did|can|could|would|should|will|shall|"
                  r"isn't|aren't|wasn't|weren't|doesn't|didn't|can't|couldn't|wouldn't|shouldn't|won't|haven't|hasn't|"
                  r"do you|do we|do they|do i|have you|have we|have they|has it|"
                  r"můžeš|můžete|môžeš|môžete|kannst|können|ist|sind)\b")
_WH = re.compile(r"(?i)^(?:what(?! a\b)|why|how(?! (?:nice|great|good|lovely|wonderful|cool|sad|funny)\b)|who|whom|whose|where|when|which|"
                 r"co|proč|jak|kdo|kde|kdy|který|která|které|čo|prečo|ako|kto|kedy|ktorý|ktorá|"
                 r"warum|wie|wer|wo|wann|welche|welcher)\b")
_SENT = re.compile(r"[^.!?…]+[.!?…]*")


def punctuate(text):
    """Full stops after sentences that open like questions become question marks."""
    out = []
    for s in _SENT.findall(text):
        body = s.strip()
        if body.endswith(".") and not body.endswith("..") and (_AUX.match(body) or (_WH.match(body) and "," not in body)):
            s = s.rstrip()[:-1] + "?" + s[len(s.rstrip()):]
        out.append(s)
    return "".join(out)


def transcribe(pcm):
    """The text in a piece of speech: pcm is 16 kHz mono 16-bit little-endian. Raises ValueError for a bad piece and
    RuntimeError when the recognizer cannot run."""
    global _used
    if len(pcm) % 2:
        raise ValueError("the audio is not 16-bit samples")
    if len(pcm) > MAX_S * RATE * 2:
        raise ValueError(f"a piece of speech may last {MAX_S} s at most")
    if len(pcm) // 2 < RATE // 10:
        return ""
    m = load()                     # (raises with what to install when the packages are missing)
    import numpy as np
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    with _lock:
        _used = time.time()
        return punctuate((m.recognize(audio, sample_rate=RATE) or "").strip())
