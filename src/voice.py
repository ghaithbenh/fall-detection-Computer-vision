"""Optional voice check for a suspected fall.

The fall state machine in :mod:`src.fall_logic` stays audio-free. When it
enters ``CHECKING``, the caller runs :func:`check_person` and passes the
result to :meth:`src.fall_logic.FallDetector.resolve_check`:

1. speak "Are you okay?" with text-to-speech,
2. record 5 seconds from the microphone,
3. transcribe the answer with faster-whisper (tiny.en model),
4. classify it with a few keywords.

A fine/ok answer cancels the alert. Help, a negative answer, silence or a
technical failure counts as no answer and raises the alert.

The heavy dependencies are optional and imported lazily, so importing this
module (and running the rest of the project) works without them:

    pip install faster-whisper sounddevice pyttsx3

On Linux, pyttsx3 also needs the eSpeak NG system package. When the
``espeak-ng`` command is available it is used directly, which avoids
pyttsx3's audio loop entirely; pyttsx3 remains the fallback:

    sudo pacman -S espeak-ng        # Arch / Omarchy
    sudo apt install espeak-ng      # Debian / Ubuntu

Test the prompt on its own with::

    python -m src.voice
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Iterable

import numpy as np

QUESTION = "Are you okay?"
RECORD_SECONDS = 5.0
SAMPLE_RATE = 16_000
MODEL_SIZE = "tiny.en"
SPEAK_RATE = 165
SPEAK_TIMEOUT_S = 30.0

# Word-boundary patterns so "no" does not match "know" and "ok" does not
# match "broke". Negative words are checked first, so "no, I'm fine" is
# treated conservatively as a request for help.
AFFIRMATIVE_WORDS = (
    "fine",
    "ok",
    "okay",
    "alright",
    "all right",
    "good",
    "well",
    "yes",
    "yeah",
    "yep",
)
NEGATIVE_WORDS = (
    "help",
    "no",
    "not",
    "hurt",
    "pain",
    "painful",
    "emergency",
    "ambulance",
    "cannot",
    "can't",
    "don't",
    "bad",
    "worse",
)

_OPTIONAL_MODULES = ("faster_whisper", "sounddevice", "pyttsx3")
_PIP_NAMES = {
    "faster_whisper": "faster-whisper",
    "sounddevice": "sounddevice",
    "pyttsx3": "pyttsx3",
}
_ESPEAK_LIBRARY_PATHS = (
    "/usr/lib/libespeak-ng.so.1",
    "/usr/local/lib/libespeak-ng.so.1",
    "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
    "/usr/lib/libespeak.so.1",
    "/usr/local/lib/libespeak.so.1",
    "/usr/lib/x86_64-linux-gnu/libespeak.so.1",
)
_TTS_LOCK = threading.Lock()
_PYTTSX3_ENGINE = None


class Answer(str, Enum):
    """What the person's answer means for the alert."""

    OK = "ok"
    HELP = "help"
    UNKNOWN = "unknown"


class VoiceUnavailable(RuntimeError):
    """Raised when a voice dependency is missing or the engine fails."""


@dataclass(frozen=True)
class VoiceResult:
    """Outcome of one question/record/transcribe/classify cycle."""

    answer: Answer
    transcript: str = ""
    error: str | None = None

    @property
    def okay(self) -> bool:
        """True only for a clear fine/ok answer with no technical error."""
        return self.answer is Answer.OK and self.error is None


def _compile(words: Iterable[str]) -> re.Pattern[str]:
    joined = "|".join(re.escape(word) for word in words)
    return re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)


_AFFIRMATIVE_RE = _compile(AFFIRMATIVE_WORDS)
_NEGATIVE_RE = _compile(NEGATIVE_WORDS)

# The TTS prompt itself contains "okay"; drop it in case the microphone
# hears the end of the question and Whisper transcribes it as the answer.
_PROMPT_ECHO_RE = re.compile(
    r"\b(?:are|r)\s+you\s+(?:okay|ok)\b[?.!,]*", re.IGNORECASE
)


def _tts_cli() -> str | None:
    """Path to the eSpeak command-line tool, if this platform has one."""
    if not sys.platform.startswith("linux"):
        return None
    for name in ("espeak-ng", "espeak"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _espeak_library() -> str | None:
    """Path or soname of the eSpeak shared library, if present."""
    if not sys.platform.startswith("linux"):
        return None
    for name in ("espeak-ng", "espeak"):
        try:
            found = ctypes.util.find_library(name)
        except Exception:  # noqa: BLE001 - find_library can fail on odd setups
            found = None
        if found:
            return found
    for path in _ESPEAK_LIBRARY_PATHS:
        if os.path.exists(path):
            return path
    return None


def tts_available() -> bool:
    """True when a text-to-speech engine is installed."""
    if sys.platform.startswith("linux"):
        return _tts_cli() is not None or _espeak_library() is not None
    return True  # pyttsx3 uses SAPI5 / NSSpeechSynthesizer there


def missing_dependencies() -> list[str]:
    """Optional packages or system engines that are not installed."""
    missing: list[str] = []
    cli_tts = _tts_cli() is not None
    for name in _OPTIONAL_MODULES:
        if name == "pyttsx3" and cli_tts:
            # The eSpeak CLI covers TTS on Linux, so pyttsx3 is optional.
            continue
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    if not tts_available():
        missing.append("espeak-ng")
    return missing


def is_available() -> bool:
    """True when TTS, microphone and transcription are all installed."""
    return not missing_dependencies()


def _linux_espeak_hint() -> str:
    """Package-manager command for eSpeak NG on the current distro."""
    if os.path.exists("/etc/arch-release"):
        return "sudo pacman -S espeak-ng"
    if os.path.exists("/etc/debian_version"):
        return "sudo apt install espeak-ng"
    if os.path.exists("/etc/fedora-release"):
        return "sudo dnf install espeak-ng"
    return "install eSpeak NG with your package manager"


def install_hint(missing: Iterable[str] | None = None) -> str:
    """Human-readable install commands for the missing voice pieces."""
    names = list(missing_dependencies() if missing is None else missing)
    hints: list[str] = []
    pip_names = [
        _PIP_NAMES.get(name, name)
        for name in names
        if name in _OPTIONAL_MODULES
    ]
    if pip_names:
        hints.append("pip install " + " ".join(pip_names))
    if "espeak-ng" in names:
        if sys.platform.startswith("linux"):
            hints.append("eSpeak NG: " + _linux_espeak_hint())
        elif sys.platform == "darwin":
            hints.append("eSpeak NG: brew install espeak-ng")
        else:
            hints.append("install eSpeak NG")
    return " | ".join(hints)


def classify_answer(text: str | None) -> Answer:
    """Map a transcript to OK, HELP or UNKNOWN using keywords.

    ``UNKNOWN`` covers an empty transcript, silence and anything without a
    recognised keyword; the caller treats it like "no answer" and alerts.
    """
    if text is None:
        return Answer.UNKNOWN
    normalized = " ".join(text.lower().split())
    if not normalized:
        return Answer.UNKNOWN
    if _NEGATIVE_RE.search(normalized):
        return Answer.HELP
    if _AFFIRMATIVE_RE.search(normalized):
        return Answer.OK
    return Answer.UNKNOWN


def _preload_espeak() -> None:
    """Load eSpeak from an absolute path so pyttsx3 can find it."""
    lib = _espeak_library()
    if lib and os.path.isabs(lib):
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _get_pyttsx3_engine():
    """Create (once) and return the pyttsx3 engine."""
    global _PYTTSX3_ENGINE
    if _PYTTSX3_ENGINE is None:
        try:
            import pyttsx3
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise VoiceUnavailable("pyttsx3 is not installed") from exc
        _preload_espeak()
        engine = pyttsx3.init()
        engine.setProperty("rate", SPEAK_RATE)
        _PYTTSX3_ENGINE = engine
    return _PYTTSX3_ENGINE


def speak(text: str = QUESTION) -> None:
    """Say ``text`` out loud (eSpeak CLI on Linux, pyttsx3 elsewhere)."""
    global _PYTTSX3_ENGINE
    with _TTS_LOCK:
        cli = _tts_cli()
        if cli is not None:
            completed = subprocess.run(
                [cli, "-s", str(SPEAK_RATE), text],
                capture_output=True,
                text=True,
                timeout=SPEAK_TIMEOUT_S,
                check=False,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip()
                message = f"eSpeak failed (exit {completed.returncode})"
                if detail:
                    message += f": {detail}"
                raise VoiceUnavailable(message)
            return

        engine = _get_pyttsx3_engine()
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception:
            # Let the next call build a fresh engine after a driver error.
            _PYTTSX3_ENGINE = None
            raise


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Linear resampling, enough for 16 kHz speech recognition."""
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.size / float(source_rate)
    target_size = max(1, int(round(duration * target_rate)))
    old_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    new_x = np.linspace(0.0, duration, num=target_size, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def record(
    seconds: float = RECORD_SECONDS,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Record mono float32 audio from the default microphone."""
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise VoiceUnavailable("sounddevice is not installed") from exc

    frames = max(1, int(seconds * sample_rate))
    try:
        audio = sd.rec(
            frames, samplerate=sample_rate, channels=1, dtype="float32"
        )
        sd.wait()
    except Exception:  # noqa: BLE001 - try the device's native rate
        info = sd.query_devices(kind="input")
        native_rate = int(round(float(info["default_samplerate"])))
        frames = max(1, int(seconds * native_rate))
        audio = sd.rec(
            frames, samplerate=native_rate, channels=1, dtype="float32"
        )
        sd.wait()
        return _resample(
            np.asarray(audio, dtype=np.float32).reshape(-1),
            native_rate,
            sample_rate,
        )

    return np.asarray(audio, dtype=np.float32).reshape(-1)


@lru_cache(maxsize=2)
def _load_model(model_size: str = MODEL_SIZE):
    """Load (and cache) the faster-whisper model on the CPU."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise VoiceUnavailable("faster-whisper is not installed") from exc
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(
    audio: np.ndarray,
    model_size: str = MODEL_SIZE,
    language: str | None = "en",
) -> str:
    """Transcribe 16 kHz mono audio with faster-whisper."""
    model = _load_model(model_size)
    segments, _info = model.transcribe(
        np.asarray(audio, dtype=np.float32).reshape(-1),
        language=language,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def _strip_prompt_echo(transcript: str) -> str:
    """Remove the spoken question from a transcript, keeping the answer."""
    return " ".join(_PROMPT_ECHO_RE.sub(" ", transcript).split())


def check_person(
    seconds: float = RECORD_SECONDS,
    question: str = QUESTION,
    sample_rate: int = SAMPLE_RATE,
    model_size: str = MODEL_SIZE,
    language: str | None = "en",
    post_speak_delay: float = 0.3,
) -> VoiceResult:
    """Ask, record, transcribe and classify one answer.

    Never raises for a missing package, microphone or model: the result is
    ``UNKNOWN`` with an ``error`` string, which the caller treats as no
    answer and therefore as an alert.
    """
    missing = missing_dependencies()
    if missing:
        error = "missing voice dependencies: " + ", ".join(missing)
        hint = install_hint(missing)
        if hint:
            error += f" ({hint})"
        return VoiceResult(Answer.UNKNOWN, error=error)

    try:
        speak(question)
        if post_speak_delay > 0:
            time.sleep(post_speak_delay)
        audio = record(seconds, sample_rate)
        transcript = transcribe(audio, model_size, language)
    except Exception as exc:  # noqa: BLE001 - report, never crash the app
        return VoiceResult(Answer.UNKNOWN, error=str(exc))

    transcript = _strip_prompt_echo(transcript)
    return VoiceResult(classify_answer(transcript), transcript=transcript)


def main() -> int:
    """Standalone microphone test: ``python -m src.voice``."""
    missing = missing_dependencies()
    if missing:
        print("Voice check is missing dependencies.")
        hint = install_hint(missing)
        if hint:
            print("Install with: " + hint)
        print("Missing: " + ", ".join(missing))
        return 1

    print(f'Asking "{QUESTION}" and recording {RECORD_SECONDS:.0f} s ...')
    result = check_person()
    print(f"Answer: {result.answer.value}")
    print(f"Transcript: {result.transcript!r}")
    if result.error:
        print(f"Error: {result.error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
