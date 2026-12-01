"""Tests for the optional voice check (no audio or model needed)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.voice import (
    Answer,
    VoiceResult,
    VoiceUnavailable,
    _strip_prompt_echo,
    check_person,
    classify_answer,
    install_hint,
    is_available,
    missing_dependencies,
    speak,
)


class ClassifyAnswerTests(unittest.TestCase):
    def test_affirmative_answers_cancel_the_alert(self) -> None:
        for text in (
            "I'm fine",
            "fine",
            "ok",
            "OK",
            "okay",
            "I am okay",
            "yes",
            "yeah",
            "I'm good",
            "alright",
            "all right",
        ):
            self.assertIs(classify_answer(text), Answer.OK, text)

    def test_help_and_negative_answers_raise_the_alert(self) -> None:
        for text in (
            "help",
            "help me",
            "I need help",
            "call an ambulance",
            "I'm in pain",
            "I can't get up",
            "no",
            "I'm not okay",
            "I don't feel well",
            "I don't know",
        ):
            self.assertIs(classify_answer(text), Answer.HELP, text)

    def test_silence_or_unrecognised_speech_is_unknown(self) -> None:
        for text in ("", "   ", None, "mmm"):
            self.assertIs(classify_answer(text), Answer.UNKNOWN, text)

    def test_negative_words_win(self) -> None:
        self.assertIs(classify_answer("No, I'm fine"), Answer.HELP)
        self.assertIs(classify_answer("I'm fine but I need help"), Answer.HELP)

    def test_case_and_punctuation(self) -> None:
        self.assertIs(classify_answer("OKAY!"), Answer.OK)
        self.assertIs(classify_answer("Help!!"), Answer.HELP)

    def test_word_boundaries(self) -> None:
        # "no" in "know" and "ok" in "broke" must not match.
        self.assertIs(classify_answer("I know"), Answer.UNKNOWN)
        self.assertIs(classify_answer("I broke a cup"), Answer.UNKNOWN)


class VoiceResultTests(unittest.TestCase):
    def test_okay_only_for_ok_without_error(self) -> None:
        self.assertTrue(VoiceResult(Answer.OK).okay)
        self.assertFalse(VoiceResult(Answer.HELP).okay)
        self.assertFalse(VoiceResult(Answer.UNKNOWN).okay)
        self.assertFalse(VoiceResult(Answer.OK, error="microphone failed").okay)


class PromptEchoTests(unittest.TestCase):
    def test_question_is_removed_from_the_transcript(self) -> None:
        self.assertEqual(
            _strip_prompt_echo("Are you okay? I'm fine"), "I'm fine"
        )
        self.assertEqual(_strip_prompt_echo("Are you OK?"), "")
        self.assertEqual(
            _strip_prompt_echo("are you okay, help me"), "help me"
        )


class DependencyTests(unittest.TestCase):
    def test_missing_espeak_is_reported_on_linux(self) -> None:
        with (
            patch("src.voice.sys.platform", "linux"),
            patch("src.voice._tts_cli", return_value=None),
            patch("src.voice._espeak_library", return_value=None),
            patch("src.voice.importlib.util.find_spec", return_value=object()),
        ):
            self.assertIn("espeak-ng", missing_dependencies())
            self.assertFalse(is_available())

    def test_espeak_cli_makes_pyttsx3_optional(self) -> None:
        def fake_find_spec(name: str):
            return object() if name in ("faster_whisper", "sounddevice") else None

        with (
            patch("src.voice.sys.platform", "linux"),
            patch("src.voice._tts_cli", return_value="/usr/bin/espeak-ng"),
            patch("src.voice._espeak_library", return_value=None),
            patch(
                "src.voice.importlib.util.find_spec",
                side_effect=fake_find_spec,
            ),
        ):
            self.assertEqual(missing_dependencies(), [])

    def test_install_hint_mentions_the_system_package(self) -> None:
        with (
            patch("src.voice.sys.platform", "linux"),
            patch(
                "src.voice._linux_espeak_hint",
                return_value="sudo pacman -S espeak-ng",
            ),
        ):
            hint = install_hint(["espeak-ng"])
        self.assertIn("espeak-ng", hint)
        self.assertIn("pacman", hint)


class SpeakTests(unittest.TestCase):
    def test_linux_uses_the_espeak_cli(self) -> None:
        completed = MagicMock(returncode=0, stdout="", stderr="")
        with (
            patch("src.voice._tts_cli", return_value="/usr/bin/espeak-ng"),
            patch("src.voice.subprocess.run", return_value=completed) as run,
        ):
            speak("hello")
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[0], "/usr/bin/espeak-ng")
        self.assertIn("hello", command)

    def test_cli_failure_is_reported(self) -> None:
        completed = MagicMock(returncode=1, stdout="", stderr="no audio device")
        with (
            patch("src.voice._tts_cli", return_value="/usr/bin/espeak-ng"),
            patch("src.voice.subprocess.run", return_value=completed),
        ):
            with self.assertRaises(VoiceUnavailable) as ctx:
                speak("hello")
        self.assertIn("no audio device", str(ctx.exception))

    def test_pyttsx3_fallback_is_used_without_the_cli(self) -> None:
        engine = MagicMock()
        with (
            patch("src.voice._tts_cli", return_value=None),
            patch("src.voice._get_pyttsx3_engine", return_value=engine),
        ):
            speak("hello")
        engine.say.assert_called_once_with("hello")
        engine.runAndWait.assert_called_once()


class CheckPersonTests(unittest.TestCase):
    def test_missing_packages_are_treated_as_no_answer(self) -> None:
        with patch(
            "src.voice.missing_dependencies",
            return_value=["faster_whisper"],
        ):
            result = check_person()
        self.assertIs(result.answer, Answer.UNKNOWN)
        self.assertFalse(result.okay)
        self.assertIn("faster_whisper", result.error or "")

    def test_missing_system_engine_is_treated_as_no_answer(self) -> None:
        with patch(
            "src.voice.missing_dependencies",
            return_value=["espeak-ng"],
        ):
            result = check_person()
        self.assertIs(result.answer, Answer.UNKNOWN)
        self.assertFalse(result.okay)
        self.assertIn("espeak-ng", result.error or "")

    def _run_with_transcript(self, transcript: str) -> VoiceResult:
        with (
            patch("src.voice.missing_dependencies", return_value=[]),
            patch("src.voice.speak"),
            patch(
                "src.voice.record",
                return_value=np.zeros(16_000, dtype=np.float32),
            ),
            patch("src.voice.transcribe", return_value=transcript),
        ):
            return check_person(post_speak_delay=0.0)

    def test_fine_answer_is_okay_and_echo_is_removed(self) -> None:
        result = self._run_with_transcript("Are you okay? I'm fine")
        self.assertIs(result.answer, Answer.OK)
        self.assertTrue(result.okay)
        self.assertEqual(result.transcript, "I'm fine")

    def test_empty_transcript_is_not_okay(self) -> None:
        result = self._run_with_transcript("")
        self.assertIs(result.answer, Answer.UNKNOWN)
        self.assertFalse(result.okay)


if __name__ == "__main__":
    unittest.main()
