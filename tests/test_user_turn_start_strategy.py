#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
import warnings
from unittest.mock import Mock

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
    UserBackchannelFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start import (
    BaseUserTurnStartStrategy,
    ExternalUserTurnStartStrategy,
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_start.barge_in_words import ACKNOWLEDGEMENT_TOKENS, INTERRUPTION_TOKENS
from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams
from tests.frame_processor_helpers import frame_processor_setup


class TestMinWordsInterruptionStrategy(unittest.IsolatedAsyncioTestCase):
    async def _listen(self, strategy):
        events = {"turns": [], "frames": [], "resets": 0}

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            events["turns"].append(params)

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            events["frames"].append(frame)

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            events["resets"] += 1

        return events

    async def test_bot_speaking_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None
        start_params = []

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True
            start_params.append(params)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)
        self.assertTrue(start_params[0].enable_interruptions)

        # A new turn starts; the strategy re-arms.
        should_start = None
        await strategy.handle_user_turn_started()

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)
        self.assertTrue(start_params[1].enable_interruptions)

    async def test_short_speech_is_kept_and_started_after_bot_stops(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2, ack_tokens=ACKNOWLEDGEMENT_TOKENS)
        events = await self._listen(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text="555-0142", user_id="cat", timestamp="now")
        )

        self.assertEqual(events["turns"], [])
        self.assertEqual(events["resets"], 0)

        await strategy.process_frame(BotStoppedSpeakingFrame())

        self.assertEqual(len(events["turns"]), 1)
        self.assertFalse(events["turns"][0].enable_interruptions)
        self.assertTrue(events["turns"][0].user_speech_ended)

    async def test_bot_speaking_singlw_words(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=3)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="One", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Two", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Three", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

    async def test_bot_speaking_interim_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertFalse(should_start)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_speaking_all_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_not_speaking_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(TranscriptionFrame(text="Hello", user_id="cat", timestamp=""))
        self.assertTrue(should_start)

    async def test_bot_not_speaking_interim_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_acknowledgements_do_not_stop_the_bot_and_are_kept(self):
        from pipecat.turns.user_start.barge_in_words import (
            ACKNOWLEDGEMENT_TOKENS,
            INTERRUPTION_TOKENS,
        )

        for text in (
            "Yeah, yeah!",
            "uh-huh",
            "mm hmm",
            "okay okay",
            "네네",
            "아 네",
            "음...",
            "어",
        ):
            with self.subTest(text=text):
                strategy = MinWordsUserTurnStartStrategy(
                    min_words=2,
                    ack_tokens=ACKNOWLEDGEMENT_TOKENS,
                    interrupt_tokens=INTERRUPTION_TOKENS,
                )
                events = await self._listen(strategy)
                await strategy.process_frame(BotStartedSpeakingFrame())
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )

                self.assertEqual(events["turns"], [])
                self.assertIsInstance(events["frames"][0], UserBackchannelFrame)
                self.assertEqual(events["frames"][0].text, text)
                self.assertEqual(events["resets"], 0)
                self.assertEqual(
                    strategy.last_decision,
                    {"words": 0, "class": "backchannel", "bot_active": True},
                )
                await strategy.process_frame(BotStoppedSpeakingFrame())
                self.assertEqual(len(events["turns"]), 1)
                self.assertTrue(strategy.over_bot)

    async def test_leading_interrupt_tokens_bypass_word_threshold_in_both_languages(self):
        from pipecat.turns.user_start.barge_in_words import (
            ACKNOWLEDGEMENT_TOKENS,
            INTERRUPTION_TOKENS,
        )

        for text in (
            "stop",
            "wait",
            "hold on",
            "sorry",
            "잠깐",
            "잠깐만요",
            "아니 잠깐",
            "no",
            "hang on",
            "hold up",
            "one second",
            "just a second",
            "excuse me",
            "pause",
            "잠깐만",
            "잠깐요",
            "잠시만",
            "잠시만요",
            "그만",
            "그만요",
            "아니요",
            "아뇨",
            "저기요",
        ):
            with self.subTest(text=text):
                strategy = MinWordsUserTurnStartStrategy(
                    min_words=3,
                    ack_tokens=ACKNOWLEDGEMENT_TOKENS,
                    interrupt_tokens=INTERRUPTION_TOKENS,
                )
                events = await self._listen(strategy)
                await strategy.process_frame(BotStartedSpeakingFrame())
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )

                self.assertEqual(len(events["turns"]), 1)
                self.assertEqual(strategy.last_decision["class"], "interrupt")
                self.assertTrue(strategy.last_decision["bot_active"])

    async def test_only_words_outside_acknowledgements_count_toward_threshold(self):
        from pipecat.turns.user_start.barge_in_words import (
            ACKNOWLEDGEMENT_TOKENS,
            INTERRUPTION_TOKENS,
        )

        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            ack_tokens=ACKNOWLEDGEMENT_TOKENS,
            interrupt_tokens=INTERRUPTION_TOKENS,
        )
        events = await self._listen(strategy)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text="yeah yeah stop", user_id="cat", timestamp="now")
        )

        self.assertEqual(events["turns"], [])
        self.assertEqual(strategy.last_decision["words"], 1)
        await strategy.process_frame(
            TranscriptionFrame(text="yeah yeah stop now", user_id="cat", timestamp="now")
        )
        self.assertEqual(len(events["turns"]), 1)
        self.assertEqual(strategy.last_decision["words"], 2)

    async def test_lone_yes_and_korean_confirmations_keep_count_rule(self):
        from pipecat.turns.user_start.barge_in_words import (
            ACKNOWLEDGEMENT_TOKENS,
            INTERRUPTION_TOKENS,
        )

        for text in ("yes", "네", "예"):
            with self.subTest(text=text):
                strategy = MinWordsUserTurnStartStrategy(
                    min_words=2,
                    ack_tokens=ACKNOWLEDGEMENT_TOKENS,
                    interrupt_tokens=INTERRUPTION_TOKENS,
                )
                events = await self._listen(strategy)
                await strategy.process_frame(BotStartedSpeakingFrame())
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )
                self.assertEqual(events["turns"], [])
                self.assertEqual(events["frames"], [])
                self.assertEqual(strategy.last_decision["class"], "speech")
                self.assertEqual(strategy.last_decision["words"], 1)

                await strategy.process_frame(BotStoppedSpeakingFrame())
                self.assertEqual(len(events["turns"]), 1)
                await strategy.handle_user_turn_started()
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )
                self.assertEqual(len(events["turns"]), 2)

    async def test_filler_said_into_silence_is_a_turn_and_keeps_its_words(self):
        for text in ("um", "uh", "음...", "어."):
            with self.subTest(text=text):
                strategy = MinWordsUserTurnStartStrategy(
                    min_words=2,
                    ack_tokens=ACKNOWLEDGEMENT_TOKENS,
                    interrupt_tokens=INTERRUPTION_TOKENS,
                )
                events = await self._listen(strategy)
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )

                self.assertEqual(len(events["turns"]), 1)
                self.assertEqual(events["resets"], 0)
                self.assertFalse(strategy.last_decision["bot_active"])

    async def test_filler_only_text_does_not_stop_the_bot_and_is_kept(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)
        events = await self._listen(strategy)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="um", user_id="cat", timestamp="now"))

        self.assertEqual(events["turns"], [])
        self.assertEqual(events["resets"], 0)
        self.assertEqual(strategy.last_decision["class"], "filler")
        await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(len(events["turns"]), 1)

    async def test_fillers_alone_never_stop_the_bot(self):
        for text in ("um um", "uh uh um", "음 어"):
            with self.subTest(text=text):
                strategy = MinWordsUserTurnStartStrategy(
                    min_words=2, ack_tokens=ACKNOWLEDGEMENT_TOKENS
                )
                events = await self._listen(strategy)
                await strategy.process_frame(BotStartedSpeakingFrame())
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )
                self.assertEqual(events["turns"], [])

    async def test_a_turn_still_being_spoken_when_the_bot_ends_is_not_over_it(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)
        events = await self._listen(strategy)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="네", user_id="cat", timestamp="now"))
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(BotStoppedSpeakingFrame())

        self.assertEqual(len(events["turns"]), 1)
        self.assertFalse(strategy.over_bot)

    async def test_all_filter_rules_remain_off_by_default(self):
        for text, bot_active, expected_start in (
            ("yeah yeah", True, True),
            ("네 네", True, True),
            ("stop", True, False),
            ("잠깐", True, False),
            ("um", False, True),
            ("음", False, True),
        ):
            with self.subTest(text=text, bot_active=bot_active):
                strategy = MinWordsUserTurnStartStrategy(min_words=2)
                events = await self._listen(strategy)
                if bot_active:
                    await strategy.process_frame(BotStartedSpeakingFrame())
                await strategy.process_frame(
                    TranscriptionFrame(text=text, user_id="cat", timestamp="now")
                )

                self.assertEqual(bool(events["turns"]), expected_start)
                self.assertEqual(events["frames"], [])


class TestVADUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_vad_strategy(self):
        strategy = VADUserTurnStartStrategy()

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertTrue(should_start)


class TestTranscriptionUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_transcription_strategy(self):
        strategy = TranscriptionUserTurnStartStrategy()

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        self.assertTrue(should_start)


class TestExternalUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def _capture_params(self, strategy):
        captured = []

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            captured.append(params)

        return captured

    async def test_external_strategy(self):
        strategy = ExternalUserTurnStartStrategy()
        captured = await self._capture_params(strategy)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertFalse(captured)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertTrue(captured)

    async def test_proposal_starts_the_turn_with_emission_enabled(self):
        strategy = ExternalUserTurnStartStrategy()
        captured = await self._capture_params(strategy)

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        self.assertEqual(len(captured), 1)
        self.assertTrue(captured[0].enable_user_speaking_frames)
        self.assertTrue(captured[0].enable_interruptions)

    async def test_real_turn_frame_starts_the_turn_with_emission_suppressed(self):
        strategy = ExternalUserTurnStartStrategy()
        captured = await self._capture_params(strategy)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertEqual(len(captured), 1)
        self.assertFalse(captured[0].enable_user_speaking_frames)
        self.assertFalse(captured[0].enable_interruptions)

    async def test_configured_flags_apply_to_proposals_only(self):
        """Construction settings shape the decide path; the adopt path always suppresses."""
        strategy = ExternalUserTurnStartStrategy(enable_interruptions=False)
        captured = await self._capture_params(strategy)

        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        self.assertFalse(captured[0].enable_interruptions)
        self.assertTrue(captured[0].enable_user_speaking_frames)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertFalse(captured[1].enable_interruptions)
        self.assertFalse(captured[1].enable_user_speaking_frames)


class TestBaseUserTurnStartStrategyDeprecations(unittest.IsolatedAsyncioTestCase):
    async def _capture_params(self, strategy):
        captured = []

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            captured.append(params)

        return captured

    async def test_enable_user_speaking_frames_warns(self):
        with self.assertWarns(DeprecationWarning) as caught:
            BaseUserTurnStartStrategy(enable_user_speaking_frames=False)
        self.assertIn("enable_user_speaking_frames", str(caught.warning))

    async def test_enable_user_speaking_frames_applies(self):
        with self.assertWarns(DeprecationWarning):
            strategy = BaseUserTurnStartStrategy(enable_user_speaking_frames=False)
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_started()
        self.assertFalse(captured[0].enable_user_speaking_frames)

    async def test_omitting_enable_user_speaking_frames_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            strategy = BaseUserTurnStartStrategy()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_started()
        self.assertTrue(captured[0].enable_user_speaking_frames)

    async def test_an_override_of_the_deprecated_trigger_still_gets_reports(self):
        with self.assertWarns(DeprecationWarning):

            class OldStartStrategy(BaseUserTurnStartStrategy):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                async def trigger_user_turn_started(self, **kwargs):
                    self.calls += 1
                    await super().trigger_user_turn_started(**kwargs)

        strategy = OldStartStrategy()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_started(enable_interruptions=False)

        self.assertEqual(strategy.calls, 1)
        self.assertEqual([p.enable_interruptions for p in captured], [False])

    async def test_a_half_migrated_override_reports_once(self):
        """An override of the old method that calls the new one through super()."""
        with self.assertWarns(DeprecationWarning):

            class HalfMigrated(BaseUserTurnStartStrategy):
                def __init__(self):
                    super().__init__()
                    self.calls = 0

                async def trigger_user_turn_started(self, **kwargs):
                    self.calls += 1
                    await super().report_user_turn_started(**kwargs)

        strategy = HalfMigrated()
        captured = await self._capture_params(strategy)

        await strategy.report_user_turn_started(enable_interruptions=False)

        self.assertEqual(strategy.calls, 1)
        self.assertEqual([p.enable_interruptions for p in captured], [False])


if __name__ == "__main__":
    unittest.main()
