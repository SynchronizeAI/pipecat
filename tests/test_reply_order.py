#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A word-timed reply queued behind speech still playing, through the real transport."""

import asyncio
import unittest
from dataclasses import dataclass

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UninterruptibleFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.mock_transport import MockOutputTransport
from pipecat.tests.mock_tts_service import MockTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

REPLY = "확인해 볼게요."


@dataclass
class _Kept(TextFrame, UninterruptibleFrame):
    """A timed frame an interruption keeps."""


class _Voice(MockTTSService):
    """A voice that times its words: the last one starts well before its audio ends."""

    def __init__(self):
        super().__init__(
            mock_audio_duration_ms=1000,
            chunk_size=3200,
            frame_delay=0.001,
            pause_frame_processing=False,
            push_text_frames=False,
        )

    async def run_tts(self, text, context_id):
        await self.add_word_timestamps([("확인해", 0.0), ("볼게요.", 0.2)], context_id)
        async for frame in super().run_tts(text, context_id):
            yield frame


class _Transport(MockOutputTransport):
    """Plays audio in real time."""

    async def write_audio_frame(self, frame):
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)
        return await super().write_audio_frame(frame)


class TestReplyQueuedBehindSpeech(unittest.IsolatedAsyncioTestCase):
    async def _run(self, *after_text, end=True):
        """Play a filler, queue a reply behind it, and collect what happened."""
        happened = []

        class _Llm(FrameProcessor):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, LLMContextFrame):
                    happened.append("request")
                    return
                if isinstance(frame, BotStoppedSpeakingFrame):
                    happened.append("audio stopped")
                await self.push_frame(frame, direction)

        user, assistant = LLMContextAggregatorPair(
            LLMContext(),
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[MinWordsUserTurnStartStrategy(min_words=2)],
                    stop=[ExternalUserTurnStopStrategy(wait_for_transcript=False)],
                ),
            ),
        )

        @assistant.event_handler("on_assistant_turn_stopped")
        async def _written(aggregator, message):
            happened.append(f"written: {message.content}")

        frames = [
            TTSSpeakFrame("잠시만요.", append_to_context=False),
            SleepFrame(0.3),
            LLMFullResponseStartFrame(),
            LLMTextFrame(REPLY),
            *after_text,
        ]
        await run_test(
            Pipeline(
                [
                    user,
                    _Llm(),
                    _Voice(),
                    _Transport(params=TransportParams(audio_out_enabled=True)),
                    assistant,
                ]
            ),
            frames_to_send=[*frames, SleepFrame(3)],
        )
        return happened

    async def test_an_owed_tool_result_is_asked_once_when_the_audio_stops(self):
        call = {"function_name": "look_up", "tool_call_id": "1", "arguments": {}}
        happened = await self._run(
            FunctionCallsStartedFrame(
                function_calls=[FunctionCallFromLLM(context=LLMContext(), **call)]
            ),
            FunctionCallInProgressFrame(cancel_on_interruption=False, **call),
            FunctionCallResultFrame(result={"free": True}, run_llm=True, **call),
            LLMFullResponseEndFrame(),
        )

        self.assertEqual(happened.count("request"), 1, happened)
        self.assertLess(happened.index("audio stopped"), happened.index("request"), happened)

    async def test_the_reply_is_written_and_words_over_it_are_answered(self):
        happened = await self._run(
            LLMFullResponseEndFrame(),
            SleepFrame(1.0),  # the caller speaks while the reply itself plays
            TranscriptionFrame(text="네", user_id="", timestamp="now"),
            UserStoppedSpeakingFrame(),
        )

        self.assertEqual(happened.count("request"), 1, happened)
        self.assertLess(happened.index(f"written: {REPLY}"), happened.index("request"), happened)

    async def test_an_interruption_that_drops_the_start_holds_nothing_back(self):
        kept = _Kept(text="kept")
        kept.pts = 1

        down, _ = await run_test(
            _Transport(params=TransportParams(audio_out_enabled=True)),
            frames_to_send=[
                OutputAudioRawFrame(audio=b"\x00\x01" * 16000, sample_rate=16000, num_channels=1),
                LLMFullResponseStartFrame(),
                kept,
                SleepFrame(0.2),
                InterruptionFrame(),
                SleepFrame(),
            ],
        )

        self.assertIn(kept, down)
