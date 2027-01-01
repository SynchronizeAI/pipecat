#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A word-timed reply queued behind speech still playing, through the real transport."""

import asyncio
import base64
import json
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from websockets.protocol import State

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
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.tests.mock_transport import MockOutputTransport
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

REPLY = "확인해 볼게요."


@dataclass
class _Kept(TextFrame, UninterruptibleFrame):
    """A timed frame an interruption keeps."""


class _Provider:
    """Inworld's end of the socket: audio faster than it plays, with word times."""

    state = State.OPEN

    def __init__(self):
        self.replies: asyncio.Queue = asyncio.Queue()

    async def send(self, raw):
        message = json.loads(raw)

        def reply(**result):
            self.replies.put_nowait({"result": {"contextId": message.get("contextId"), **result}})

        if words := message.get("send_text", {}).get("text", "").split():
            seconds = 0.5 * len(words) + 0.8  # the voice ends on a tail
            alignment = {
                "words": words,
                "wordStartTimeSeconds": [0.5 * i for i in range(len(words))],
                "wordEndTimeSeconds": [0.5 * i + 0.4 for i in range(len(words))],
            }
            audio = base64.b64encode(bytes(int(16000 * seconds) * 2)).decode()
            reply(
                audioChunk={
                    "audioContent": audio,
                    "timestampInfo": {"wordAlignment": alignment},
                }
            )
            reply(flushCompleted={})
        elif "close_context" in message:
            reply(contextClosed={})

    async def close(self):
        self.state = State.CLOSED
        self.replies.put_nowait(None)

    async def __aiter__(self):
        while (reply := await self.replies.get()) is not None:
            yield json.dumps(reply)


async def _connect(*args, **kwargs):
    return _Provider()


class _Transport(MockOutputTransport):
    """Plays audio in real time."""

    async def write_audio_frame(self, frame):
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)
        return await super().write_audio_frame(frame)


@patch.object(InworldTTSService, "_websocket_connect", _connect)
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
            TTSSpeakFrame("잠시만 기다려 주세요 지금 볼게요.", append_to_context=False),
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
                    InworldTTSService(api_key="test", sample_rate=16000),
                    _Transport(params=TransportParams(audio_out_enabled=True)),
                    assistant,
                ]
            ),
            frames_to_send=[*frames, SleepFrame(8)],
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
            SleepFrame(4.6),  # the caller speaks while the reply itself plays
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
