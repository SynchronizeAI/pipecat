#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.frames.frames import (
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies


class ContextFrames(BaseObserver):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.frames = []

    async def on_push_frame(self, data: FramePushed):
        if data.source is self.source and isinstance(data.frame, LLMContextFrame):
            self.frames.append(list(data.frame.context.messages))


class TestToolCallSpeechBuffer(unittest.IsolatedAsyncioTestCase):
    async def _run(self, *, with_speech: bool):
        context = LLMContext()
        pair = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(),
                should_interrupt=lambda: True,
            ),
        )
        call = FunctionCallFromLLM(
            function_name="lookup", tool_call_id="call_1", arguments={}, context=None
        )
        frames = [
            FunctionCallsStartedFrame(function_calls=[call]),
            FunctionCallInProgressFrame(
                function_name="lookup",
                tool_call_id="call_1",
                arguments={},
                cancel_on_interruption=True,
            ),
            SleepFrame(),
        ]
        if with_speech:
            frames.extend(
                [
                    ProposedUserStartedSpeakingFrame(),
                    TranscriptionFrame(
                        text="Actually Thursday", user_id="", timestamp="now"
                    ),
                    ProposedUserStoppedSpeakingFrame(),
                    SleepFrame(),
                ]
            )
        frames.extend(
            [
                FunctionCallResultFrame(
                    function_name="lookup",
                    tool_call_id="call_1",
                    arguments={},
                    result={"available": ["Thursday"]},
                ),
                SleepFrame(),
            ]
        )
        observer = ContextFrames(pair.assistant())
        down, _ = await run_test(
            Pipeline([pair.user(), pair.assistant()]),
            frames_to_send=frames,
            observers=[observer],
        )
        return context, observer.frames, down

    async def test_speech_waits_for_the_tool_result_and_shares_one_inference(self):
        context, snapshots, down = await self._run(with_speech=True)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(
            [message["role"] for message in snapshots[0][-2:]], ["tool", "user"]
        )
        self.assertEqual(snapshots[0][-1]["content"], "Actually Thursday")
        self.assertEqual(
            [message["content"] for message in context.messages if message["role"] == "tool"],
            ['{"available": ["Thursday"]}'],
        )
        self.assertFalse(any(isinstance(frame, InterruptionFrame) for frame in down))

    async def test_no_speech_keeps_the_single_tool_result_inference(self):
        context, snapshots, _ = await self._run(with_speech=False)

        self.assertEqual(len(snapshots), 1)
        self.assertFalse(any(message["role"] == "user" for message in context.messages))
        self.assertEqual(
            [message["role"] for message in snapshots[0][-2:]], ["assistant", "tool"]
        )

