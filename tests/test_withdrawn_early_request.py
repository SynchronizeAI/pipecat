#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test


class SlowToCancel(LLMService):
    """Records what it was asked to answer; stopping an answer takes a moment."""

    def __init__(self):
        super().__init__(settings=LLMSettings())
        self.asked = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.asked.append(frame.context.messages[0]["content"])
            if self.asked == ["first guess"]:
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.2)
                    raise
        else:
            await self.push_frame(frame, direction)


def request(words, speculation=True):
    context = LLMContext([{"role": "user", "content": words}])
    return LLMContextFrame(context, speculation=speculation)


class TestWithdrawnEarlyRequest(unittest.IsolatedAsyncioTestCase):
    async def test_one_withdrawn_before_it_started_is_never_answered(self):
        llm = SlowToCancel()

        await run_test(
            Pipeline([llm]),
            frames_to_send=[
                request("first guess"),
                SleepFrame(0.05),
                UserTurnResponseCancelFrame(),
                SleepFrame(0.02),
                # All of these arrive while the first is still being stopped.
                request("second guess"),
                UserTurnResponseCancelFrame(),
                UserStoppedSpeakingFrame(),
                request("what they said", speculation=False),
                SleepFrame(0.5),
            ],
        )

        self.assertEqual(llm.asked, ["first guess", "what they said"])

    async def test_one_that_stands_is_answered_once(self):
        llm = SlowToCancel()

        await run_test(
            Pipeline([llm]),
            frames_to_send=[request("guess"), UserStoppedSpeakingFrame(), SleepFrame(0.2)],
        )

        self.assertEqual(llm.asked, ["guess"])

    async def test_one_made_after_a_withdrawal_is_answered(self):
        llm = SlowToCancel()

        await run_test(
            Pipeline([llm]),
            frames_to_send=[
                request("first guess"),
                SleepFrame(0.05),
                UserTurnResponseCancelFrame(),
                SleepFrame(0.02),
                # Made after the withdrawal, and waiting while the first stops.
                request("second guess"),
                UserStoppedSpeakingFrame(),
                SleepFrame(0.5),
            ],
        )

        self.assertEqual(llm.asked, ["first guess", "second guess"])
