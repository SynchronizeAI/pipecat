#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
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
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import QueuedFrameProcessor, SleepFrame, run_test
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner


class ContextFrames(BaseObserver):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.frames = []
        self.snapshot_event = asyncio.Event()

    async def on_push_frame(self, data: FramePushed):
        if data.source is self.source and isinstance(data.frame, LLMContextFrame):
            self.frames.append(list(data.frame.context.messages))
            self.snapshot_event.set()


class TestToolCallSpeechBuffer(unittest.IsolatedAsyncioTestCase):
    async def _run_async_tool(self, *, transcript_before_in_progress=False, include_result=False):
        context = LLMContext()
        pair = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(),
                should_interrupt=lambda: True,
            ),
        )
        call = FunctionCallFromLLM(
            function_name="lookup", tool_call_id="call_async", arguments={}, context=None
        )
        started = FunctionCallsStartedFrame(function_calls=[call])
        in_progress = FunctionCallInProgressFrame(
            function_name="lookup",
            tool_call_id="call_async",
            arguments={},
            cancel_on_interruption=False,
        )
        user = pair.user()
        assistant = pair.assistant()
        observer = ContextFrames(assistant)
        started_event = asyncio.Event()
        in_progress_event = asyncio.Event()
        bot_started_event = asyncio.Event()
        bot_stopped_event = asyncio.Event()
        user_started_event = asyncio.Event()
        transcript_event = asyncio.Event()
        user_stopped_event = asyncio.Event()
        result_event = asyncio.Event()

        handle_started = assistant._handle_function_calls_started
        handle_in_progress = assistant._handle_function_call_in_progress
        handle_result = assistant._handle_function_call_result
        push_assistant_frame = assistant.push_frame
        handle_transcription = user._handle_transcription

        async def on_started(frame):
            await handle_started(frame)
            started_event.set()

        async def on_in_progress(frame):
            await handle_in_progress(frame)
            in_progress_event.set()

        async def on_result(frame):
            await handle_result(frame)
            result_event.set()

        async def push_assistant(frame, direction=FrameDirection.DOWNSTREAM):
            if isinstance(frame, BotStartedSpeakingFrame):
                bot_started_event.set()
            elif isinstance(frame, BotStoppedSpeakingFrame):
                bot_stopped_event.set()
            await push_assistant_frame(frame, direction)

        async def on_transcription(frame):
            await handle_transcription(frame)
            transcript_event.set()

        assistant._handle_function_calls_started = on_started
        assistant._handle_function_call_in_progress = on_in_progress
        assistant._handle_function_call_result = on_result
        assistant.push_frame = push_assistant
        user._handle_transcription = on_transcription
        user.add_event_handler("on_user_turn_started", lambda *_: user_started_event.set())
        user.add_event_handler("on_user_turn_stopped", lambda *_: user_stopped_event.set())

        received_up = asyncio.Queue()
        received_down = asyncio.Queue()
        source = QueuedFrameProcessor(queue=received_up, queue_direction=FrameDirection.UPSTREAM)
        sink = QueuedFrameProcessor(queue=received_down, queue_direction=FrameDirection.DOWNSTREAM)
        worker = PipelineWorker(
            Pipeline([source, user, assistant, sink]),
            cancel_on_idle_timeout=False,
            observers=[observer],
            params=PipelineParams(),
        )
        pipeline_started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(*_):
            pipeline_started.set()

        async def push_frames():
            await pipeline_started.wait()
            await worker.queue_frame(started)
            await started_event.wait()

            if not transcript_before_in_progress:
                await worker.queue_frame(in_progress)
                await in_progress_event.wait()

            await worker.queue_frame(BotStartedSpeakingFrame())
            await bot_started_event.wait()
            await worker.queue_frame(ProposedUserStartedSpeakingFrame())
            await user_started_event.wait()
            await worker.queue_frame(
                TranscriptionFrame(text="Actually Thursday", user_id="", timestamp="now")
            )
            await transcript_event.wait()
            await worker.queue_frame(ProposedUserStoppedSpeakingFrame())
            await user_stopped_event.wait()

            if transcript_before_in_progress:
                await worker.queue_frame(in_progress)
                await in_progress_event.wait()

            await observer.snapshot_event.wait()
            if include_result:
                observer.snapshot_event.clear()
                await worker.queue_frame(BotStoppedSpeakingFrame())
                await bot_stopped_event.wait()
                await worker.queue_frame(
                    FunctionCallResultFrame(
                        function_name="lookup",
                        tool_call_id="call_async",
                        arguments={},
                        result={"available": ["Thursday"]},
                    )
                )
                await result_event.wait()
                await observer.snapshot_event.wait()

            await worker.queue_frame(EndFrame())

        runner = WorkerRunner()
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), push_frames())

        down = []
        while not received_down.empty():
            down.append(await received_down.get())
        return context, observer.frames, down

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
                    TranscriptionFrame(text="Actually Thursday", user_id="", timestamp="now"),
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
        self.assertEqual([message["role"] for message in snapshots[0][-2:]], ["tool", "user"])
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
        self.assertEqual([message["role"] for message in snapshots[0][-2:]], ["assistant", "tool"])

    async def test_async_call_does_not_hold_caller_speech_or_interruption(self):
        _, snapshots, down = await self._run_async_tool()

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(
            [message["content"] for message in snapshots[0] if message["role"] == "user"],
            ["Actually Thursday"],
        )
        self.assertTrue(any(isinstance(frame, InterruptionFrame) for frame in down))

    async def test_async_result_runs_one_additional_inference(self):
        context, snapshots, _ = await self._run_async_tool(include_result=True)

        self.assertEqual(len(snapshots), 2)
        self.assertEqual(
            [message["content"] for message in snapshots[0] if message["role"] == "user"],
            ["Actually Thursday"],
        )
        self.assertTrue(any(message["role"] == "developer" for message in snapshots[1]))
        self.assertEqual([message["role"] for message in context.messages].count("developer"), 1)

    async def test_async_call_releases_transcript_buffered_before_in_progress(self):
        context, snapshots, _ = await self._run_async_tool(transcript_before_in_progress=True)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(
            [message["content"] for message in context.messages if message["role"] == "user"],
            ["Actually Thursday"],
        )
        self.assertEqual(
            [message["content"] for message in snapshots[0] if message["role"] == "user"],
            ["Actually Thursday"],
        )
