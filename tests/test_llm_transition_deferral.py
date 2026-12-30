"""Replay provider streams and playback/interruption ordering without network calls."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from google.genai import types
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
)

from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    StopFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)
from pipecat.utils.asyncio.task_manager import TaskManager


@pytest_asyncio.fixture(params=["openai", "google", "anthropic", "responses", "responses_http"])
async def service(request):
    if request.param == "google":
        llm = GoogleLLMService(api_key="test-key")
    elif request.param == "anthropic":
        client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=AsyncMock())))
        llm = AnthropicLLMService(api_key="test-key", client=client)
    elif request.param == "responses":
        llm = OpenAIResponsesLLMService(api_key="test-key")
    elif request.param == "responses_http":
        llm = OpenAIResponsesHttpLLMService(api_key="test-key")
    else:
        with patch.object(OpenAILLMService, "create_client"):
            llm = OpenAILLMService(api_key="test-key")
    await llm.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None),
        )
    )
    if isinstance(llm, (OpenAIResponsesLLMService, OpenAIResponsesHttpLLMService)):
        llm._client = AsyncMock()
        llm._ensure_connected = llm._ws_send = AsyncMock()
    llm.push_frame = AsyncMock()
    llm.run_function_calls = AsyncMock()
    for name in ("end_call", "transfer_agent"):
        llm.register_function(name, AsyncMock(), is_node_transition=True)
    llm.register_function("save_booking", AsyncMock())
    yield llm
    await llm.cleanup()


async def respond(
    service, names, text="Your booking is confirmed.", during_stream=None, arguments=None
):
    if isinstance(service, AnthropicLLMService):

        async def stream(api_call, params):
            async def events():
                yield SimpleNamespace(
                    type="content_block_start", index=0, content_block=SimpleNamespace(type="text")
                )
                yield SimpleNamespace(
                    type="content_block_delta", index=0, delta=SimpleNamespace(text=text)
                )
                if during_stream:
                    await during_stream()
                for i, name in enumerate(names):
                    yield SimpleNamespace(
                        type="content_block_start",
                        index=i + 1,
                        content_block=SimpleNamespace(type="tool_use", id=f"call-{i}", name=name),
                    )
                    yield SimpleNamespace(
                        type="content_block_delta",
                        index=i + 1,
                        delta=SimpleNamespace(partial_json=json.dumps(arguments or {})),
                    )
                yield SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="tool_use"),
                    usage=None,
                )

            return events()

        service._create_message_stream = stream
    elif isinstance(service, GoogleLLMService):

        async def stream(context):
            yield types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(role="model", parts=[types.Part(text=text)])
                    )
                ]
            )
            if during_stream:
                await during_stream()
            yield types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    function_call=types.FunctionCall(
                                        name=name, id=f"call-{i}", args=arguments or {}
                                    )
                                )
                                for i, name in enumerate(names)
                            ],
                        )
                    )
                ]
            )

        service._stream_response = stream
    elif isinstance(service, OpenAIResponsesLLMService):

        async def events():
            yield {"type": "response.output_text.delta", "delta": text}
            if during_stream:
                await during_stream()
            for i, name in enumerate(names):
                item = {"type": "function_call", "id": f"item-{i}", "call_id": f"call-{i}"}
                item |= {"name": name, "arguments": json.dumps(arguments or {})}
                yield {"type": "response.output_item.added", "item": item}
                yield {"type": "response.output_item.done", "item": item}
            # A response answered inside this one reads its own events.
            streams.pop()
            yield {"type": "response.completed", "response": {"id": "r", "output": []}}

        streams = service.__dict__.setdefault("_streams", [])
        streams.append(events())
        service._ws_recv = lambda: anext(streams[-1])
    elif isinstance(service, OpenAIResponsesHttpLLMService):

        async def events():
            yield ResponseTextDeltaEvent.model_construct(delta=text)
            if during_stream:
                await during_stream()
            for i, name in enumerate(names):
                item = ResponseFunctionToolCall.model_construct(
                    id=f"item-{i}",
                    call_id=f"call-{i}",
                    name=name,
                    arguments=json.dumps(arguments or {}),
                )
                yield ResponseOutputItemAddedEvent.model_construct(item=item)
                yield ResponseOutputItemDoneEvent.model_construct(item=item)

        service._create_stream = AsyncMock(return_value=events())
    else:

        class Stream:
            def __aiter__(self):
                return self.iterate()

            async def iterate(self):
                yield SimpleNamespace(
                    usage=None,
                    model=None,
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))],
                )
                if during_stream:
                    await during_stream()
                for i, name in enumerate(names):
                    yield SimpleNamespace(
                        usage=None,
                        model=None,
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content=None,
                                    tool_calls=[
                                        SimpleNamespace(
                                            index=i,
                                            id=f"call-{i}",
                                            function=SimpleNamespace(
                                                name=name, arguments=json.dumps(arguments or {})
                                            ),
                                        )
                                    ],
                                )
                            )
                        ],
                    )

            async def close(self):
                pass

        service.get_chat_completions = AsyncMock(return_value=Stream())
    await service._process_context(LLMContext())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names",
    [
        ["save_booking"],
        ["save_booking", "end_call"],
        ["end_call", "save_booking"],
        ["end_call", "transfer_agent"],
    ],
)
async def test_only_a_single_transition_can_be_deferred(service, names):
    await respond(service, names)
    service.run_function_calls.assert_awaited_once()
    assert [c.function_name for c in service.run_function_calls.await_args.args[0]] == names
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    assert service.run_function_calls.await_count == 1


@pytest.mark.asyncio
async def test_single_transition_waits_for_normal_playback_completion(service):
    await respond(service, ["end_call"])
    service.run_function_calls.assert_not_awaited()
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["interruption", "interrupted_stop", "cancel", "end", "stop"])
async def test_interrupted_or_cancelled_transition_never_executes(service, first):
    await respond(service, ["end_call"])
    service.run_function_calls.assert_not_awaited()
    if first == "interrupted_stop":
        stopped = BotStoppedSpeakingFrame()
        stopped.interrupted = True
        await service.process_frame(stopped, FrameDirection.UPSTREAM)
    else:
        frame = {
            "interruption": InterruptionFrame,
            "cancel": CancelFrame,
            "end": EndFrame,
            "stop": StopFrame,
        }[first]()
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
async def test_interruption_during_stream_cannot_arm_a_late_transition(service):
    async def interrupt():
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    await respond(service, ["end_call"], during_stream=interrupt)
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_not_awaited()
    # A fresh response can still decide to end the call.
    await respond(service, ["end_call"])
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "...", "\n"])
async def test_transition_without_speech_does_not_wait(service, text):
    await respond(service, ["end_call"], text=text)
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
async def test_transition_without_tts_runs_immediately(service):
    await service.process_frame(LLMConfigureOutputFrame(skip_tts=True), FrameDirection.DOWNSTREAM)
    await respond(service, ["end_call"])
    service.run_function_calls.assert_awaited_once()

    service.run_function_calls.reset_mock()
    await service.process_frame(LLMConfigureOutputFrame(skip_tts=False), FrameDirection.DOWNSTREAM)
    await respond(service, ["end_call"])
    service.run_function_calls.assert_not_awaited()
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("old_names", [["end_call"], ["end_call", "save_booking"]])
async def test_fresh_response_does_not_revive_an_interrupted_stream(service, old_names):
    async def interrupt_and_answer_again():
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await respond(service, ["transfer_agent"])

    await respond(service, old_names, during_stream=interrupt_and_answer_again)
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    dispatched = [
        fc.function_name
        for call in service.run_function_calls.await_args_list
        for fc in call.args[0]
    ]
    assert dispatched == (["save_booking"] if "save_booking" in old_names else []) + [
        "transfer_agent"
    ]


@pytest.mark.asyncio
async def test_invalid_json_call_returns_error_and_runs_valid_sibling(service):
    if isinstance(service, GoogleLLMService):
        pytest.skip("the malformed-JSON regression covers Anthropic and OpenAI")
    if isinstance(service, (OpenAIResponsesLLMService, OpenAIResponsesHttpLLMService)):
        pytest.skip("this stream stand-in is Chat Completions'")
    if isinstance(service, AnthropicLLMService):

        async def stream(api_call, params):
            async def events():
                for index, call_id, arguments in [(0, "bad", "{bad"), (1, "good", '{"x":1}')]:
                    yield SimpleNamespace(
                        type="content_block_start", index=index,
                        content_block=SimpleNamespace(type="tool_use", id=call_id, name="search"),
                    )
                    yield SimpleNamespace(
                        type="content_block_delta", index=index,
                        delta=SimpleNamespace(partial_json=arguments),
                    )
                yield SimpleNamespace(
                    type="message_delta", delta=SimpleNamespace(stop_reason="tool_use", stop_details=None),
                    usage=None,
                )

            return events()

        service._create_message_stream = stream
    else:

        class Stream:
            def __aiter__(self):
                async def chunks():
                    for index, call_id, arguments in [(0, "bad", "{bad"), (1, "good", '{"x":1}')]:
                        yield SimpleNamespace(
                            usage=None, model=None,
                            choices=[SimpleNamespace(delta=SimpleNamespace(
                                content=None,
                                tool_calls=[SimpleNamespace(
                                    index=index, id=call_id,
                                    function=SimpleNamespace(name="search", arguments=arguments),
                                )],
                            ))],
                        )

                return chunks()

            async def close(self):
                pass

        service.get_chat_completions = AsyncMock(return_value=Stream())

    invoked = []

    async def handler(params):
        invoked.append(params.tool_call_id)
        await params.result_callback({"ok": True})

    service.register_function("search", handler)
    service.broadcast_frame = AsyncMock()
    service.run_function_calls = LLMService.run_function_calls.__get__(service, LLMService)

    await service._process_context(LLMContext())
    await asyncio.gather(*list(service._function_call_tasks))

    assert invoked == ["good"]
    result_frames = [
        call.args[0] for call in service.broadcast_frame.await_args_list
        if call.args and call.args[0] is FunctionCallResultFrame
    ]
    assert len(result_frames) == 2
    invalid = next(call.kwargs for call in service.broadcast_frame.await_args_list
                   if call.args and call.args[0] is FunctionCallResultFrame
                   and call.kwargs["tool_call_id"] == "bad")
    assert invalid["properties"].is_error is True
    assert "Invalid JSON arguments" in invalid["result"]["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_during_stream", [False, True])
async def test_delayed_interrupted_stop_preserves_the_fresh_response(service, stop_during_stream):
    await respond(service, ["end_call"])
    # The service and output transport may receive opposite broadcast siblings.
    upstream, downstream = InterruptionFrame(), InterruptionFrame()
    upstream.broadcast_sibling_id = downstream.id
    downstream.broadcast_sibling_id = upstream.id
    await service.process_frame(upstream, FrameDirection.UPSTREAM)
    stopped = BotStoppedSpeakingFrame(interrupted=True)
    stopped.interruption_id = min(upstream.id, downstream.id)

    async def delayed_stop():
        await service.process_frame(stopped, FrameDirection.UPSTREAM)

    await respond(
        service,
        ["transfer_agent"],
        during_stream=delayed_stop if stop_during_stream else None,
    )
    if not stop_during_stream:
        await delayed_stop()
    service.run_function_calls.assert_not_awaited()
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()
    assert service.run_function_calls.await_args.args[0][0].function_name == "transfer_agent"


@pytest.mark.asyncio
async def test_late_suppressed_transition_is_logged_without_arguments(service):
    async def interrupt():
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    sentinel = "private-booking-details-must-not-be-logged"
    with patch("pipecat.services.llm_service.logger") as logger:
        await respond(
            service, ["end_call"], during_stream=interrupt, arguments={"booking": sentinel}
        )
    service.run_function_calls.assert_not_awaited()
    messages = [call.args[0] for call in logger.info.call_args_list]
    assert any(
        "end_call" in message and "call-0" in message and "interrupted" in message
        for message in messages
    )
    assert sentinel not in str(logger.info.call_args_list)


@pytest.mark.asyncio
async def test_each_new_interruption_cancels_only_its_own_response(service):
    await respond(service, ["end_call"])
    first = InterruptionFrame()
    await service.process_frame(first, FrameDirection.DOWNSTREAM)
    await respond(service, ["transfer_agent"])
    second = InterruptionFrame()
    await service.process_frame(second, FrameDirection.DOWNSTREAM)
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_not_awaited()

    await respond(service, ["end_call"])
    for interruption in (second, first):
        await service.process_frame(
            BotStoppedSpeakingFrame(interrupted=True, interruption_id=interruption.id),
            FrameDirection.UPSTREAM,
        )
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("more_speech", [None, "text", "playback"])
async def test_playback_can_finish_before_the_transition_is_parsed(service, more_speech):
    async def finish_speech():
        await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        if more_speech == "text":
            await service._push_llm_text("One more sentence.")
        elif more_speech == "playback":
            await service.process_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)

    await respond(service, ["end_call"], during_stream=finish_speech)
    if more_speech:
        service.run_function_calls.assert_not_awaited()
        await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    service.run_function_calls.assert_awaited_once()

    # A completed response's playback state must not release the next one.
    service.run_function_calls.reset_mock()
    await respond(service, ["transfer_agent"])
    service.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["interruption", "interrupted_stop", None])
async def test_a_transition_that_survives_interruption_is_never_held_or_dropped(service, first):
    service.register_function(
        "refuse", AsyncMock(), is_node_transition=True, survives_interruption=True
    )

    async def interrupt():
        if first == "interruption":
            await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        elif first:
            await service.process_frame(
                BotStoppedSpeakingFrame(interrupted=True), FrameDirection.UPSTREAM
            )

    await respond(service, ["refuse"], during_stream=interrupt)

    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_interruption_cancels_only_the_calls_that_do_not_survive_it(service):
    service._cancel_function_call = AsyncMock()
    service.register_function("refuse", AsyncMock(), survives_interruption=True)

    await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    cancelled = {call.args[0] for call in service._cancel_function_call.await_args_list}
    assert cancelled == {"end_call", "transfer_agent", "save_booking"}
