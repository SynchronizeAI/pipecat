#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EagerTranscriptionFrame,
    EndFrame,
    InterimTranscriptionFrame,
    LLMContextAssistantTurnFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.soniox.stt import (
    END_TOKEN,
    SonioxSTTService,
    _language_from_tokens,
    language_to_soniox_language,
)
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import EagerUserTurnStrategies, ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.time import time_now_iso8601
from tests.frame_processor_helpers import frame_processor_setup


class _FakeWebsocket:
    def __init__(self, messages, *, state=State.OPEN, send_side_effect=None):
        self._messages = messages
        self.state = state
        self.closed = False
        self.send = AsyncMock(side_effect=send_side_effect)

    async def close(self):
        self.closed = True
        self.state = State.CLOSED

    def __aiter__(self):
        return self._iter_messages()

    async def _iter_messages(self):
        for message in self._messages:
            yield message


@pytest.mark.asyncio
async def test_connect_sends_api_key_on_the_handshake(monkeypatch):
    captured = {}
    websocket = _FakeWebsocket([], state=State.OPEN)

    async def fake_websocket_connect(*args, **kwargs):
        captured.update(kwargs)
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = SonioxSTTService(api_key="test-key")
    await service._connect_websocket()

    assert captured["additional_headers"] == {"Authorization": "Bearer test-key"}
    # The handshake is the only carrier; the config message no longer repeats the key.
    assert "api_key" not in json.loads(websocket.send.await_args.args[0])


@pytest.mark.asyncio
async def test_connect_failure_clears_stale_websocket_without_raising(monkeypatch):
    async def fake_websocket_connect(*args, **kwargs):
        raise RuntimeError("connection failed")

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = SonioxSTTService(api_key="test-key")
    service._websocket = _FakeWebsocket([], state=State.CLOSED)

    await service._connect_websocket()

    assert service._websocket is None


def test_language_from_tokens_uses_single_recognized_language():
    tokens = [
        {"text": "Hello", "language": "en"},
        {"text": " world", "language": "en"},
    ]

    assert _language_from_tokens(tokens) == Language.EN


def test_language_from_tokens_uses_most_common_language():
    tokens = [
        {"text": "Ik", "language": "nl"},
        {"text": " zoek", "language": "nl"},
        {"text": " computer", "language": "en"},
    ]

    assert _language_from_tokens(tokens) == Language.NL


def test_language_from_tokens_skips_unknown_language():
    tokens = [
        {"text": "Hello", "language": "en"},
        {"text": "!", "language": "klingon"},
    ]

    assert _language_from_tokens(tokens) == Language.EN


def test_language_from_tokens_skips_missing_language():
    tokens = [
        {"text": "Hello", "language": "en"},
        {"text": " wereld"},
    ]

    assert _language_from_tokens(tokens) == Language.EN


def test_language_from_tokens_ignores_unknown_and_missing_languages():
    tokens = [
        {"text": "Hello", "language": "klingon"},
        {"text": " world"},
        {"text": "!"},
    ]

    assert _language_from_tokens(tokens) is None


def test_language_from_tokens_uses_first_language_on_tie():
    tokens = [
        {"text": "Hello", "language": "en"},
        {"text": " wereld", "language": "nl"},
    ]

    assert _language_from_tokens(tokens) == Language.EN


@pytest.mark.asyncio
async def test_receive_messages_sets_final_transcription_language(monkeypatch):
    service = SonioxSTTService(api_key="test-key")
    pushed_frames = []
    traced_transcriptions = []

    async def fake_push_frame(frame):
        pushed_frames.append(frame)

    async def fake_handle_transcription(transcript, is_final, language=None):
        traced_transcriptions.append((transcript, is_final, language))

    messages = [
        json.dumps(
            {
                "tokens": [
                    {"text": "Ik", "is_final": True, "language": "nl"},
                    {"text": " zoek", "is_final": True, "language": "nl"},
                    {"text": " computer", "is_final": True, "language": "en"},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]

    service._websocket = _FakeWebsocket(messages)
    monkeypatch.setattr(service, "push_frame", fake_push_frame)
    monkeypatch.setattr(service, "_handle_transcription", fake_handle_transcription)

    await service._receive_messages()

    final_frames = [frame for frame in pushed_frames if isinstance(frame, TranscriptionFrame)]
    assert len(final_frames) == 1
    assert final_frames[0].text == "Ik zoek computer"
    assert final_frames[0].language == Language.NL
    assert final_frames[0].finalized is True
    assert final_frames[0].result == [
        {"text": "Ik", "is_final": True, "language": "nl"},
        {"text": " zoek", "is_final": True, "language": "nl"},
        {"text": " computer", "is_final": True, "language": "en"},
    ]
    assert traced_transcriptions == [("Ik zoek computer", True, Language.NL)]


def _instrumented_service(monkeypatch, events, *, pushed_frames=None, **kwargs):
    """Create a service that records pushes, broadcasts, and interruptions in order."""
    service = SonioxSTTService(api_key="test-key", **kwargs)
    service._task_manager = TaskManager()

    async def fake_push_frame(frame, direction=None):
        events.append(("push", type(frame)))
        if pushed_frames is not None:
            pushed_frames.append(frame)

    async def fake_broadcast_frame(frame_cls, **frame_kwargs):
        events.append(("broadcast", frame_cls))

    async def fake_broadcast_interruption():
        events.append(("interruption", None))

    async def fake_noop(*args, **kwargs):
        pass

    monkeypatch.setattr(service, "push_frame", fake_push_frame)
    monkeypatch.setattr(service, "broadcast_frame", fake_broadcast_frame)
    monkeypatch.setattr(service, "broadcast_interruption", fake_broadcast_interruption)
    monkeypatch.setattr(service, "_handle_transcription", fake_noop)
    return service


def test_service_metadata_recommends_external_turn_strategies_in_soniox_mode():
    service = SonioxSTTService(api_key="test-key", vad_force_turn_endpoint=False)
    frame = service.service_metadata_frame()
    assert isinstance(frame.user_turn_strategies, ExternalUserTurnStrategies)


def test_service_metadata_leaves_turn_strategies_unset_in_pipecat_mode():
    service = SonioxSTTService(api_key="test-key")
    frame = service.service_metadata_frame()
    assert frame.user_turn_strategies is None


@pytest.mark.asyncio
async def test_soniox_turn_detection_emits_turn_frames(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    messages = [
        json.dumps({"tokens": [{"text": "Hel", "is_final": False}]}),
        json.dumps(
            {
                "tokens": [
                    {"text": "Hello.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert events == [
        # Turn opens on the first token, before any transcription frames.
        ("broadcast", ProposedUserStartedSpeakingFrame),
        ("push", InterimTranscriptionFrame),
        # Endpoint: finalized transcript first, then the turn closes.
        ("push", TranscriptionFrame),
        ("broadcast", ProposedUserStoppedSpeakingFrame),
    ]
    assert service._user_turn_open is False


@pytest.mark.asyncio
async def test_soniox_turn_detection_never_interrupts_directly(monkeypatch):
    """The service proposes turns; the strategies own the interruption."""
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    messages = [
        json.dumps({"tokens": [{"text": "Hel", "is_final": False}]}),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert ("broadcast", ProposedUserStartedSpeakingFrame) in events
    assert ("interruption", None) not in events


def test_soniox_should_interrupt_rides_on_recommended_strategies():
    # should_interrupt no longer gates a local broadcast; it configures the
    # strategies the service recommends via its metadata frame.
    for should_interrupt in (True, False):
        service = SonioxSTTService(
            api_key="test-key",
            vad_force_turn_endpoint=False,
            should_interrupt=should_interrupt,
        )
        strategies = service.service_metadata_frame().user_turn_strategies
        assert isinstance(strategies, ExternalUserTurnStrategies)
        assert strategies.enable_interruptions is should_interrupt


@pytest.mark.asyncio
async def test_soniox_endpoint_vad_stop_speculates_without_sending_finalize(monkeypatch):
    events = []
    service = _instrumented_service(
        monkeypatch,
        events,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    pushed = []

    async def fake_push_frame(frame, direction=None):
        pushed.append(frame)
        events.append(("push", type(frame)))

    monkeypatch.setattr(service, "push_frame", fake_push_frame)
    websocket = _FakeWebsocket([])
    service._websocket = websocket
    service._final_transcription_buffer = [{"text": "안녕하세요 ", "is_final": True}]
    service._last_non_final_transcription = [{"text": "여러분", "is_final": False}]

    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)

    eager = next(frame for frame in pushed if isinstance(frame, EagerTranscriptionFrame))
    assert eager.text == "안녕하세요 여러분"
    assert websocket.send.await_count == 0
    assert isinstance(
        service.service_metadata_frame().user_turn_strategies, EagerUserTurnStrategies
    )
    service._websocket = _FakeWebsocket(
        [json.dumps({"tokens": [{"text": END_TOKEN, "is_final": True}]})]
    )
    await service._receive_messages()
    assert not service.eager_end_of_turn_pending
    assert service._eager_prediction_count == 0


@pytest.mark.asyncio
async def test_soniox_does_not_speculate_when_partial_ends_in_a_number(monkeypatch):
    events = []
    service = _instrumented_service(
        monkeypatch,
        events,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    service._final_transcription_buffer = [{"text": "번호는 ", "is_final": True}]
    service._last_non_final_transcription = [{"text": "여덟.", "is_final": False}]

    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)

    assert not any(event == ("push", EagerTranscriptionFrame) for event in events)
    assert service._eager_prediction_count == 0

    service._final_transcription_buffer = [{"text": "Hello ", "is_final": True}]
    service._last_non_final_transcription = [{"text": "there", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    assert any(event == ("push", EagerTranscriptionFrame) for event in events)


@pytest.mark.asyncio
async def test_soniox_cancels_eager_turn_on_changed_tokens_and_vad_start(monkeypatch):
    events = []
    service = _instrumented_service(
        monkeypatch,
        events,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    service._final_transcription_buffer = [{"text": "안녕하세요", "is_final": True}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    service._websocket = _FakeWebsocket(
        [
            json.dumps({"tokens": [{"text": "친구", "is_final": False}]}),
            json.dumps({"tokens": [], "finished": True}),
        ]
    )

    await service._receive_messages()

    assert any(event == ("push", UserTurnResponseCancelFrame) for event in events)
    assert not service.eager_end_of_turn_pending

    service._final_transcription_buffer = [{"text": "안녕하세요", "is_final": True}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not service.eager_end_of_turn_pending
    assert len([event for event in events if event == ("push", UserTurnResponseCancelFrame)]) == 2


@pytest.mark.asyncio
async def test_soniox_says_why_an_early_request_was_dropped(monkeypatch):
    service = _instrumented_service(
        monkeypatch,
        [],
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
        eager_end_of_turn_stability_timeout=0,
    )
    lines = []
    sink = logger.add(lines.append, level="INFO", format="{message}")
    try:
        service._last_non_final_transcription = [{"text": "가나다", "is_final": False}]
        await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.01)
        service._websocket = _FakeWebsocket(
            [json.dumps({"tokens": [{"text": "라마바", "is_final": False}]})]
        )
        await service._receive_messages()
        await asyncio.sleep(0.01)
        await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    finally:
        logger.remove(sink)

    dropped = [line.strip().split(": ")[-1] for line in lines if "early request dropped" in line]
    assert dropped == ["changed text", "renewed speech"]


@pytest.mark.asyncio
async def test_soniox_limits_each_uncommitted_turn_to_three_speculations(monkeypatch):
    events = []
    service = _instrumented_service(
        monkeypatch,
        events,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
        eager_end_of_turn_stability_timeout=0.01,
    )

    service._last_non_final_transcription = [{"text": "가나다", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    for text in ("가나다", "라마바", "사아자", "차카타"):
        if text != "가나다":
            service._websocket = _FakeWebsocket(
                [json.dumps({"tokens": [{"text": text, "is_final": False}]})]
            )
            await service._receive_messages()
        await asyncio.sleep(0.02)

    assert len([event for event in events if event == ("push", EagerTranscriptionFrame)]) == 3
    assert len([event for event in events if event == ("push", UserTurnResponseCancelFrame)]) == 3
    assert service._eager_prediction_count == 3
    assert not service.eager_end_of_turn_pending


@pytest.mark.asyncio
async def test_soniox_eager_prediction_waits_for_refined_text_and_commits(monkeypatch):
    frames = []
    service = _instrumented_service(
        monkeypatch,
        [],
        pushed_frames=frames,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    service._last_non_final_transcription = [{"text": "안녕", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    service._websocket = _FakeWebsocket(
        [json.dumps({"tokens": [{"text": "안녕하세요", "is_final": False}]})]
    )
    await service._receive_messages()
    assert not any(isinstance(frame, EagerTranscriptionFrame) for frame in frames)
    await asyncio.sleep(0.21)

    service._websocket = _FakeWebsocket(
        [
            json.dumps(
                {
                    "tokens": [
                        {"text": "안녕하세요", "is_final": True},
                        {"text": END_TOKEN, "is_final": True},
                    ]
                }
            )
        ]
    )
    await service._receive_messages()

    eager = [frame for frame in frames if isinstance(frame, EagerTranscriptionFrame)]
    assert [frame.text for frame in eager] == ["안녕하세요"]
    assert not any(isinstance(frame, UserTurnResponseCancelFrame) for frame in frames)


@pytest.mark.asyncio
async def test_soniox_eager_prediction_restarts_until_text_is_stable(monkeypatch):
    frames = []
    service = _instrumented_service(
        monkeypatch,
        [],
        pushed_frames=frames,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    service._last_non_final_transcription = [{"text": "가", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    for text in ("가나", "가나다"):
        service._websocket = _FakeWebsocket(
            [json.dumps({"tokens": [{"text": text, "is_final": False}]})]
        )
        await service._receive_messages()
        if text == "가나":
            await asyncio.sleep(0.12)
    await asyncio.sleep(0.12)
    assert not any(isinstance(frame, EagerTranscriptionFrame) for frame in frames)
    await asyncio.sleep(0.11)
    assert [frame.text for frame in frames if isinstance(frame, EagerTranscriptionFrame)] == [
        "가나다"
    ]


@pytest.mark.asyncio
async def test_soniox_stability_timer_skips_trailing_numbers_and_cancels_on_vad_start(monkeypatch):
    frames = []
    service = _instrumented_service(
        monkeypatch,
        [],
        pushed_frames=frames,
        vad_force_turn_endpoint=False,
        enable_eager_end_of_turn=True,
    )
    service._last_non_final_transcription = [{"text": "123", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    assert not any(isinstance(frame, EagerTranscriptionFrame) for frame in frames)

    service._last_non_final_transcription = [{"text": "안녕", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    assert not any(isinstance(frame, EagerTranscriptionFrame) for frame in frames)
    assert service._eager_stability_task is None


@pytest.mark.asyncio
async def test_soniox_disabled_eager_end_of_turn_does_not_start_timer():
    service = SonioxSTTService(api_key="test-key", vad_force_turn_endpoint=False)
    service._last_non_final_transcription = [{"text": "안녕하세요", "is_final": False}]
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.21)
    assert service._eager_stability_task is None
    assert not service.eager_end_of_turn_pending


def test_soniox_eager_match_ignores_korean_whitespace():
    from pipecat.services.soniox.stt import _SonioxWhitespaceMatch

    assert _SonioxWhitespaceMatch().matches("안녕하세요 여러분", "안녕하세요여러분")


def test_soniox_pipecat_mode_recommends_no_strategies():
    """In the default Pipecat mode Soniox proposes no turns, so the defaults stand."""
    service = SonioxSTTService(api_key="test-key", vad_force_turn_endpoint=True)
    assert service.service_metadata_frame().user_turn_strategies is None


@pytest.mark.asyncio
async def test_soniox_turn_detection_reopens_turn_after_end_token(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    # A single message can close one turn and start the next.
    messages = [
        json.dumps(
            {
                "tokens": [
                    {"text": "Hello.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                    {"text": "And", "is_final": False},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert events == [
        ("broadcast", ProposedUserStartedSpeakingFrame),
        ("push", TranscriptionFrame),
        ("broadcast", ProposedUserStoppedSpeakingFrame),
        # Tokens after the endpoint open a new turn.
        ("broadcast", ProposedUserStartedSpeakingFrame),
        ("push", InterimTranscriptionFrame),
        # The finished message closes the still-open turn.
        ("broadcast", ProposedUserStoppedSpeakingFrame),
    ]


@pytest.mark.asyncio
async def test_soniox_turn_detection_no_duplicate_started_across_messages(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    messages = [
        json.dumps({"tokens": [{"text": "Hel", "is_final": False}]}),
        json.dumps({"tokens": [{"text": "Hello", "is_final": True}]}),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    started = [
        event for event in events if event == ("broadcast", ProposedUserStartedSpeakingFrame)
    ]
    assert len(started) == 1


@pytest.mark.asyncio
async def test_pipecat_mode_emits_no_turn_frames(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events)

    messages = [
        json.dumps({"tokens": [{"text": "Hel", "is_final": False}]}),
        json.dumps(
            {
                "tokens": [
                    {"text": "Hello.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert events == [
        ("push", InterimTranscriptionFrame),
        ("push", TranscriptionFrame),
    ]


@pytest.mark.asyncio
async def test_vad_start_opens_turn_before_tokens(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    # The local VAD signal is the fast path: the turn opens before any token.
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert events == [
        ("push", VADUserStartedSpeakingFrame),  # re-pushed by the base STTService
        ("broadcast", ProposedUserStartedSpeakingFrame),
    ]

    # Tokens arriving later must not open a second turn.
    messages = [
        json.dumps(
            {
                "tokens": [
                    {"text": "Hello.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    started = [
        event for event in events if event == ("broadcast", ProposedUserStartedSpeakingFrame)
    ]
    assert len(started) == 1
    assert events[-2:] == [
        ("push", TranscriptionFrame),
        ("broadcast", ProposedUserStoppedSpeakingFrame),
    ]


@pytest.mark.asyncio
async def test_vad_stop_does_not_close_turn(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    # The Soniox endpoint owns the turn close: a VAD stop (e.g. a mid-turn
    # pause) must not close it.
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert ("broadcast", ProposedUserStoppedSpeakingFrame) not in events
    assert service._user_turn_open is True


@pytest.mark.asyncio
async def test_pipecat_mode_vad_frames_emit_no_turn_frames(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events)

    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert events == [
        ("push", VADUserStartedSpeakingFrame),
        ("push", VADUserStoppedSpeakingFrame),
    ]


@pytest.mark.asyncio
async def test_soniox_turn_detection_error_closes_open_turn(monkeypatch):
    events = []
    service = _instrumented_service(monkeypatch, events, vad_force_turn_endpoint=False)

    async def fake_push_error(*args, **kwargs):
        events.append(("error", None))

    monkeypatch.setattr(service, "push_error", fake_push_error)

    messages = [
        json.dumps({"tokens": [{"text": "Hel", "is_final": False}]}),
        json.dumps({"tokens": [], "error_code": 500, "error_message": "boom"}),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert events == [
        ("broadcast", ProposedUserStartedSpeakingFrame),
        ("push", InterimTranscriptionFrame),
        ("broadcast", ProposedUserStoppedSpeakingFrame),
        ("error", None),
    ]


@pytest.mark.asyncio
async def test_endpoint_transcript_emits_usage_before_transcription_frame(monkeypatch):
    from pipecat.frames.frames import MetricsFrame
    from pipecat.metrics.metrics import STTUsageMetricsData

    service = SonioxSTTService(api_key="test-key")
    service._setup = frame_processor_setup(TaskManager(), enable_usage_metrics=True)
    pushed_frames = []

    async def fake_push_frame(frame, direction=None):
        pushed_frames.append(frame)

    async def fake_noop(*args, **kwargs):
        pass

    monkeypatch.setattr(service, "push_frame", fake_push_frame)
    monkeypatch.setattr(service, "_handle_transcription", fake_noop)

    # Simulate audio previously submitted to the service.
    service._stt_usage_pending_seconds = 2.5

    messages = [
        json.dumps(
            {
                "tokens": [
                    {"text": "Hello.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    frame_types = [type(frame) for frame in pushed_frames]
    assert MetricsFrame in frame_types
    assert TranscriptionFrame in frame_types
    # Usage must precede the transcript so tracing can attach it to the span
    # the finalized TranscriptionFrame closes.
    assert frame_types.index(MetricsFrame) < frame_types.index(TranscriptionFrame)

    metrics_frame = pushed_frames[frame_types.index(MetricsFrame)]
    data = metrics_frame.data[0]
    assert isinstance(data, STTUsageMetricsData)
    assert data.value.audio_seconds == 2.5
    assert service._stt_usage_pending_seconds == 0.0


@pytest.mark.asyncio
async def test_receive_messages_allows_final_transcription_without_language(monkeypatch):
    service = SonioxSTTService(api_key="test-key")
    pushed_frames = []
    traced_transcriptions = []

    async def fake_push_frame(frame):
        pushed_frames.append(frame)

    async def fake_handle_transcription(transcript, is_final, language=None):
        traced_transcriptions.append((transcript, is_final, language))

    messages = [
        json.dumps(
            {
                "tokens": [
                    {"text": "Tell", "is_final": True},
                    {"text": " me", "is_final": True},
                    {"text": " a", "is_final": True},
                    {"text": " joke.", "is_final": True},
                    {"text": END_TOKEN, "is_final": True},
                ]
            }
        ),
        json.dumps({"tokens": [], "finished": True}),
    ]

    service._websocket = _FakeWebsocket(messages)
    monkeypatch.setattr(service, "push_frame", fake_push_frame)
    monkeypatch.setattr(service, "_handle_transcription", fake_handle_transcription)

    await service._receive_messages()

    final_frames = [frame for frame in pushed_frames if isinstance(frame, TranscriptionFrame)]
    assert len(final_frames) == 1
    assert final_frames[0].text == "Tell me a joke."
    assert final_frames[0].language is None
    assert final_frames[0].finalized is True
    assert traced_transcriptions == [("Tell me a joke.", True, None)]


def _connected_service(**kwargs):
    """Build a service holding an open fake socket, without touching the network."""
    service = SonioxSTTService(api_key="test-key", **kwargs)
    service._setup = frame_processor_setup(TaskManager())
    websocket = _FakeWebsocket([])
    service._websocket = websocket
    return service, websocket


def _sent_payloads(websocket):
    return [call.args[0] for call in websocket.send.await_args_list]


@pytest.mark.asyncio
async def test_stop_sends_end_of_audio_while_the_socket_is_open():
    service, websocket = _connected_service()

    await service.stop(EndFrame())

    assert _sent_payloads(websocket) == [""]
    assert websocket.closed


@pytest.mark.asyncio
async def test_stop_disconnects_once():
    service, _ = _connected_service()
    service._disconnect_websocket = AsyncMock(wraps=service._disconnect_websocket)

    await service.stop(EndFrame())

    service._disconnect_websocket.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_does_not_send_end_of_audio():
    service, websocket = _connected_service()

    await service.cancel(CancelFrame())

    assert _sent_payloads(websocket) == []
    assert websocket.closed


@pytest.mark.asyncio
async def test_stop_completes_teardown_when_the_end_of_audio_send_fails():
    service, websocket = _connected_service()
    websocket.send = AsyncMock(side_effect=ConnectionResetError("transient send failure"))
    service._flush_stt_usage_metrics = AsyncMock(wraps=service._flush_stt_usage_metrics)

    await service.stop(EndFrame())

    # The send is best-effort: everything after it still has to run.
    service._flush_stt_usage_metrics.assert_awaited_once()
    assert service._disconnecting is True
    assert websocket.closed


@pytest.mark.asyncio
async def test_language_update_reconnects_with_that_language_as_the_hint(monkeypatch):
    websocket = _FakeWebsocket([])

    async def fake_websocket_connect(*args, **kwargs):
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = SonioxSTTService(
        api_key="test-key", settings=SonioxSTTService.Settings(language_hints=[Language.FI])
    )
    monkeypatch.setattr(service, "_request_reconnect", AsyncMock())

    await service._update_settings(STTSettings(language=Language.SV))
    await service._connect_websocket()

    config = json.loads(websocket.send.call_args.args[0])
    assert config["language_hints"] == ["sv"]
    service._request_reconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_language_update_leaves_the_callers_delta_unchanged(monkeypatch):
    service = SonioxSTTService(
        api_key="test-key", settings=SonioxSTTService.Settings(language_hints=[Language.FI])
    )
    monkeypatch.setattr(service, "_request_reconnect", AsyncMock())
    delta = STTSettings(language=Language.SV)

    await service._update_settings(delta)

    assert delta.language == Language.SV
    assert not hasattr(delta, "language_hints")


@pytest.mark.asyncio
async def test_constructor_language_connects_with_that_language_as_the_hint(monkeypatch):
    websocket = _FakeWebsocket([])

    async def fake_websocket_connect(*args, **kwargs):
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = SonioxSTTService(
        api_key="test-key", settings=SonioxSTTService.Settings(language=Language.SV)
    )

    await service._connect_websocket()

    config = json.loads(websocket.send.call_args.args[0])
    assert config["language_hints"] == ["sv"]


@pytest.mark.asyncio
async def test_language_update_outside_the_language_enum_does_not_raise(monkeypatch):
    service = SonioxSTTService(
        api_key="test-key", settings=SonioxSTTService.Settings(language_hints=[Language.FI])
    )
    monkeypatch.setattr(service, "_request_reconnect", AsyncMock())

    await service._update_settings(STTSettings(language="zh-Hant"))

    assert service._settings.language_hints == [Language.FI]


def test_language_hints_given_with_a_language_are_kept():
    service = SonioxSTTService(
        api_key="test-key",
        settings=SonioxSTTService.Settings(
            language=Language.FI, language_hints=[Language.FI, Language.SV]
        ),
    )

    assert service._settings.language_hints == [Language.FI, Language.SV]


@pytest.mark.asyncio
async def test_soniox_error_code_sets_category(monkeypatch):
    from pipecat.utils.errors import ErrorCategory

    events = []
    service = _instrumented_service(monkeypatch, events)
    categories = []

    async def fake_push_error(*args, **kwargs):
        categories.append(kwargs.get("category"))

    monkeypatch.setattr(service, "push_error", fake_push_error)

    messages = [
        json.dumps({"tokens": [], "error_code": 402, "error_message": "balance exhausted"}),
        json.dumps({"tokens": [], "error_code": 401, "error_message": "invalid key"}),
        json.dumps({"tokens": [], "error_message": "no code"}),
    ]
    service._websocket = _FakeWebsocket(messages)

    await service._receive_messages()

    assert categories == [ErrorCategory.QUOTA, ErrorCategory.AUTHENTICATION, None]


@pytest.mark.parametrize("language", [Language.NB, Language.NB_NO])
def test_norwegian_bokmal_maps_to_soniox_norwegian(language):
    assert language_to_soniox_language(language) == "no"


async def _connect_config(monkeypatch, **kwargs):
    """Connect a service to a fake socket and return the config it sent."""
    websocket = _FakeWebsocket([], state=State.OPEN)

    async def fake_websocket_connect(*args, **kwargs):
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = SonioxSTTService(api_key="test-key", **kwargs)
    await service._connect_websocket()

    assert service._websocket is websocket
    return json.loads(websocket.send.await_args.args[0])


@pytest.mark.asyncio
async def test_connect_config_requests_agent_text_input_by_default(monkeypatch):
    config = await _connect_config(monkeypatch)

    assert config["model"] == "stt-rt-v6"
    assert config["enable_agent_text_input"] is True


@pytest.mark.parametrize(
    "settings",
    [
        SonioxSTTService.Settings(enable_agent_text_input=False),
        SonioxSTTService.Settings(model="stt-rt-v5"),
        SonioxSTTService.Settings(model="stt-rt-v5", enable_agent_text_input=True),
    ],
)
@pytest.mark.asyncio
async def test_connect_config_leaves_out_agent_text_input_when_disabled_or_unsupported(
    monkeypatch, settings
):
    config = await _connect_config(monkeypatch, settings=settings)

    assert "enable_agent_text_input" not in config


@pytest.mark.asyncio
async def test_assistant_turn_is_sent_as_agent_text_when_the_turn_ends():
    service, websocket = _connected_service()

    await service.process_frame(
        LLMContextAssistantTurnFrame(text="Lekadol is in stock.", timestamp=time_now_iso8601()),
        FrameDirection.DOWNSTREAM,
    )

    # The framework reports the turn, and the whole reply goes out as one segment.
    assert [json.loads(p) for p in _sent_payloads(websocket)] == [
        {"type": "agent_text", "text": "Lekadol is in stock.", "end_of_segment": True}
    ]


@pytest.mark.parametrize(
    "settings",
    [
        SonioxSTTService.Settings(enable_agent_text_input=False),
        SonioxSTTService.Settings(model="stt-rt-v5"),
    ],
)
@pytest.mark.asyncio
async def test_assistant_turn_is_not_sent_when_disabled_or_unsupported(settings):
    service, websocket = _connected_service(settings=settings)

    await service._process_assistant_turn("Lekadol is in stock.")

    assert _sent_payloads(websocket) == []


@pytest.mark.asyncio
async def test_blank_assistant_turn_is_not_sent():
    service, websocket = _connected_service()

    await service._process_assistant_turn("  ")

    assert _sent_payloads(websocket) == []
