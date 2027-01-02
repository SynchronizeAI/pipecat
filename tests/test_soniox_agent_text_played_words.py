#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Soniox gets the words of the bot's reply that were played, and no others."""

import json
from unittest.mock import AsyncMock

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregationType,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategyManual
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams


class _Output(BaseOutputTransport):
    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)


@pytest.mark.asyncio
async def test_an_interrupted_reply_is_sent_only_as_far_as_it_was_played(monkeypatch):
    stt = SonioxSTTService(api_key="test-key")
    websocket = AsyncMock(state=State.OPEN)
    monkeypatch.setattr(stt, "_connect", AsyncMock())
    monkeypatch.setattr(stt, "_disconnect", AsyncMock())
    stt._websocket = websocket
    # The engine runs Soniox behind a service switcher with a backup.
    switcher = ServiceSwitcher([stt, IdentityFilter()], ServiceSwitcherStrategyManual)

    def word(text, pts):
        frame = TTSTextFrame(text, aggregated_by=AggregationType.WORD)
        frame.pts = pts
        return frame

    await run_test(
        Pipeline([switcher, _Output(TransportParams()), LLMAssistantAggregator(LLMContext())]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            word("Lekadol", 1),
            word("costs", 2),
            word("nothing", 3_600_000_000_000),  # an hour ahead: never played
            SleepFrame(0.2),
            InterruptionFrame(),
            SleepFrame(0.2),
        ],
    )

    calls = [call.args[0] for call in websocket.send.await_args_list]
    sent = [json.loads(c) for c in calls if isinstance(c, str) and c.startswith("{")]
    assert [m for m in sent if m.get("type") == "agent_text"] == [
        {"type": "agent_text", "text": "Lekadol costs", "end_of_segment": True}
    ]
