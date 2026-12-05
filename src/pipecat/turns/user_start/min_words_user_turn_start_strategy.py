#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""User turn start strategy based on a minimum number of words spoken by the user."""

from collections.abc import Collection

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserBackchannelFrame,
)
from pipecat.turns.user_start.barge_in_words import _classify_text
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy


class MinWordsUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """User turn start strategy based on a minimum number of words spoken by the user.

    This strategy signals the start of a user turn once the user has spoken at
    least a specified number of words, as determined from transcription frames.
    Optionally, interim transcriptions can be used for earlier detection.

    """

    def __init__(
        self,
        *,
        min_words: int,
        use_interim: bool = True,
        ack_tokens: Collection[str] = (),
        interrupt_tokens: Collection[str] = (),
        ignore_filler_only: bool = False,
        **kwargs,
    ):
        """Initialize the minimum words bot turn start strategy.

        Args:
            min_words: Minimum number of spoken words required to trigger the
                start of a user turn.
            use_interim: Whether to consider interim transcription frames for
                earlier detection.
            ack_tokens: Words that do not count during bot speech.
            interrupt_tokens: Leading words that bypass the minimum threshold.
            ignore_filler_only: Whether to discard idle filler text without delaying turn
                start.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self._min_words = min_words
        self._use_interim = use_interim
        self._bot_speaking = False
        self._pending_transcript = False
        self._ack_tokens, self._interrupt_tokens = (
            frozenset(ack_tokens),
            frozenset(interrupt_tokens),
        )
        self._ignore_filler_only = ignore_filler_only
        self.last_decision = {"words": 0, "class": "speech", "bot_active": False}

    async def handle_user_turn_started(self):
        """Ready the strategy for a new user turn.

        Clears the bot-speaking flag so the next turn's word counting starts
        from the single-word interruption threshold.
        """
        self._bot_speaking = False
        self._pending_transcript = False

    async def process_frame(self, frame: Frame):
        """Process an incoming frame to detect the start of a user turn.

        This method updates internal state based on transcription frames and
        triggers the user turn once the minimum word count is reached.

        Args:
            frame: The frame to be analyzed.
        """
        if isinstance(frame, BotStartedSpeakingFrame):
            await self._handle_bot_started_speaking(frame)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._handle_bot_stopped_speaking(frame)
        elif isinstance(frame, TranscriptionFrame):
            await self._handle_transcription(frame)
        elif isinstance(frame, InterimTranscriptionFrame) and self._use_interim:
            await self._handle_transcription(frame)

    async def _handle_bot_started_speaking(self, frame: BotStartedSpeakingFrame):
        """Handle bot started speaking frame.

        If the bot is speaking we want to interrupt using min words.

        Args:
            frame: The frame to be processed.
        """
        self._bot_speaking = True

    async def _handle_bot_stopped_speaking(self, frame: BotStoppedSpeakingFrame):
        """Handle the bot stopping after a short user transcript.

        A kept transcript becomes a noninterrupting turn after the bot finishes.

        Args:
            frame: The frame to be processed.
        """
        self._bot_speaking = False
        if self._pending_transcript:
            await self.report_user_turn_started(
                enable_interruptions=False, user_speech_ended=True
            )

    async def _handle_transcription(self, frame: TranscriptionFrame | InterimTranscriptionFrame):
        """Handle a transcription frame and check word count.

        Args:
            frame: The transcription frame to be processed.
        """
        self.last_decision, ack_only, filler_only, should_trigger = _classify_text(
            frame.text,
            self._bot_speaking,
            self._min_words,
            self._ack_tokens,
            self._interrupt_tokens,
            self._ignore_filler_only,
        )
        is_interim = isinstance(frame, InterimTranscriptionFrame)
        logger.debug(f"{self} decision={self.last_decision} interim_transcription={is_interim}")

        if ack_only:
            await self.push_frame(UserBackchannelFrame(frame.text, frame.user_id, frame.timestamp))
        if ack_only or filler_only:
            if filler_only and not self._bot_speaking and self._ignore_filler_only:
                await self.report_user_turn_started()
            self._pending_transcript = False
            await self.trigger_reset_aggregation()
        elif not should_trigger:
            if self._bot_speaking and self._ack_tokens and self.last_decision["words"]:
                if isinstance(frame, TranscriptionFrame):
                    self._pending_transcript = True
            else:
                await self.trigger_reset_aggregation()
        else:
            self._pending_transcript = False
            await self.report_user_turn_started()
