#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Vobiz Media Streams WebSocket protocol serializer for Pipecat."""

import asyncio
import base64
import json
import time
import uuid
from collections.abc import Awaitable, Callable

from loguru import logger

from pipecat.audio import g711
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.utils import create_stream_resampler, ulaw_to_pcm
from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.serializers.base_serializer import FrameSerializer


class VobizFrameSerializer(FrameSerializer):
    """Serializer for Vobiz Media Streams WebSocket protocol.

    This serializer handles converting between Pipecat frames and Vobiz's WebSocket
    media streams protocol. It supports audio conversion, DTMF events, and automatic
    call termination.

    When auto_hang_up is enabled (default), the serializer will automatically terminate
    the Vobiz call when an EndFrame or CancelFrame is processed, but requires Vobiz
    credentials to be provided.
    """

    class InputParams(FrameSerializer.InputParams):
        """Configuration parameters for VobizFrameSerializer.

        Parameters:
            vobiz_sample_rate: Sample rate used by Vobiz, defaults to 8000 Hz.
            sample_rate: Optional override for pipeline input sample rate.
            auto_hang_up: Whether to automatically terminate call on EndFrame.
            ignore_rtvi_messages: Inherited from base FrameSerializer.
        """

        vobiz_sample_rate: int = 8000
        sample_rate: int | None = None
        auto_hang_up: bool = True

    def __init__(
        self,
        stream_id: str,
        call_id: str | None = None,
        auth_id: str | None = None,
        auth_token: str | None = None,
        params: InputParams | None = None,
    ):
        """Initialize the VobizFrameSerializer.

        Args:
            stream_id: The Vobiz Media Stream ID.
            call_id: The associated Vobiz Call ID (optional, but required for auto hang-up).
            auth_id: Vobiz auth ID (required for auto hang-up).
            auth_token: Vobiz auth token (required for auto hang-up).
            params: Configuration parameters.
        """
        params = params or VobizFrameSerializer.InputParams()
        super().__init__(params)
        self._params: VobizFrameSerializer.InputParams = params

        # Validate hangup-related parameters if auto_hang_up is enabled
        if self._params.auto_hang_up:
            # Validate required credentials
            missing_credentials = []
            if not call_id:
                missing_credentials.append("call_id")
            if not auth_id:
                missing_credentials.append("auth_id")
            if not auth_token:
                missing_credentials.append("auth_token")

            if missing_credentials:
                raise ValueError(
                    f"auto_hang_up is enabled but missing required parameters: {', '.join(missing_credentials)}"
                )

        self._stream_id = stream_id
        self._call_id = call_id
        self._auth_id = auth_id
        self._auth_token = auth_token

        self._vobiz_sample_rate = self._params.vobiz_sample_rate
        self._sample_rate = 0  # Pipeline input rate

        self._input_resampler = create_stream_resampler(
            clear_after_secs=self._params.resampler_clear_after_secs
        )
        self._output_resampler = create_stream_resampler(
            clear_after_secs=self._params.resampler_clear_after_secs
        )
        self._hangup_attempted = False
        self._checkpoints: dict[str, asyncio.Future[bool]] = {}
        self._playback_end = 0.0
        self._protected_playback_end = 0.0
        self._tts_interruptible = True
        self._cleared_since_start = False

    def _play_audio(self, pcm: bytes) -> str:
        """Encode wire-rate PCM and account for audio queued at the peer."""
        audio = g711.pcm_to_ulaw(pcm)
        self._playback_end = (
            max(time.monotonic(), self._playback_end) + len(audio) / self._vobiz_sample_rate
        )
        if not self._tts_interruptible:
            self._protected_playback_end = self._playback_end
        return json.dumps(
            {
                "event": "playAudio",
                "media": {
                    "contentType": "audio/x-mulaw",
                    "sampleRate": self._vobiz_sample_rate,
                    "payload": base64.b64encode(audio).decode("utf-8"),
                },
                "streamId": self._stream_id,
            }
        )

    async def confirm_playback(self, send: Callable[[str | bytes], Awaitable[bool]]) -> bool:
        """Wait for Vobiz to play all audio preceding this checkpoint."""
        if self._cleared_since_start:
            return False
        name = uuid.uuid4().hex
        marker = {"event": "checkpoint", "streamId": self._stream_id, "name": name}
        played = asyncio.get_running_loop().create_future()
        self._checkpoints[name] = played
        try:
            # Unpaced transports can queue a whole utterance ahead of playback.
            # Allow one second beyond that for the acknowledgment.
            queued = max(0.0, self._playback_end - time.monotonic())
            async with asyncio.timeout(queued + 1.0):
                tail = await self._output_resampler.flush()
                if tail and not await send(self._play_audio(tail)):
                    return False
                if played.done() or not await send(json.dumps(marker)):
                    return False
                return await played
        except TimeoutError:
            logger.warning("Vobiz playback checkpoint timed out")
            return False
        finally:
            self._checkpoints.pop(name, None)

    async def setup(self, setup: FrameProcessorSetup):
        """Sets up the serializer with pipeline configuration.

        Args:
            setup: Configuration object containing setup parameters.
        """
        self._sample_rate = self._params.sample_rate or setup.audio_in_sample_rate

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Serializes a Pipecat frame to Vobiz WebSocket format.

        Handles conversion of various frame types to Vobiz WebSocket messages.
        For EndFrames, initiates call termination if auto_hang_up is enabled.

        Args:
            frame: The Pipecat frame to serialize.

        Returns:
            Serialized data as string or bytes, or None if the frame isn't handled.
        """
        if (
            self._params.auto_hang_up
            and not self._hangup_attempted
            and isinstance(frame, (EndFrame, CancelFrame))
        ):
            self._hangup_attempted = True
            await self._hang_up_call()
            return []
        elif isinstance(frame, InterruptionFrame):
            # The output queue keeps protected speech. Clearing the peer's
            # buffer would cut it short and invalidate its playback receipt.
            if not self._tts_interruptible:
                return []
            # clearAudio voids outstanding checkpoints. A delayed clearedAudio
            # can arrive after new audio starts, so invalidate them at send time.
            for played in self._checkpoints.values():
                if not played.done():
                    played.set_result(False)
            self._cleared_since_start = True
            await self._output_resampler.reset()
            # TTSStoppedFrame ends local writes. Vobiz can still be playing
            # protected audio ahead of the interrupted speech in its one queue.
            if time.monotonic() < self._protected_playback_end:
                return []
            self._playback_end = 0.0
            answer = {"event": "clearAudio", "streamId": self._stream_id}
            return [json.dumps(answer)]
        elif isinstance(frame, TTSStartedFrame):
            self._tts_interruptible = frame.interruptible
            self._cleared_since_start = False
            return []
        elif isinstance(frame, TTSStoppedFrame):
            self._tts_interruptible = True
            return []
        elif isinstance(frame, AudioRawFrame):
            pcm = await self._output_resampler.resample(
                frame.audio, frame.sample_rate, self._vobiz_sample_rate
            )
            return [self._play_audio(pcm)] if pcm else []
        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            if self.should_ignore_frame(frame):
                return []
            return [json.dumps(frame.message)]

        # Return None for unhandled frames
        return []

    async def _hang_up_call(self):
        """Hang up the Vobiz call using Vobiz's REST API."""
        try:
            import aiohttp

            auth_id = self._auth_id
            auth_token = self._auth_token
            call_id = self._call_id

            if not call_id or not auth_id or not auth_token:
                missing = []
                if not call_id:
                    missing.append("call_id")
                if not auth_id:
                    missing.append("auth_id")
                if not auth_token:
                    missing.append("auth_token")

                logger.warning(
                    f"Cannot hang up Vobiz call: missing required parameters: {', '.join(missing)}"
                )
                return

            # Vobiz API endpoint for hanging up calls
            endpoint = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/{call_id}/"

            # Create headers for Vobiz authentication
            headers = {
                "X-Auth-ID": auth_id,
                "X-Auth-Token": auth_token,
            }

            # Make the DELETE request to hang up the call
            async with aiohttp.ClientSession() as session:
                async with session.delete(endpoint, headers=headers) as response:
                    if response.status == 204:
                        logger.info(f"Successfully terminated Vobiz call {call_id}")
                    elif response.status == 404:
                        # Call already ended
                        logger.debug(f"Vobiz call {call_id} already terminated")
                    else:
                        error_text = await response.text()

                        logger.error(
                            f"Vobiz call termination failure details - "
                            f"Call ID: {call_id}, "
                            f"HTTP Status: {response.status}, "
                            f"Request URL: {endpoint}, "
                            f"Auth ID: {auth_id[:8]}*****, "
                            f"Response Body: {error_text}"
                        )

        except Exception as e:
            logger.error(
                f"Exception during Vobiz call termination - "
                f"Call ID: {call_id}, "
                f"Auth ID: {auth_id[:8] if auth_id else 'None'}*****, "
                f"Exception: {type(e).__name__}: {e}"
            )

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Deserializes Vobiz WebSocket data to Pipecat frames.

        Handles conversion of Vobiz media events to appropriate Pipecat frames.

        Args:
            data: The raw WebSocket data from Vobiz.

        Returns:
            A Pipecat frame corresponding to the Vobiz event, or None if unhandled.
        """
        try:
            message = json.loads(data)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON message: {data}")
            return []

        if message.get("event") == "playedStream":
            name = message.get("name")
            if (
                isinstance(name, str)
                and message.get("streamId", self._stream_id) == self._stream_id
            ):
                played = self._checkpoints.get(name)
                if played and not played.done():
                    self._playback_end = 0.0
                    self._protected_playback_end = 0.0
                    played.set_result(True)
            return []
        if message.get("event") == "media":
            payload_base64 = message.get("media", {}).get("payload")
            if not payload_base64:
                return []
            payload = base64.b64decode(payload_base64)

            # Input: Convert Vobiz's 8kHz μ-law to PCM at pipeline input rate
            deserialized_data = await ulaw_to_pcm(
                payload, self._vobiz_sample_rate, self._sample_rate, self._input_resampler
            )
            if deserialized_data is None or len(deserialized_data) == 0:
                # Ignoring in case we don't have audio
                return []

            audio_frame = InputAudioRawFrame(
                audio=deserialized_data, num_channels=1, sample_rate=self._sample_rate
            )
            return [audio_frame]
        elif message.get("event") == "dtmf":
            digit = message.get("dtmf", {}).get("digit")

            if not digit:
                return []

            try:
                return [InputDTMFFrame(KeypadEntry(digit))]
            except ValueError:
                # Handle case where string doesn't match any enum value
                return []
        else:
            return []
