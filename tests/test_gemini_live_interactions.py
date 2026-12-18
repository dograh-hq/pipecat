"""Offline checks for the Live Interactions wire protocol."""

import base64
import json
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import SpeechOutputAudioRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live_interactions import events
from pipecat.services.google.gemini_live_interactions.llm import GeminiLiveInteractionsLLMService


@pytest.mark.asyncio
async def test_duplex_session_and_audio():
    service = GeminiLiveInteractionsLLMService(api_key="test")
    service._context = LLMContext([{"role": "system", "content": "Say hello."}])
    body = await service._create_body()
    assert body["model"] == "gemini-live-duplex-1"
    assert body["store"] is False
    assert body["system_instruction"] == "Say hello."
    assert body["generation_config"]["audio_config"]["input_stream"] == "audio/pcm;rate=16000"
    assert service._uses_keepalive()

    service.push_frame = AsyncMock()
    pcm = b"\x01\x00" * 240
    message = json.dumps(
        {"event_type": "output.audio.append", "data": base64.b64encode(pcm).decode()}
    )
    for event in events.parse_server_events(message):
        await service._handle_server_event(event)
    service.push_frame.assert_awaited_once()
    frame = service.push_frame.await_args.args[0]
    assert isinstance(frame, SpeechOutputAudioRawFrame)
    assert (frame.audio, frame.sample_rate, frame.num_channels) == (pcm, 24000, 1)
