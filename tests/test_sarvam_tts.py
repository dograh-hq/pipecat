#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
import time
import unittest
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InputDTMFFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.vobiz import VobizFrameSerializer
from pipecat.services.sarvam.tts import SarvamHttpTTSService, SarvamTTSService, _SpeakableTextFilter
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.websocket_transport_helpers import FakeWebSocket, FrameCollector, wait_until
from tests.websocket_transport_helpers import text as websocket_text

V4_FLASH = "bulbul:v4-flash"


class _FakeWebsocket:
    """A Sarvam connection: records what the service sends and answers each
    text message with ``reply_to_text``, if set."""

    def __init__(self, url: str, reply_to_text: str | None):
        self.url = url
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._reply_to_text = reply_to_text
        self._replies: asyncio.Queue[str | None] = asyncio.Queue()

    @property
    def model(self) -> str:
        return parse_qs(urlparse(self.url).query)["model"][0]

    @property
    def configs(self) -> list[dict]:
        return [m["data"] for m in self.sent if m["type"] == "config"]

    async def send(self, message: str):
        self.sent.append(json.loads(message))
        if self._reply_to_text and self.sent[-1]["type"] == "text":
            self._replies.put_nowait(self._reply_to_text)

    async def ping(self):
        pass

    def reply(self, message: dict):
        self._replies.put_nowait(json.dumps(message))

    async def close(self):
        self.state = State.CLOSED
        self._replies.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        reply = await self._replies.get()
        if reply is None:
            raise StopAsyncIteration
        return reply


class _FakeSarvam:
    """Stands in for ``websocket_connect``, opening fake Sarvam connections."""

    def __init__(self, reply_to_text: str | None = None):
        self.reply_to_text = reply_to_text
        self.connections: list[_FakeWebsocket] = []

    async def connect(self, url, **kwargs):
        websocket = _FakeWebsocket(url, self.reply_to_text)
        self.connections.append(websocket)
        return websocket

    @property
    def config(self) -> dict:
        """The last config the service sent."""
        configs = self.connections[-1].configs
        assert configs, "no config message was sent"
        return configs[-1]


@pytest.fixture
def sarvam(monkeypatch) -> _FakeSarvam:
    fake = _FakeSarvam()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake.connect)
    return fake


class _Vobiz(FakeWebSocket):
    fail_next_audio = False

    async def send_text(self, data):
        if self.fail_next_audio and json.loads(data)["event"] == "playAudio":
            self.fail_next_audio = False
            raise OSError("lost audio packet")
        await super().send_text(data)

    def events(self, event):
        return [m for data in self.sent if (m := json.loads(data))["event"] == event]

    def played(self, name):
        self.deliver(websocket_text(json.dumps({"event": "playedStream", "name": name})))


@asynccontextmanager
async def _call(
    sarvam, *, timeout=3, sample_rate=8000, mode=TextAggregationMode.SENTENCE, on_turn_stopped=None
):
    socket = _Vobiz()
    transport = FastAPIWebsocketTransport(
        socket,  # pyright: ignore[reportArgumentType]
        FastAPIWebsocketParams(
            audio_out_enabled=True,
            audio_out_sample_rate=sample_rate,
            audio_out_10ms_chunks=2,
            audio_out_sleep_between_failures=0,
            serializer=VobizFrameSerializer(
                "stream", params=VobizFrameSerializer.InputParams(auto_hang_up=False)
            ),
        ),
    )
    tts = SarvamTTSService(
        api_key="test",
        sample_rate=sample_rate,
        stop_frame_timeout_s=timeout,
        text_aggregation_mode=mode,
    )
    context = LLMContext()
    output = FrameCollector()
    assistant = LLMAssistantAggregator(context)
    if on_turn_stopped:
        assistant.add_event_handler("on_assistant_turn_stopped", on_turn_stopped)
    worker = PipelineWorker(
        Pipeline([transport.input(), tts, transport.output(), output, assistant]),
        enable_rtvi=False,
        cancel_on_idle_timeout=False,
    )
    task = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
    try:
        await wait_until(lambda: sarvam.connections, "Sarvam connection")
        yield worker, socket, output, context
    finally:
        await worker.cancel()
        await task


async def _speak(worker, sarvam, phrase):
    ws = sarvam.connections[-1]
    start = len(ws.sent)
    if isinstance(phrase, TTSSpeakFrame):
        await worker.queue_frame(phrase)
    else:
        await worker.queue_frames(
            [LLMFullResponseStartFrame(), LLMTextFrame(phrase), LLMFullResponseEndFrame()]
        )

    def flushed():
        current = sarvam.connections[-1]
        sent = current.sent[start:] if current is ws else current.sent
        return any(m["type"] == "flush" for m in sent)

    await wait_until(flushed, "Sarvam flush")
    return sarvam.connections[-1]


def _audio(samples):
    return {"type": "audio", "data": {"audio": base64.b64encode(b"\x01\x00" * samples).decode()}}


_FINAL = {"type": "event", "data": {"event_type": "final"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before_audio", "during_synthesis", "queued"])
async def test_interrupted_sarvam_audio_does_not_commit_the_unheard_question(sarvam, stage):
    async with _call(sarvam) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, "Okay. Which day works?")
        if stage != "before_audio":
            ws.reply(_audio(8000))
            if stage == "queued":
                ws.reply(_FINAL)
            await wait_until(lambda: socket.events("playAudio"), "first audio packet")
        await worker.queue_frame(InterruptionFrame())
        await wait_until(lambda: socket.events("clearAudio"), "interruption")
        assert await worker.flush_pipeline()
        assert context.get_messages() == []
        assert not output.of_type(TTSTextFrame)
        assert not socket.events("checkpoint")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
async def test_sarvam_history_waits_for_vobiz_to_play_the_last_partial_chunk(sarvam, mode):
    async with _call(sarvam, mode=mode) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, "Okay. Which day works?")
        ws.reply(_audio(321))
        ws.reply(_FINAL)
        await wait_until(lambda: socket.events("checkpoint"), "playback checkpoint")
        assert [json.loads(m)["event"] for m in socket.sent] == ["playAudio"] * 3 + ["checkpoint"]
        assert not output.of_type(TTSTextFrame)
        socket.played(socket.events("checkpoint")[0]["name"])
        await wait_until(lambda: context.get_messages(), "assistant history")
        assert [m["content"] for m in context.get_messages()] == ["Okay. Which day works?"]
        assert len(socket.events("checkpoint")) == 1


@pytest.mark.asyncio
async def test_standalone_speech_includes_the_resampler_tail_before_the_checkpoint(sarvam):
    async with _call(sarvam, sample_rate=16000) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, TTSSpeakFrame("Thanks."))
        ws.reply(_audio(320))
        ws.reply(_FINAL)
        await wait_until(lambda: socket.events("checkpoint"), "playback checkpoint")
        audio = [base64.b64decode(m["media"]["payload"]) for m in socket.events("playAudio")]
        assert len(audio[0]) == 160
        assert len(audio) == 2 and audio[1]
        assert json.loads(socket.sent[-1])["event"] == "checkpoint"
        socket.played(socket.events("checkpoint")[0]["name"])
        await wait_until(lambda: output.of_type(TTSStoppedFrame), "end of standalone speech")
        assert await worker.flush_pipeline()
        assert [m["content"] for m in context.get_messages()] == ["Thanks."]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["during_synthesis", "pending_checkpoint"])
@pytest.mark.parametrize("in_reply", [False, True])
async def test_uninterruptible_speech_survives_an_interruption(sarvam, stage, in_reply):
    stopped = []

    async def on_turn_stopped(assistant, message):
        stopped.append((message.content, message.interrupted))

    async with _call(sarvam, on_turn_stopped=on_turn_stopped) as (worker, socket, output, context):
        if in_reply:
            await worker.queue_frame(LLMFullResponseStartFrame())
        speech = TTSSpeakFrame("Please stay on the line.")
        speech.interruptible = False
        ws = await _speak(worker, sarvam, speech)
        ws.reply(_audio(160))
        await wait_until(lambda: socket.events("playAudio"), "first audio packet")
        if stage == "pending_checkpoint":
            ws.reply(_FINAL)
            await wait_until(lambda: socket.events("checkpoint"), "playback checkpoint")

        await worker.queue_frame(InterruptionFrame())
        await wait_until(lambda: output.of_type(InterruptionFrame), "interruption")
        assert not socket.events("clearAudio")
        if stage == "during_synthesis":
            ws.reply(_FINAL)
            await wait_until(lambda: socket.events("checkpoint"), "playback checkpoint")

        assert not output.of_type(TTSTextFrame)
        socket.played(socket.events("checkpoint")[0]["name"])
        await wait_until(lambda: output.of_type(TTSStoppedFrame), "end of protected speech")
        assert await worker.flush_pipeline()
        assert [m["content"] for m in context.get_messages()] == [speech.text]
        # The surrounding reply is cut short. Standalone protected speech finishes normally.
        assert stopped == [(speech.text, in_reply)]
        await worker.queue_frame(InterruptionFrame())
        await wait_until(lambda: socket.events("clearAudio"), "normal interruption after speech")


@pytest.mark.asyncio
async def test_late_playback_receipt_cannot_commit_either_turn(sarvam):
    async with _call(sarvam) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, "Which day works?")
        ws.reply(_audio(160))
        ws.reply(_FINAL)
        await wait_until(lambda: socket.events("checkpoint"), "first checkpoint")
        first = socket.events("checkpoint")[0]["name"]
        await worker.queue_frame(InterruptionFrame())
        await wait_until(lambda: socket.events("clearAudio"), "interruption")
        assert await worker.flush_pipeline()
        ws = await _speak(worker, sarvam, "Let me repeat that.")
        ws.reply(_audio(160))
        ws.reply(_FINAL)
        await wait_until(lambda: len(socket.events("checkpoint")) == 2, "second checkpoint")
        second = socket.events("checkpoint")[1]["name"]
        assert first != second
        socket.played(first)
        # An inbound DTMF event is a barrier behind the stale receipt.
        socket.deliver(websocket_text(json.dumps({"event": "dtmf", "dtmf": {"digit": "1"}})))
        await wait_until(lambda: output.of_type(InputDTMFFrame), "DTMF after stale receipt")
        assert not output.of_type(TTSTextFrame)
        socket.played(second)
        socket.played(second)
        await wait_until(lambda: context.get_messages(), "second turn")
        assert [m["content"] for m in context.get_messages()] == ["Let me repeat that."]


@pytest.mark.asyncio
async def test_sarvam_final_after_audio_idle_still_requires_playback(sarvam):
    async with _call(sarvam, timeout=0.2) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, "Which day works?")
        ws.reply(_audio(160))
        await wait_until(lambda: socket.events("playAudio"), "first audio packet")
        # The provider finishes after the normal idle deadline.
        asyncio.get_running_loop().call_later(0.3, ws.reply, _FINAL)
        await wait_until(
            lambda: socket.events("checkpoint") or output.of_type(TTSStoppedFrame),
            "playback checkpoint or expired context",
        )
        assert socket.events("checkpoint")
        assert not output.of_type(TTSTextFrame)
        socket.played(socket.events("checkpoint")[0]["name"])
        await wait_until(lambda: context.get_messages(), "assistant history")
        assert [m["content"] for m in context.get_messages()] == ["Which day works?"]


@pytest.mark.asyncio
async def test_implicit_flush_retires_the_connection_if_the_active_context_expires(sarvam):
    service = SarvamTTSService(api_key="test", stop_frame_timeout_s=0.1)
    async with _running(service):
        ws = sarvam.connections[-1]
        await service.create_audio_context("active")
        await wait_until(lambda: service.has_active_audio_context(), "active context")
        await service.flush_audio()
        assert ws.sent[-1]["type"] == "flush"
        await wait_until(lambda: not service.has_active_audio_context(), "context timeout")
        await wait_until(lambda: ws.state is State.CLOSED, "connection retired")


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [0, 1, 2])
async def test_overlapping_sarvam_flushes_finish_in_request_order(sarvam, completed):
    async with _call(sarvam, timeout=0.2) as (worker, socket, output, context):
        # Speak frames inside one LLM reply can both flush before any audio arrives.
        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                TTSSpeakFrame("First."),
                TTSSpeakFrame("Second."),
                LLMFullResponseEndFrame(),
            ]
        )
        ws = sarvam.connections[-1]
        await wait_until(
            lambda: sum(m["type"] == "flush" for m in ws.sent) == 2, "overlapping flushes"
        )
        # Both replies can arrive before the playback task advances to the second.
        for _ in range(completed):
            ws.reply(_audio(160))
            ws.reply(_FINAL)
        for index in range(completed):
            await wait_until(
                lambda index=index: (
                    len(socket.events("checkpoint")) > index
                    or len(output.of_type(TTSStoppedFrame)) == 2
                ),
                "playback checkpoint",
            )
            assert len(socket.events("checkpoint")) == index + 1
            socket.played(socket.events("checkpoint")[index]["name"])
        await wait_until(lambda: len(output.of_type(TTSStoppedFrame)) == 2, "both contexts ending")
        assert await worker.flush_pipeline()
        expected = ["First.", "Second."][:completed]
        assert [f.text for f in output.of_type(TTSTextFrame)] == expected
        assert " ".join(m["content"] for m in context.get_messages()) == " ".join(expected)
        assert ws.state is (State.OPEN if completed == 2 else State.CLOSED)


@pytest.mark.asyncio
async def test_expired_sarvam_final_cannot_end_the_next_turn(sarvam):
    async with _call(sarvam, timeout=0.1) as (worker, socket, output, context):
        previous = await _speak(worker, sarvam, "First response.")
        previous.reply(_audio(160))
        await wait_until(lambda: output.of_type(TTSStoppedFrame), "expired first turn")
        assert await worker.flush_pipeline()
        current = await _speak(worker, sarvam, "Second response.")
        previous.reply(_FINAL)
        current.reply(_audio(160))
        current.reply(_FINAL)
        await wait_until(
            lambda: socket.events("checkpoint") or len(output.of_type(TTSStoppedFrame)) == 2,
            "second turn playback",
        )
        assert socket.events("checkpoint")
        socket.played(socket.events("checkpoint")[0]["name"])
        await wait_until(lambda: context.get_messages(), "second turn in history")
        assert [m["content"] for m in context.get_messages()] == ["Second response."]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no_audio", "error", "no_final", "write", "no_receipt"])
async def test_unconfirmed_sarvam_speech_is_discarded(sarvam, failure):
    async with _call(sarvam, timeout=0.2) as (worker, socket, output, context):
        ws = await _speak(worker, sarvam, "Which day works?")
        socket.fail_next_audio = failure == "write"
        if failure != "no_audio":
            ws.reply(_audio(320))
        if failure == "error":
            ws.reply({"type": "error", "data": {"message": "synthesis failed"}})
        elif failure != "no_final":
            ws.reply(_FINAL)
        await wait_until(lambda: output.of_type(TTSStoppedFrame), "end of failed turn")
        assert await worker.flush_pipeline()
        assert bool(socket.events("checkpoint")) == (failure == "no_receipt")
        assert not output.of_type(TTSTextFrame)
        assert context.get_messages() == []


class _FakeResponse:
    status = 200

    async def json(self):
        return {"audios": [""], "request_id": "test"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    """Records the JSON body of each POST."""

    def __init__(self):
        self.payloads = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        return _FakeResponse()


class _Passthrough(FrameProcessor):
    """Passes frames on, so the service under test has neighbours."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@asynccontextmanager
async def _running(service: FrameProcessor):
    """Set up and start ``service`` in an output at a rate no Sarvam model defaults to."""
    manager = TaskManager()
    setup = frame_processor_setup(manager, audio_out_sample_rate=16000)
    before, after = _Passthrough(), _Passthrough()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        yield
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def _update(service: FrameProcessor, delta: TTSSettings):
    await service.process_frame(TTSUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)


def _settings(service: SarvamHttpTTSService) -> SarvamHttpTTSService.Settings:
    settings = service.settings
    assert isinstance(settings, SarvamHttpTTSService.Settings)
    return settings


def _service(**settings_kwargs) -> SarvamTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    return SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(**settings_kwargs)
    )


def _http_service(session: _FakeSession, **settings_kwargs) -> SarvamHttpTTSService:
    settings_kwargs.setdefault("model", V4_FLASH)
    return SarvamHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=SarvamHttpTTSService.Settings(**settings_kwargs),
    )


async def _synthesize(service: SarvamHttpTTSService, session: _FakeSession) -> dict:
    """Synthesize on a set-up service and return the payload it posted."""
    async for _ in service.run_tts("hello", "ctx"):
        pass
    return session.payloads[-1]


@pytest.mark.asyncio
async def test_websocket_service_defaults_to_v4_flash(sarvam):
    service = SarvamTTSService(api_key="test-key")

    async with _running(service):
        pass

    assert _settings(service).model == V4_FLASH
    assert sarvam.connections[0].model == V4_FLASH
    assert _settings(service).voice == "shubh_en_narration_gentle"


def test_http_service_defaults_to_v4_flash():
    service = SarvamHttpTTSService(api_key="test-key", aiohttp_session=_FakeSession())  # type: ignore[arg-type]

    assert _settings(service).model == V4_FLASH
    assert _settings(service).voice == "shubh_en_narration_gentle"


def test_bulbul_v3_keeps_its_own_default_voice():
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(model="bulbul:v3")
    )

    assert _settings(service).voice == "shubh"


@pytest.fixture
def warnings():
    """Collect loguru warnings."""
    from loguru import logger

    messages = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler_id)


def _http(session: _FakeSession, **kwargs) -> SarvamHttpTTSService:
    return SarvamHttpTTSService(api_key="test-key", aiohttp_session=session, **kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build",
    [
        # As `pipecat init` generates it: `voice=os.getenv("SARVAM_VOICE_ID")`, no model.
        lambda session: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(voice="priya")
        ),
        lambda session: _http(session, settings=SarvamHttpTTSService.Settings(voice="priya")),
        lambda session: SarvamTTSService(api_key="test-key", voice_id="priya"),
        lambda session: _http(session, voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-voice_id", "http-voice_id"],
)
async def test_a_v3_voice_without_a_model_stays_on_v3(build, sarvam, warnings):
    """v4-flash refuses every v3 voice, so the old default model is kept."""
    session = _FakeSession()
    service = build(session)

    async with _running(service):
        if isinstance(service, SarvamTTSService):
            assert sarvam.connections[0].model == "bulbul:v3"
            request = sarvam.config
        else:
            request = await _synthesize(service, session)

    assert _settings(service).model == "bulbul:v3"
    assert _settings(service).voice == "priya"
    assert request["model"] == "bulbul:v3"
    assert request["speaker"] == "priya"
    assert service.sample_rate == 24000
    assert int(request["speech_sample_rate"]) == 24000
    assert any("'priya'" in m and 'model="bulbul:v3"' in m for m in warnings)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SarvamTTSService(
            api_key="test-key", settings=SarvamTTSService.Settings(model=V4_FLASH, voice="priya")
        ),
        lambda: _http(
            _FakeSession(), settings=SarvamHttpTTSService.Settings(model=V4_FLASH, voice="priya")
        ),
        lambda: SarvamTTSService(api_key="test-key", model=V4_FLASH, voice_id="priya"),
    ],
    ids=["websocket", "http", "websocket-deprecated-model"],
)
def test_an_explicit_model_with_a_v3_voice_is_left_alone(build, warnings):
    service = build()

    assert _settings(service).model == V4_FLASH
    assert _settings(service).voice == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_a_v4_flash_voice_without_a_model_uses_v4_flash(sarvam, warnings):
    service = SarvamTTSService(
        api_key="test-key", settings=SarvamTTSService.Settings(voice="ritu_hi_edtech")
    )

    async with _running(service):
        pass

    assert _settings(service).model == V4_FLASH
    assert sarvam.connections[0].model == V4_FLASH
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_a_runtime_v3_voice_on_v4_flash_is_left_to_the_api(sarvam, warnings):
    """Sarvam rejects the voice with a 400 that names it, so Pipecat neither switches nor warns."""
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(voice="priya"))

    assert _settings(service).model == V4_FLASH
    assert len(sarvam.connections) == 1
    assert sarvam.config["speaker"] == "priya"
    assert not any("bulbul:v3 voice" in m for m in warnings)


@pytest.mark.asyncio
async def test_v4_flash_defaults(sarvam):
    """The service has to land on the same speaker and rate the API defaults to."""
    service = _service()

    async with _running(service):
        pass

    assert _settings(service).voice == "shubh_en_narration_gentle"
    assert service.sample_rate == 24000
    assert sarvam.config["speech_sample_rate"] == "24000"
    assert _settings(service).enable_preprocessing is True


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["bulbul:v3", V4_FLASH])
async def test_both_models_send_every_voice_control(model, sarvam):
    """Sarvam takes pace, pitch, loudness and temperature on v3 and v4-flash alike."""
    service = _service(model=model, voice=None, pitch=0.3, loudness=1.5, pace=1.2, temperature=0.9)

    async with _running(service):
        pass

    config = sarvam.config
    assert config["pitch"] == 0.3
    assert config["loudness"] == 1.5
    assert config["pace"] == 1.2
    assert config["temperature"] == 0.9


@pytest.mark.asyncio
async def test_a_runtime_temperature_update_reaches_v4_flash(sarvam):
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(temperature=0.9))

    assert sarvam.config["temperature"] == 0.9


def test_v4_flash_clamps_pace_to_its_own_range():
    service = _service(pace=2.5)

    assert _settings(service).pace == 2.0


@pytest.mark.asyncio
async def test_switching_to_v4_flash_reconnects_with_its_capabilities(sarvam):
    """The model is pinned on the URL, so the switch needs a new connection."""
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model=V4_FLASH, pitch=0.3))

    first, second = sarvam.connections
    assert first.state is State.CLOSED
    assert second.model == V4_FLASH
    assert sarvam.config["model"] == V4_FLASH
    assert sarvam.config["pitch"] == 0.3
    # bulbul:v4-flash rejects the v3 default, so the voice moves with the model.
    assert _settings(service).voice == "shubh_en_narration_gentle"
    assert sarvam.config["speaker"] == "shubh_en_narration_gentle"


@pytest.mark.asyncio
async def test_a_voice_switched_with_the_model_is_kept(sarvam):
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model=V4_FLASH, voice="ritu_hi_edtech"))

    assert _settings(service).voice == "ritu_hi_edtech"
    assert sarvam.config["speaker"] == "ritu_hi_edtech"


@pytest.mark.asyncio
async def test_an_unsupported_model_update_is_ignored(sarvam):
    service = _service(model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(model="bulbul:v9"))

    assert _settings(service).model == "bulbul:v3"
    assert len(sarvam.connections) == 1
    assert sarvam.connections[0].model == "bulbul:v3"
    # Nothing changed, so no new config is sent.
    assert len(sarvam.connections[0].configs) == 1


@pytest.mark.asyncio
async def test_http_payload_carries_every_voice_control():
    session = _FakeSession()
    service = _http_service(session, pitch=0.3, loudness=1.5, temperature=0.9)

    async with _running(service):
        payload = await _synthesize(service, session)

    assert payload["model"] == V4_FLASH
    assert payload["speaker"] == "shubh_en_narration_gentle"
    assert payload["pitch"] == 0.3
    assert payload["loudness"] == 1.5
    assert payload["temperature"] == 0.9


@pytest.mark.asyncio
async def test_switching_the_http_service_to_v4_flash_takes_its_capabilities():
    """`run_tts` builds the payload from the model config, so the switch has to swap it."""
    session = _FakeSession()
    service = _http_service(session, model="bulbul:v3", voice=None)

    async with _running(service):
        await _update(
            service, SarvamHttpTTSService.Settings(model=V4_FLASH, pitch=0.3, loudness=1.5)
        )
        payload = await _synthesize(service, session)

    assert payload["model"] == V4_FLASH
    assert payload["speaker"] == "shubh_en_narration_gentle"
    assert payload["pitch"] == 0.3


def _error_msg(message: str, request_id: str | None) -> str:
    data = {"message": message}
    if request_id:
        data["request_id"] = request_id
    return json.dumps({"type": "error", "data": data})


@pytest.mark.asyncio
async def test_a_server_error_is_reported_once_and_ends_the_turn(sarvam, monkeypatch):
    """A Sarvam error is reported once, and the turn it cut short ends right away
    instead of waiting out stop_frame_timeout_s."""
    sarvam.reply_to_text = _error_msg("Unable to process text", None)
    service = SarvamTTSService(
        api_key="test-key",
        settings=SarvamTTSService.Settings(model=V4_FLASH),
        stop_frame_timeout_s=10,
    )
    stopped_at = None
    original_push_frame = service.push_frame

    async def push_frame(frame, *args, **kwargs):
        nonlocal stopped_at
        if isinstance(frame, TTSStoppedFrame) and stopped_at is None:
            stopped_at = time.monotonic()
        await original_push_frame(frame, *args, **kwargs)

    monkeypatch.setattr(service, "push_frame", push_frame)

    started_at = time.monotonic()
    down, up = await run_test(
        service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.5)]
    )

    sarvam_errors = [f for f in up if isinstance(f, ErrorFrame) and "TTS Error" in f.error]
    assert len(sarvam_errors) == 1
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1
    assert stopped_at is not None and stopped_at - started_at < 5.0


@pytest.mark.parametrize("settings_cls", [SarvamTTSService.Settings, SarvamHttpTTSService.Settings])
@pytest.mark.parametrize(
    "key, field, value",
    [
        ("voice_id", "voice", "priya"),
        ("speaker", "voice", "priya"),
        ("target_language_code", "language", "hi-IN"),
    ],
)
def test_settings_dicts_accept_the_sarvam_api_names(settings_cls, key, field, value):
    """An unaliased key lands in ``extra``, which never reaches the API."""
    settings = settings_cls.from_mapping({key: value})

    assert getattr(settings, field) == value
    assert settings.extra == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["voice_id", "speaker"])
async def test_a_voice_from_a_settings_dict_is_sent_as_the_speaker(key, sarvam):
    service = _service(model="bulbul:v3")

    async with _running(service):
        await _update(service, SarvamTTSService.Settings.from_mapping({key: "priya"}))

    assert sarvam.config["speaker"] == "priya"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["voice_id", "speaker"])
async def test_a_voice_from_a_settings_dict_reaches_the_http_payload(key):
    session = _FakeSession()
    service = _http_service(session, model="bulbul:v3")

    async with _running(service):
        await _update(service, SarvamHttpTTSService.Settings.from_mapping({key: "priya"}))
        payload = await _synthesize(service, session)

    assert payload["speaker"] == "priya"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_id, expected",
    [("req-a", "TTS Error: bad text (request ID: req-a)"), (None, "TTS Error: bad text")],
)
async def test_an_error_carries_its_request_id(request_id, expected, sarvam):
    sarvam.reply_to_text = _error_msg("bad text", request_id)
    service = _service()

    down, up = await run_test(
        service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.2)]
    )

    errors = [f.error for f in up if isinstance(f, ErrorFrame) and "TTS Error" in f.error]
    assert errors == [expected]
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1


@pytest.mark.asyncio
async def test_dict_id_is_sent_in_the_websocket_config(sarvam):
    service = _service(dict_id="p_5cb7faa6")

    async with _running(service):
        pass

    assert sarvam.config["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_a_runtime_dict_id_update_resends_the_config(sarvam):
    service = _service()

    async with _running(service):
        await _update(service, SarvamTTSService.Settings(dict_id="p_5cb7faa6"))

    assert len(sarvam.connections[0].configs) == 2
    assert sarvam.config["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_dict_id_reaches_the_http_payload():
    session = _FakeSession()
    service = _http_service(session, dict_id="p_5cb7faa6")

    async with _running(service):
        payload = await _synthesize(service, session)

    assert payload["dict_id"] == "p_5cb7faa6"


@pytest.mark.asyncio
async def test_no_dict_id_is_sent_by_default(sarvam):
    service = _service()
    session = _FakeSession()
    http_service = _http_service(session)

    async with _running(service):
        pass
    async with _running(http_service):
        payload = await _synthesize(http_service, session)

    assert "dict_id" not in sarvam.config
    assert "dict_id" not in payload


class TestSpeakableTextFilter(unittest.IsolatedAsyncioTestCase):
    """Sarvam rejects requests holding no target-language character."""

    async def test_punctuation_only_text_is_emptied(self):
        filter = _SpeakableTextFilter()

        # A doubled full stop is split by sentence aggregation, stranding this.
        self.assertEqual(await filter.filter("."), "")
        self.assertEqual(await filter.filter(".."), "")
        self.assertEqual(await filter.filter("…"), "")
        self.assertEqual(await filter.filter(" -- "), "")
        self.assertEqual(await filter.filter("🙂"), "")

    async def test_speakable_text_passes_through_unchanged(self):
        filter = _SpeakableTextFilter()

        for text in (
            "hamare teeno models alag-alag power requirements ke liye bane hain.",
            "दूसरी तरफ, इलेक्ट्रिक मोटर में सीधे बैटरी से ताकत मिलती है।",
            "X45",
            "123",
        ):
            self.assertEqual(await filter.filter(text), text)

    async def test_script_is_not_assumed_to_be_latin(self):
        """Devanagari, Han and Cyrillic are speakable exactly as Latin is."""
        filter = _SpeakableTextFilter()

        for text in ("हाँ", "你好", "да"):
            self.assertEqual(await filter.filter(text), text)


@pytest.mark.asyncio
async def test_failed_sarvam_handshake_does_not_retry_as_a_failed_send(monkeypatch):
    async def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", offline)
    service = _service()
    down, up = await run_test(service, frames_to_send=[TTSSpeakFrame("Hello.")])

    # Setup and the one utterance each attempt to connect once. Even a retry
    # suppressed by handshake backoff would report a third connection error.
    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert [e for e in errors if "Error connecting to Sarvam" in e] == [
        "Error connecting to Sarvam TTS Websocket: offline"
    ] * 2
    assert not any("cannot send text" in e for e in errors)
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1
    assert not any(isinstance(f, TTSTextFrame) for f in down)
