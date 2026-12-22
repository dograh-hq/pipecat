#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise estimated timestamps on Pipecat's actual output queue."""

import asyncio

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    SpeechBoundaryFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.tests.mock_tts_service import MockTTSService
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.word_timestamp_utils import estimate_word_end_times


def test_pause_aware_weights():
    # sqrt(4) + 1.5 for the interior pause, sqrt(1), sqrt(9).
    assert estimate_word_end_times(["wait,", "a", "minute123!"], 7.5) == pytest.approx(
        [3.5, 4.5, 7.5]
    )
    assert estimate_word_end_times(["क।", "?"], 3.5) == pytest.approx([2.5, 3.5])
    assert estimate_word_end_times(["..."], 0) == []


def audio(ms, context):
    return TTSAudioRawFrame(b"\x01\x00" * (16 * ms), 16000, 1, context_id=context)


class Output(BaseOutputTransport):
    def __init__(self):
        super().__init__(
            TransportParams(
                audio_out_enabled=True,
                audio_out_sample_rate=16000,
                audio_out_end_silence_secs=0,
                audio_out_10ms_chunks=2,
            )
        )
        self.fail_after = None
        self.played = 0
        self.words = []
        self.block_after = None
        self.release = asyncio.Event()
        self.add_event_handler("on_after_push_frame", self.observe)

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame):
        if not isinstance(frame, TTSAudioRawFrame):
            return True
        if self.block_after is not None and self.played >= self.block_after:
            await self.release.wait()
        if self.fail_after is not None and self.played >= self.fail_after:
            return False
        self.played += frame.num_frames // 16
        return True

    def observe(self, _, frame):
        if isinstance(frame, InterruptionFrame):
            self.release.set()
        if isinstance(frame, TTSTextFrame):
            self.words.append((self.played, frame))


class StreamingService(MockTTSService):
    """Deliver the audio for all requests together, as a WebSocket receive loop would."""

    complete = True

    async def run_tts(self, text, context_id):
        yield None

    async def flush_audio(self, context_id=None):
        await self.append_to_audio_context(context_id, audio(300, context_id))
        if self.complete:
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id))
            await self.remove_audio_context(context_id)


@pytest.mark.asyncio
async def test_streaming_shared_flush_and_queued_contexts():
    service = StreamingService(
        sample_rate=16000, estimate_word_timestamps=True, pause_frame_processing=False
    )
    output = Output()
    first = AggregatedTextFrame("Good,", TextType.SENTENCE)
    second = AggregatedTextFrame("day.", TextType.SENTENCE)
    await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            first,
            second,
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("Next", append_to_context=False),
        ],
    )
    words = [word for _, word in output.words]
    assert [word.text for word in words] == ["Good,", "day.", "Next"]
    assert [word.segment_id for word in words[:2]] == [first.id, second.id]
    assert [word.append_to_context for word in words] == [True, True, False]
    assert [word.estimated_word_end for word in words] == pytest.approx(
        [0.3 * 3.5 / (3.5 + 3**0.5), 0.3, 0.3]
    )
    assert all(word.pts is not None and word.text_type == TextType.WORD for word in words)
    assert [ms for ms, _ in output.words] == [220, 300, 600]


@pytest.mark.asyncio
async def test_inline_synthesis_resets_per_sentence_and_context_commits_once():
    output = Output()
    context = LLMContext()
    assistant = LLMContextAggregatorPair(context).assistant()
    service = MockTTSService(
        sample_rate=16000, estimate_word_timestamps=True, mock_audio_duration_ms=100, frame_delay=0
    )
    await run_test(
        Pipeline([service, output, assistant]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Hi my.", TextType.SENTENCE),
            AggregatedTextFrame("Good afternoon!", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    assert [word.estimated_word_end for _, word in output.words] == pytest.approx(
        [0.05, 0.1, 0.14, 0.2]
    )
    assert context.messages == [{"role": "assistant", "content": "Hi my. Good afternoon!"}]


@pytest.mark.asyncio
async def test_speak_commits_after_partial_last_chunk():
    output = Output()
    context = LLMContext()
    assistant = LLMContextAggregatorPair(context).assistant()
    service = MockTTSService(
        sample_rate=16000, estimate_word_timestamps=True, mock_audio_duration_ms=105, frame_delay=0
    )
    await run_test(
        Pipeline([service, output, assistant]),
        frames_to_send=[TTSSpeakFrame("Hello there.")],
    )
    assert [(ms, w.text) for ms, w in output.words] == [(60, "Hello"), (120, "there.")]
    assert context.messages == [{"role": "assistant", "content": "Hello there."}]


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [True, False])
async def test_interruption_only_releases_words_with_known_duration_and_written_audio(complete):
    service = StreamingService(sample_rate=16000, estimate_word_timestamps=True)
    service.complete = complete
    output = Output()
    output.block_after = 160
    await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            TTSSpeakFrame("One two"),
            WaitUntilFrame(lambda: output.played == 160),
            InterruptionFrame(),
        ],
    )
    assert [w.text for _, w in output.words] == (["One"] if complete else [])


@pytest.mark.asyncio
async def test_write_failures_do_not_advance_words():
    service = MockTTSService(
        sample_rate=16000, estimate_word_timestamps=True, mock_audio_duration_ms=100, frame_delay=0
    )
    output = Output()
    output.fail_after = 60
    await run_test(Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")])
    assert [word.text for _, word in output.words] == ["One"]


@pytest.mark.asyncio
@pytest.mark.parametrize("push_text_frames", [True, False])
async def test_native_word_timestamps_take_priority(push_text_frames):
    class NativeService(MockTTSService):
        async def run_tts(self, text, context_id):
            await self.add_word_timestamps([("One", 0.0), ("two", 0.06)], context_id)
            yield audio(100, context_id)

    service = NativeService(
        sample_rate=16000, estimate_word_timestamps=True, push_text_frames=push_text_frames
    )
    output = Output()
    await run_test(Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")])
    words = [word for _, word in output.words]
    assert [w.text for w in words] == ["One", "two"]
    assert all(w.estimated_word_end is None for w in words)
    assert words[1].pts - words[0].pts == 60_000_000


@pytest.mark.asyncio
async def test_default_is_untimed_and_custom_types_are_preserved():
    for kwargs, text_type in [
        ({}, TextType.SENTENCE),
        ({"estimate_word_timestamps": True}, "custom"),
    ]:
        service = MockTTSService(
            sample_rate=16000, mock_audio_duration_ms=100, frame_delay=0, **kwargs
        )
        output = Output()
        await run_test(
            Pipeline([service, output]),
            frames_to_send=[TTSSpeakFrame("One two", text_type=text_type)],
        )
        assert [(w.text, w.text_type, w.estimated_word_end) for _, w in output.words] == [
            ("One two", text_type, None)
        ]


@pytest.mark.asyncio
async def test_partial_synthesis_error_suppresses_estimates():
    class FailingService(MockTTSService):
        async def run_tts(self, text, context_id):
            yield audio(60, context_id)
            yield ErrorFrame(error="Incomplete synthesis")

    service = FailingService(sample_rate=16000, estimate_word_timestamps=True)
    output = Output()
    frames, _ = await run_test(
        Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("Only part arrived.")]
    )
    assert output.played == 60
    assert not output.words
    assert [f.synthesis_failed for f in frames if isinstance(f, TTSStoppedFrame)] == [True]


@pytest.mark.asyncio
async def test_timed_out_stream_never_counts_the_whole_sentence():
    service = StreamingService(
        sample_rate=16000, estimate_word_timestamps=True, stop_frame_timeout_s=0.1
    )
    service.complete = False
    output = Output()
    frames, _ = await run_test(
        Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("Only part arrived.")]
    )
    assert output.played == 300
    assert not output.words
    assert [f.synthesis_failed for f in frames if isinstance(f, TTSStoppedFrame)] == [True]


@pytest.mark.asyncio
async def test_uninterruptible_words_follow_preserved_audio():
    service = StreamingService(sample_rate=16000, estimate_word_timestamps=True)
    output = Output()
    output.block_after = 160
    speak = TTSSpeakFrame("One two")
    speak.interruptible = False
    await run_test(
        Pipeline([service, output]),
        frames_to_send=[speak, WaitUntilFrame(lambda: output.played == 160), InterruptionFrame()],
    )
    assert [(word.text, word.interruptible) for _, word in output.words] == [
        ("One", False),
        ("two", False),
    ]


@pytest.mark.asyncio
async def test_custom_segment_duration_is_excluded_from_next_estimate():
    service = MockTTSService(
        sample_rate=16000, estimate_word_timestamps=True, mock_audio_duration_ms=100, frame_delay=0
    )
    output = Output()
    await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Special", "custom"),
            AggregatedTextFrame("One two", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    assert [w.text for _, w in output.words] == ["Special", "One", "two"]
    assert output.words[0][1].estimated_word_end is None
    assert [w.estimated_word_end for _, w in output.words[1:]] == pytest.approx([0.15, 0.2])


@pytest.mark.asyncio
async def test_late_completion_releases_words_before_aggregation():
    output = Output()
    written = asyncio.Event()

    def on_audio(_, frame):
        if isinstance(frame, TTSAudioRawFrame) and output.played == 100:
            written.set()

    output.add_event_handler("on_after_push_frame", on_audio)

    class LateService(StreamingService):
        async def flush_audio(self, context_id=None):
            await self.append_to_audio_context(context_id, audio(100, context_id))
            await asyncio.wait_for(written.wait(), timeout=2)
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id))
            await self.remove_audio_context(context_id)

    service = LateService(sample_rate=16000, estimate_word_timestamps=True)
    context = LLMContext()
    assistant = LLMContextAggregatorPair(context).assistant()
    await run_test(
        Pipeline([service, output, assistant]), frames_to_send=[TTSSpeakFrame("One two")]
    )
    assert [(ms, word.text) for ms, word in output.words] == [(100, "One"), (100, "two")]
    assert context.messages == [{"role": "assistant", "content": "One two"}]


@pytest.mark.asyncio
async def test_no_audio_produces_no_words():
    class SilentService(StreamingService):
        async def flush_audio(self, context_id=None):
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id))
            await self.remove_audio_context(context_id)

    service = SilentService(sample_rate=16000, estimate_word_timestamps=True)
    output = Output()
    await run_test(Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("No audio")])
    assert not output.words


@pytest.mark.parametrize(
    "punctuation", [";", "…", "؟", "。", "；", "!”", '?"', "।»", "。）", "،", ","]
)
def test_pause_after_multilingual_punctuation_and_closing_delimiters(punctuation):
    assert estimate_word_end_times(["a" + punctuation, "b"], 3.5) == pytest.approx([2.5, 3.5])


@pytest.mark.asyncio
async def test_native_then_untimed_requests_within_one_context():
    class MixedTiming(MockTTSService):
        async def run_tts(self, text, context_id):
            if text.startswith("Native"):
                await self.add_word_timestamps([("Native", 0.0)], context_id)
            yield audio(100, context_id)

    service = MixedTiming(sample_rate=16000, estimate_word_timestamps=True)
    frames, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Native", TextType.SENTENCE),
            AggregatedTextFrame("One two", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    words = [f for f in frames if isinstance(f, TTSTextFrame)]
    assert [f.text for f in words] == ["Native", "One", "two"]
    assert next(f for f in frames if isinstance(f, LLMFullResponseEndFrame)).sync_with_audio
    assert words[0].estimated_word_end is None
    assert [f.estimated_word_end for f in words[1:]] == pytest.approx([0.15, 0.2])
    assert [f.pts for f in frames if isinstance(f, (TTSStoppedFrame, LLMFullResponseEndFrame))] == [
        words[-1].pts,
        words[-1].pts,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("send_boundaries", [False, True])
async def test_provider_managed_context_with_implicit_boundaries(send_boundaries):
    class BareService(TTSService):
        async def run_tts(self, text, context_id):
            await self.create_audio_context(context_id)
            if send_boundaries:
                yield TTSStartedFrame()
            yield audio(100, context_id)

        async def on_turn_context_completed(self):
            if send_boundaries and (context_id := self.get_active_audio_context_id()):
                await self.append_to_audio_context(context_id, TTSStoppedFrame())
            await super().on_turn_context_completed()

    service = BareService(
        sample_rate=16000,
        estimate_word_timestamps=True,
        settings=TTSSettings(model=None, voice=None, language=None),
    )
    output = Output()
    frames, _ = await run_test(
        Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")]
    )
    assert [
        type(f) for f in frames if isinstance(f, (TTSStartedFrame, TTSTextFrame, TTSStoppedFrame))
    ] == [TTSStartedFrame, TTSTextFrame, TTSTextFrame, TTSStoppedFrame]
    assert [(ms, word.text) for ms, word in output.words] == [(60, "One"), (100, "two")]


@pytest.mark.asyncio
async def test_streaming_custom_before_audio_and_then_inline_request():
    class CustomFirst(MockTTSService):
        async def run_tts(self, text, context_id):
            if text.startswith("Special"):
                yield None
            else:
                # Custom audio arrives after its text, before the inline audio.
                await self.append_to_audio_context(context_id, audio(100, context_id))
                yield audio(100, context_id)

    service = CustomFirst(sample_rate=16000, estimate_word_timestamps=True)
    frames, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Special", "custom"),
            AggregatedTextFrame("One two", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    words = [f for f in frames if isinstance(f, TTSTextFrame)]
    assert [f.text for f in words] == ["Special", "One", "two"]
    assert [f.estimated_word_end for f in words[1:]] == pytest.approx([0.15, 0.2])


@pytest.mark.asyncio
async def test_transport_that_suppresses_written_audio_still_releases_words():
    class SuppressAudio(Output):
        unwritten_audio_is_failure = False

        async def write_frame(self, frame):
            await super().write_frame(frame)
            return not isinstance(frame, TTSAudioRawFrame)

    service = StreamingService(sample_rate=16000, estimate_word_timestamps=True)
    output = SuppressAudio()
    frames, _ = await run_test(
        Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")]
    )
    assert not any(isinstance(f, TTSAudioRawFrame) for f in frames)
    assert [(ms, word.text) for ms, word in output.words] == [(160, "One"), (300, "two")]


@pytest.mark.asyncio
async def test_audio_only_transport_preserves_spoken_text_for_the_assistant():
    class AudioOnly(Output):
        async def write_frame(self, frame):
            if not isinstance(frame, TTSAudioRawFrame):
                return False
            return await super().write_frame(frame)

    service = StreamingService(sample_rate=16000, estimate_word_timestamps=True)
    output = AudioOnly()
    await run_test(Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")])
    assert [word.text for _, word in output.words] == ["One", "two"]


@pytest.mark.asyncio
async def test_skipped_frames_remain_between_streamed_sentences():
    service = StreamingService(
        sample_rate=16000, estimate_word_timestamps=True, skip_text_types=["code"]
    )
    output = Output()
    frames, _ = await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("One two", TextType.SENTENCE),
            AggregatedTextFrame("some code", "code"),
            AggregatedTextFrame("red fox", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    assert [
        f.text
        for f in frames
        if isinstance(f, TTSTextFrame)
        or (isinstance(f, AggregatedTextFrame) and f.text_type == "code")
    ] == ["One", "two", "some code", "red", "fox"]
    assert isinstance(
        next(f for f in reversed(frames) if isinstance(f, (TTSTextFrame, LLMFullResponseEndFrame))),
        LLMFullResponseEndFrame,
    )


@pytest.mark.asyncio
async def test_unusable_transport_does_not_forward_pending_words():
    class Disconnected(Output):
        async def write_frame(self, frame):
            if isinstance(frame, TTSTextFrame):
                await self.set_usable(False)
                return False
            return await super().write_frame(frame)

    service = StreamingService(sample_rate=16000, estimate_word_timestamps=True)
    output = Disconnected()
    await run_test(Pipeline([service, output]), frames_to_send=[TTSSpeakFrame("One two")])
    assert not output.is_usable
    assert not output.words


@pytest.mark.asyncio
async def test_native_timing_orders_skipped_text_on_the_provider_clock():
    class NativeFlush(StreamingService):
        async def flush_audio(self, context_id=None):
            await self.add_word_timestamps([("One", 0.0), ("two", 0.12)], context_id)
            await super().flush_audio(context_id)

    service = NativeFlush(
        sample_rate=16000, estimate_word_timestamps=True, skip_text_types=["code"]
    )
    output = Output()
    frames, _ = await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("One two", TextType.SENTENCE),
            AggregatedTextFrame("some code", "code"),
            LLMFullResponseEndFrame(),
        ],
    )
    text = [
        f
        for f in frames
        if isinstance(f, TTSTextFrame)
        or (isinstance(f, AggregatedTextFrame) and f.text_type == "code")
    ]
    assert [f.text for f in text] == ["One", "two", "some code"]
    assert text[2].pts == text[1].pts
    assert text[1].pts - text[0].pts == 120_000_000
    assert not next(f for f in frames if isinstance(f, LLMFullResponseEndFrame)).sync_with_audio


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_standalone_estimates_do_not_route_a_later_response_to_audio(interrupt):
    service = MockTTSService(
        sample_rate=16000, estimate_word_timestamps=True, mock_audio_duration_ms=100, frame_delay=0
    )
    output = Output()
    output.block_after = 60 if interrupt else None
    frames, _ = await run_test(
        Pipeline([service, output]),
        frames_to_send=[
            TTSSpeakFrame("One two"),
            WaitUntilFrame(lambda: len(output.words) == (1 if interrupt else 2)),
            *([InterruptionFrame()] if interrupt else []),
            LLMFullResponseStartFrame(),
            LLMFullResponseEndFrame(),
        ],
    )
    end = next(f for f in frames if isinstance(f, LLMFullResponseEndFrame))
    assert not end.sync_with_audio
    assert end.pts is None


@pytest.mark.asyncio
@pytest.mark.parametrize("native_reply", [True, False])
async def test_standalone_speech_during_a_reply_preserves_its_last_word_timing(native_reply):
    class MixedTiming(MockTTSService):
        async def run_tts(self, text, context_id):
            if (text.strip() == "Reply") == native_reply:
                await self.add_word_timestamps([(text.strip(), 0.02)], context_id)
            yield audio(100, context_id)

    service = MixedTiming(sample_rate=16000, estimate_word_timestamps=True)
    frames, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Reply", TextType.SENTENCE),
            TTSSpeakFrame("Aside", append_to_context=False),
            LLMFullResponseEndFrame(),
        ],
    )
    reply, aside = [f for f in frames if isinstance(f, TTSTextFrame)]
    assert (reply.text, aside.text) == ("Reply", "Aside")
    assert reply.context_id != aside.context_id
    end = next(f for f in frames if isinstance(f, LLMFullResponseEndFrame))
    assert end.pts == reply.pts
    assert end.sync_with_audio is (not native_reply)
