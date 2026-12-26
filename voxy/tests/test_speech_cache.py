"""The speech cache: every setting that reaches the audio is in the key, and what was paid for stays found."""

import hashlib
import json
import os
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from voxy.base import _resolve_text_input
from voxy.aix_model import AixSpeechModel
from voxy.base import Speech, SpeechModel
from voxy.elevenlabs_model import ElevenLabsSpeechModel
from voxy.fal_model import FalSpeechModel
from voxy.kokoro_model import KokoroSpeechModel
from voxy.local_clone import (
    ChatterboxSpeechModel,
    LocalCloneSpeechModel,
    Qwen3TTSSpeechModel,
    local_backends,
    register_local_backend,
    reference_profile,
)
from voxy.say_model import SaySpeechModel
from voxy.speech_cache import SpeechCache, cached_synthesizer, speech_key
from voxy.wavutil import write_wav

REFERENCE = reference_profile("clip.wav", "Hello.", backend="chatterbox")


def _key_up_to_0_0_101(model, text, voice, options):
    """As the released versions made it: written out here so that it cannot drift."""
    voice_id = getattr(voice, "segment", None) or getattr(voice, "name", None) or voice
    payload = {
        "v": 1,
        "backend": model.name,
        "model": {a: getattr(model, a, None) for a in ("model_id", "model", "quality")},
        "voice": str(voice_id) if voice_id is not None else None,
        "text": text,
        "options": options,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class Aix:
    """aix's text-to-speech, faked: counts what is paid for."""

    def __init__(self):
        self.paid = 0

    def __call__(self, text, *, response_format, **_):
        self.paid += 1
        return f"{response_format} {self.paid}".encode()


def _silence(text, **_):
    return np.zeros(80, np.float32), 8000


chatterbox = partial(ChatterboxSpeechModel, generate=_silence)
kokoro = partial(KokoroSpeechModel, generate=_silence)
elevenlabs = partial(
    ElevenLabsSpeechModel, api_key="k", client_factory=lambda key: None
)
aix = partial(AixSpeechModel, tts=Aix())


@pytest.mark.parametrize(
    "make, changes",
    [
        (aix, [dict(model="tts-1-hd"), dict(response_format="wav")]),
        (
            partial(FalSpeechModel, tts=Aix()),
            [dict(quality="high"), dict(model_id="m")],
        ),
        (elevenlabs, [dict(model_id="eleven_v3")]),
        (SaySpeechModel, [dict(sample_rate=48000)]),
        (
            chatterbox,
            [
                dict(variant="turbo"),
                dict(variant="multilingual"),
                dict(init={"variant": "other"}),
                dict(gap_ms=7),
                dict(paragraph_gap_ms=7),
                dict(trim=False),
                dict(text_prep=str.upper),
                dict(text_prep=str.lower),
                dict(chunker=lambda text: [[c] for c in text.split()]),
            ],
        ),
        (partial(Qwen3TTSSpeechModel, generate=_silence), [dict(model_id="0.6B")]),
        (kokoro, [dict(init={"voices_file": "v2.bin"})]),
    ],
)
def test_each_setting_that_reaches_the_audio_has_its_own_key(make, changes):
    models = [make(), *(make(**change) for change in changes)]
    keys = [speech_key(m, "Hi there.", "v", {}) for m in models]
    assert len(set(keys)) == len(models)
    assert keys == [speech_key(m, "Hi there.", "v", {}) for m in models]


@pytest.mark.parametrize(
    "make",
    [
        aix,
        elevenlabs,
        SaySpeechModel,
        chatterbox,
        kokoro,
        partial(FalSpeechModel, tts=Aix()),
    ],
)
def test_a_default_model_keeps_the_key_it_always_had(make):
    for options in ({}, {"speed": 1.1}):
        old = _key_up_to_0_0_101(make(), "Hi.", "v", options)
        assert speech_key(make(), "Hi.", "v", options) == old


def test_what_does_not_reach_the_audio_is_not_in_the_key():
    default = speech_key(chatterbox(), "Hi.", "v", {})
    same = [
        dict(threads=2),
        dict(device="cuda"),
        dict(variant="original"),
        dict(rootdir="/x"),
    ]
    for settings in same:
        assert speech_key(chatterbox(**settings), "Hi.", "v", {}) == default
    asked = {"response_format": "opus"}  # the call's own format wins over the model's
    assert speech_key(aix(response_format="wav"), "Hi.", "v", asked) == speech_key(
        aix(), "Hi.", "v", asked
    )


@pytest.mark.parametrize("response_format", ["mp3", "wav"])
def test_a_recording_already_paid_for_is_found_under_its_old_key(
    tmp_path, response_format
):
    tts, cache = Aix(), SpeechCache(tmp_path)
    model = AixSpeechModel(response_format=response_format, tts=tts)
    old = Speech(
        b"paid for", format=response_format, backend="aix", voice="alloy", text="Hi."
    )
    cache[_key_up_to_0_0_101(model, "Hi.", "alloy", {})] = old
    served = cached_synthesizer(model, cache)("Hi.", "alloy")
    assert (served.audio, served.cached, tts.paid) == (b"paid for", True, 0)


def test_a_recording_of_another_setting_under_the_old_key_is_not_served(tmp_path):
    tts, cache = Aix(), SpeechCache(tmp_path)
    model = AixSpeechModel(response_format="wav", tts=tts)
    old = _key_up_to_0_0_101(model, "Hi.", "alloy", {})
    cache[old] = Speech(b"an mp3", format="mp3", backend="aix", voice="alloy")
    synth = cached_synthesizer(model, cache)
    assert synth("Hi.", "alloy").audio == b"wav 1" and synth("Hi.", "alloy").cached
    assert cache[old].audio == b"an mp3"  # still there for who asks for it
    turbo = chatterbox(variant="turbo")
    cache[_key_up_to_0_0_101(turbo, "Hi.", REFERENCE, {})] = Speech(
        b"original's", format="wav"
    )
    assert cached_synthesizer(turbo, cache)("Hi.", REFERENCE).audio != b"original's"


def test_a_default_model_is_not_served_what_another_one_recorded(tmp_path):
    """Both had the same key; the recording of the other one is kept for it."""
    tts, cache = Aix(), SpeechCache(tmp_path)
    default, wav = (
        AixSpeechModel(tts=tts, **kw) for kw in ({}, {"response_format": "wav"})
    )
    cache[_key_up_to_0_0_101(default, "Hi.", "alloy", {})] = Speech(
        b"a wav", format="wav", backend="aix", voice="alloy"
    )
    for _ in range(2):
        assert cached_synthesizer(default, cache)("Hi.", "alloy").audio == b"mp3 1"
        assert cached_synthesizer(wav, cache)("Hi.", "alloy").audio == b"a wav"
    assert tts.paid == 1


def test_a_recording_that_does_not_say_how_it_was_made_is_served_to_a_default_model(
    tmp_path,
):
    cache = SpeechCache(tmp_path)
    model = SaySpeechModel()
    cache[_key_up_to_0_0_101(model, "Hi.", "Daniel", {})] = Speech(b"old", format="wav")
    assert cached_synthesizer(model, cache)("Hi.", "Daniel").audio == b"old"


def test_a_backend_that_was_changed_has_its_own_key():
    shipped = local_backends()["chatterbox"]
    changed = [
        replace(shipped, init={"variant": "turbo"}),
        replace(shipped, max_chars=20),
        replace(shipped, env=replace(shipped.env, requirements=("my-chatterbox==9",))),
        replace(shipped, name="mine"),
        replace(shipped, name="mine", max_chars=20),
    ]
    models = [
        LocalCloneSpeechModel(backend, generate=_silence)
        for backend in (shipped, *changed)
    ]
    keys = [speech_key(m, "Hi there.", "v", {}) for m in models]
    assert len(set(keys)) == len(keys)
    same = LocalCloneSpeechModel(changed[0], generate=_silence, variant="original")
    assert speech_key(same, "Hi there.", "v", {}) == keys[0]


def test_a_chunker_set_later_is_seen():
    model = chatterbox()
    before = speech_key(model, "Hi there.", "v", {})
    model.chunker = lambda text: [[word] for word in text.split()]
    assert speech_key(model, "Hi there.", "v", {}) != before


def test_no_voice_means_the_models_default_one(tmp_path):
    cache = SpeechCache(tmp_path)
    one, other = kokoro(voice="af_heart"), kokoro(voice="am_adam")
    old = Speech(
        write_wav(np.zeros(8), 8000), format="wav", backend="kokoro", voice="af_heart"
    )
    cache[_key_up_to_0_0_101(one, "Hi.", None, {})] = old
    assert cached_synthesizer(one, cache)("Hi.").cached
    assert not cached_synthesizer(other, cache)("Hi.").cached
    assert cached_synthesizer(other, cache)("Hi.").voice == "am_adam"
    assert cached_synthesizer(other, cache)("Hi.", "am_adam").cached  # the same request
    assert cached_synthesizer(other, cache)("Hi.", "").voice == "am_adam"


def test_a_backend_that_says_nothing_works_as_before():
    class Own(SpeechModel):
        name = "own"

    assert speech_key(Own(), "Hi.", "v", {}) == _key_up_to_0_0_101(
        Own(), "Hi.", "v", {}
    )


def test_a_shipped_backend_changed_in_place_has_its_own_key():
    before = speech_key(chatterbox(), "Hi.", "v", {})
    init = local_backends()["chatterbox"].init
    init["variant"] = "turbo"
    try:
        assert speech_key(chatterbox(), "Hi.", "v", {}) != before
    finally:
        init["variant"] = "original"
    assert speech_key(chatterbox(), "Hi.", "v", {}) == before


def test_a_backend_registered_under_a_shipped_name_has_its_own_key():
    shipped = local_backends()["chatterbox"]
    before = speech_key(chatterbox(), "Hi.", "v", {})
    register_local_backend(replace(shipped, max_chars=20))
    try:
        assert speech_key(chatterbox(), "Hi.", "v", {}) != before
    finally:
        register_local_backend(shipped)


class _SaysOtherwise(AixSpeechModel):
    """A subclass that answers in another format than its settings say."""

    def synthesize(self, *args, **kwargs):
        return replace(super().synthesize(*args, **kwargs), format="wav")


@pytest.mark.parametrize("has_old", [True, False])
def test_a_model_whose_answers_say_otherwise_is_still_paid_once(tmp_path, has_old):
    tts, cache = Aix(), SpeechCache(tmp_path)
    model = _SaysOtherwise(tts=tts)
    old = Speech(b"old", format="opus", backend="aix", voice="alloy")
    if has_old:
        cache[_key_up_to_0_0_101(model, "Hi.", "alloy", {})] = old
    synth = cached_synthesizer(model, cache)
    assert [synth("Hi.", "alloy").cached for _ in range(3)] == [False, True, True]
    assert tts.paid == 1
    if has_old:
        opus = AixSpeechModel(tts=tts, response_format="opus")
        assert cached_synthesizer(opus, cache)("Hi.", "alloy").audio == b"old"


def test_a_recording_that_is_there_is_not_replaced_by_an_older_one(tmp_path):
    tts, cache = Aix(), SpeechCache(tmp_path)
    default, wav = (
        AixSpeechModel(tts=tts, **kw) for kw in ({}, {"response_format": "wav"})
    )
    newer = cached_synthesizer(wav, cache)("Hi.", "alloy").audio
    cache[_key_up_to_0_0_101(default, "Hi.", "alloy", {})] = Speech(
        b"old", format="wav"
    )
    cached_synthesizer(default, cache)("Hi.", "alloy")
    assert cached_synthesizer(wav, cache)("Hi.", "alloy").audio == newer


@pytest.mark.parametrize(
    "recorded, is_served", [(None, True), ("id1", True), ("id2", False)]
)
def test_an_old_recording_without_a_voice_is_served_unless_it_names_another(
    tmp_path, recorded, is_served
):
    class Paid:
        name, dflt_voice = "paid", "id1"

        def synthesize(self, text, voice=None, **_):
            return Speech(b"new", format="mp3", voice=recorded)

    cache = SpeechCache(tmp_path)
    cache[_key_up_to_0_0_101(Paid(), "Hi.", None, {})] = Speech(
        b"old", format="mp3", voice=recorded
    )
    assert cached_synthesizer(Paid(), cache)("Hi.").cached is is_served


def test_a_voice_may_be_an_array_and_a_subclass_may_skip_init(tmp_path):
    class Own(AixSpeechModel):
        def __init__(self):
            pass

        def synthesize(self, text, voice=None, **_):
            return Speech(b"x", format="mp3")

    synth = cached_synthesizer(Own(), SpeechCache(tmp_path))
    voice = np.zeros(3)
    assert [synth("Hi.", voice).cached for _ in range(2)] == [False, True]


def test_text_from_a_file_is_chunked_as_its_words(tmp_path):
    script = tmp_path / "text.txt"
    script.write_text("Hi there.")
    model = chatterbox(text_prep=str.upper)
    assert (
        model.cache_settings(script.read_bytes())["chunks"]
        == model.cache_settings("Hi there.")["chunks"]
    )


@pytest.mark.parametrize("before", ["", '<break time="1s"/> ', "[calm] "])
def test_a_string_naming_a_file_is_spoken_as_written(tmp_path, before):
    script = tmp_path / "text.txt"
    script.write_text("Not these words.")
    text = before + str(script)
    assert _resolve_text_input(text) == text


def test_a_path_object_is_refused_with_the_way_out(tmp_path):
    with pytest.raises(TypeError, match="read_text"):
        _resolve_text_input(tmp_path / "text.txt")


class _Say(SaySpeechModel):
    """macOS's ``say``, faked: its recordings tell their sample rate."""

    def synthesize(self, text, voice=None, **_):
        voice = voice or self.dflt_voice
        rate = self.sample_rate
        return Speech(b"x", format="wav", backend="say", voice=voice, sample_rate=rate)


@pytest.mark.parametrize("voice", [None, "Samantha"])
def test_no_voice_does_not_bring_back_a_recording_of_another_setting(tmp_path, voice):
    """No voice was given then: the old key is another one than today's."""
    cache = SpeechCache(tmp_path)
    old = _Say(sample_rate=48000)
    cache[_key_up_to_0_0_101(old, "Hi.", voice, {})] = old.synthesize("Hi.", voice)
    assert cached_synthesizer(_Say(), cache)("Hi.", voice).sample_rate == 22050
    assert cached_synthesizer(old, cache)("Hi.", voice).cached


def test_the_answers_of_a_subclass_are_not_those_of_its_parent(tmp_path):
    cache = SpeechCache(tmp_path)
    converting = cached_synthesizer(_SaysOtherwise(tts=Aix()), cache)
    plain = cached_synthesizer(AixSpeechModel(tts=Aix()), cache)
    assert converting("Hi.", "alloy").format == "wav"
    assert converting("Hi.", "alloy").cached
    assert plain("Hi.", "alloy").format == "mp3"
    assert converting("Hi.", "alloy").format == "wav"  # still its own


def test_a_default_voice_may_be_a_profile(tmp_path):
    cache = SpeechCache(tmp_path)

    class WithProfile(_Say):
        def synthesize(self, text, voice=None, **_):
            return replace(super().synthesize(text), voice=REFERENCE.segment)

    model = WithProfile()
    model.dflt_voice = REFERENCE
    cache[_key_up_to_0_0_101(model, "Hi.", None, {})] = model.synthesize("Hi.")
    assert cached_synthesizer(model, cache)("Hi.").cached


def test_a_local_model_that_skips_init_works_as_before(tmp_path):
    class Own(LocalCloneSpeechModel):
        name = "own"

        def __init__(self):
            pass

        def synthesize(self, text, voice=None, **_):
            return Speech(b"x", format="wav", backend="own", voice=voice)

    class WithBackend(Own):
        def __init__(self):
            self.backend = local_backends()["chatterbox"]

    class OwnSay(_Say):
        def __init__(self):
            self.dflt_voice = "v"

    for model in (Own(), WithBackend(), OwnSay()):
        cache = SpeechCache(tmp_path / type(model).__name__)
        synth = cached_synthesizer(model, cache)
        assert [synth("Hi.", "v").cached for _ in range(2)] == [False, True]


def test_a_recording_of_another_format_replaces_the_earlier_file(tmp_path):
    cache = SpeechCache(tmp_path)
    for format in ("wav", "mp3"):
        cache["k"] = Speech(b"x", format=format, backend="b")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["k.json", "k.mp3"]


def test_the_case_of_a_format_makes_no_other_recording(tmp_path):
    """Where a disk ignores case, ``k.MP3`` and ``k.mp3`` are one file."""
    cache = SpeechCache(tmp_path)
    for audio, format in ((b"1", "MP3"), (b"2", "mp3")):
        cache["k"] = Speech(audio, format=format, backend="b")
        assert cache["k"].audio == audio
    model = AixSpeechModel(tts=Aix())
    old = Speech(b"paid", format="MP3", backend="aix")
    cache[_key_up_to_0_0_101(model, "Hi.", "alloy", {})] = old
    assert cached_synthesizer(model, cache)("Hi.", "alloy").audio == b"paid"


def test_a_write_that_fails_leaves_the_earlier_recording(tmp_path, monkeypatch):
    cache = SpeechCache(tmp_path)
    cache["k"] = Speech(b"earlier", format="wav", backend="b")

    def full(source, target):
        raise OSError("no space left")

    monkeypatch.setattr("voxy.speech_cache.os.replace", full)
    with pytest.raises(OSError):
        cache["k"] = Speech(b"later", format="wav", backend="b")
    assert cache["k"].audio == b"earlier"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["k.json", "k.wav"]
