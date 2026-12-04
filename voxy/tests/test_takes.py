"""Tests for voxy.takes: segments, several takes each, reuse and choice."""

from datetime import datetime, timedelta, timezone

import pytest

from voxy.base import Speech
from voxy.takes import Takes, first, segment_key


def _clock():
    t = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    def now():
        t[0] += timedelta(seconds=1)
        return t[0]

    return now


def _fake(calls):
    def synth(text, voice, **options):
        calls.append((text, voice, options))
        return Speech(f"{text}#{len(calls)}".encode(), format="mp3", voice=voice)

    return synth


@pytest.fixture
def takes(tmp_path):
    return Takes(rootdir=tmp_path, clock=_clock())


ARGS = dict(backend="elevenlabs", voice="v1", model="m1")


def test_repeat_segment_is_rendered_once(takes):
    calls = []
    a = takes.speak("Round 1 of 5", synthesize=_fake(calls), **ARGS)
    b = takes.speak("Round  1 of 5", synthesize=_fake(calls), **ARGS)
    assert a == b and len(calls) == 1
    assert calls[0][2] == {"backend": "elevenlabs", "model": "m1"}


def test_other_voice_model_or_settings_is_another_segment(takes):
    calls = []
    takes.speak("Go", synthesize=_fake(calls), **ARGS)
    takes.speak("Go", synthesize=_fake(calls), **{**ARGS, "voice": "v2"})
    takes.speak("Go", synthesize=_fake(calls), **{**ARGS, "model": "m2"})
    takes.speak("Go", synthesize=_fake(calls), settings={"speed": 0.9}, **ARGS)
    assert len(calls) == 4 and len(list(takes)) == 4


def test_takes_metadata_and_choice(takes):
    calls = []
    t1 = takes.speak("Breathe", synthesize=_fake(calls), **ARGS)
    t2 = takes.speak("Breathe", synthesize=_fake(calls), new_take=True, **ARGS)
    key = segment_key("Breathe", **ARGS)
    assert [t.take_id for t in takes.takes(key)] == [t1.take_id, t2.take_id]
    assert takes.chosen(key) == t2  # default: the latest
    assert takes.audio(t2) == b"Breathe#2"
    assert (t1.backend, t1.voice, t1.model, t1.characters, t1.format) == (
        "elevenlabs",
        "v1",
        "m1",
        7,
        "mp3",
    )
    assert t1.created < t2.created
    takes.pin(key, t1.take_id)
    assert takes.speak("Breathe", synthesize=_fake(calls), **ARGS) == t1
    takes.pin(key, None)
    assert takes.chosen(key) == t2
    with pytest.raises(KeyError):
        takes.pin(key, "nope")
    assert Takes(takes.store, choose=first).chosen(key) == t1


def test_any_byte_store_works():
    store = {}
    calls = []
    t = Takes(store).speak("Hi", synthesize=_fake(calls), **ARGS)
    assert set(store) == {
        f"{t.key}/segment.json",
        f"{t.key}/{t.take_id}.json",
        f"{t.key}/{t.take_id}.mp3",
    }
    assert Takes(store).missing(["Hi", "Bye"], **ARGS) == ["Bye"]
    assert Takes(store).speech(t).cached
    assert Takes(store, synthesize=_fake(calls)).speak("Bye", **ARGS).text == "Bye"


def test_segments_are_listed_from_a_store_with_windows_separators():
    store = {}
    t = Takes(store).speak("Hi", synthesize=_fake([]), **ARGS)
    windows = {k.replace("/", "\\"): v for k, v in store.items()}
    assert list(Takes(windows)) == [t.key]
