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
    return Takes(rootdir=tmp_path, clock=_clock(), voices={})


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


# canonical keys, concurrent adds -------------------------------------------------------

LIB = {
    "sarah": {
        "name": "sarah",
        "aliases": ["Sarah"],
        "profiles": {
            "elevenlabs": {
                "segment": "voice-id-1",
                "speaker_id": 1,
                "model_type": "elevenlabs",
                "sample_rate": 24000,
            }
        },
    }
}


def test_a_library_name_and_its_voice_id_are_one_segment(tmp_path):
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices=LIB)
    calls = []
    a = takes.speak("Go", backend="elevenlabs", voice="Sarah", model="m1", synthesize=_fake(calls))
    b = takes.speak("Go", backend="ElevenLabs", voice="voice-id-1", model="m1", synthesize=_fake(calls))
    assert a == b and len(calls) == 1 and len(list(takes)) == 1


def test_no_model_is_the_backends_default_model(tmp_path, monkeypatch):
    from voxy import takes as takes_module

    monkeypatch.setattr(takes_module, "_default_model", lambda backend: "m-default")
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices={})
    calls = []
    a = takes.speak("Go", backend="elevenlabs", voice="v", synthesize=_fake(calls))
    b = takes.speak("Go", backend="elevenlabs", voice="v", model="m-default", synthesize=_fake(calls))
    assert a == b and len(calls) == 1
    assert takes.missing(["Go"], backend="elevenlabs", voice="v") == []


def test_a_segment_kept_under_the_key_of_the_arguments_as_given_is_still_found(tmp_path, monkeypatch):
    from voxy import takes as takes_module

    store = {}
    calls = []
    old = Takes(store, clock=_clock(), canonical=None)  # how an older voxy keyed it
    kept = old.speak("Go", backend="elevenlabs", voice="Sarah", model=None, synthesize=_fake(calls))
    monkeypatch.setattr(takes_module, "_default_model", lambda backend: "m-default")
    new = Takes(store, clock=_clock(), voices=LIB)
    assert new.speak("Go", backend="elevenlabs", voice="Sarah", synthesize=_fake(calls)) == kept
    assert len(calls) == 1 and new.missing(["Go"], backend="elevenlabs", voice="Sarah") == []


def test_concurrent_adds_to_one_new_segment_keep_every_take(tmp_path):
    import threading

    takes = Takes(rootdir=tmp_path, voices={})  # the real clock: distinct take ids
    barrier = threading.Barrier(6)
    added = []

    def add(i):
        barrier.wait(10)
        added.append(
            takes.add(Speech(b"x%d" % i, format="mp3"), text="Go", **ARGS)
        )

    threads = [threading.Thread(target=add, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    key = segment_key("Go", **ARGS)
    assert len(added) == 6
    assert {t.take_id for t in takes.takes(key)} == {t.take_id for t in added}


def test_a_take_listed_only_by_an_older_segment_record_counts(tmp_path):
    import json

    takes = Takes(rootdir=tmp_path, clock=_clock(), voices={})
    t = takes.speak("Go", synthesize=_fake([]), **ARGS)
    record = json.loads(takes.store[f"{t.key}/segment.json"])
    assert "takes" not in record  # new segments do not list their takes
    record["takes"] = [t.take_id, "ghost-without-metadata"]
    takes.store[f"{t.key}/segment.json"] = json.dumps(record).encode()
    assert [x.take_id for x in takes.takes(t.key)] == [t.take_id]
    takes.pin(t.key, t.take_id)


def test_two_characters_on_one_stock_voice_are_two_segments(tmp_path):
    lib = {
        name: {
            "name": name,
            "profiles": {
                "aix": {
                    "segment": "shimmer", "speaker_id": 1, "model_type": "aix",
                    "sample_rate": 24000, "metadata": {"character": True, "direction": direction},
                }
            },
        }
        for name, direction in (("napoleon", "pompous"), ("hannibal", "grim"))
    }
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices=lib)
    calls = []
    a = takes.speak("Go", backend="aix", voice="napoleon", synthesize=_fake(calls))
    b = takes.speak("Go", backend="aix", voice="hannibal", synthesize=_fake(calls))
    assert a != b and len(calls) == 2
    assert takes.missing(["Go"], backend="aix", voice="hannibal") == []


def test_a_new_take_of_an_older_segment_joins_it_and_keeps_its_pin(tmp_path, monkeypatch):
    from voxy import takes as takes_module

    store, calls = {}, []
    old = Takes(store, clock=_clock(), canonical=None)
    first_take = old.speak("Go", backend="elevenlabs", voice="Sarah", synthesize=_fake(calls))
    old.pin(first_take.key, first_take.take_id)
    monkeypatch.setattr(takes_module, "_default_model", lambda backend: "m-default")
    new = Takes(store, clock=_clock(), voices=LIB)
    second = new.speak("Go", backend="elevenlabs", voice="Sarah", new_take=True, synthesize=_fake(calls))
    assert second.key == first_take.key and len({t.key for t in map(new.chosen, list(new))}) == 1
    assert new.speak("Go", backend="elevenlabs", voice="Sarah", synthesize=_fake(calls)) == first_take


def test_a_stray_json_file_in_a_segment_folder_is_not_a_take(tmp_path):
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices={})
    t = takes.speak("Go", synthesize=_fake([]), **ARGS)
    takes.store[f"{t.key}/notes.json"] = b'["not", "a", "take"]'
    takes.store[f"{t.key}/20260101T000000000000-abcdef.json"] = b'{"unknown": 1}'
    assert [x.take_id for x in takes.takes(t.key)] == [t.take_id]
    assert takes.speak("Go", synthesize=_fake([]), **ARGS) == t


def test_a_cloned_voice_with_a_voice_id_in_its_metadata_still_shares_its_key_with_the_id(tmp_path):
    lib = {
        "ada": {
            "name": "ada",
            "profiles": {
                "elevenlabs": {
                    "segment": "v-ada", "speaker_id": 1, "model_type": "elevenlabs",
                    "sample_rate": 24000, "metadata": {"voice_id": "v-ada"},
                }
            },
        }
    }
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices=lib)
    calls = []
    a = takes.speak("Go", backend="elevenlabs", voice="ada", model="m1", synthesize=_fake(calls))
    b = takes.speak("Go", backend="elevenlabs", voice="v-ada", model="m1", synthesize=_fake(calls))
    assert a == b and len(calls) == 1


def test_a_character_is_keyed_by_what_it_adds_not_by_how_its_name_is_spelled(tmp_path):
    def library(direction, name="bob", aliases=("Bobby",)):
        return {name: {"name": name, "aliases": list(aliases), "profiles": {"aix": {
            "segment": "shimmer", "speaker_id": 1, "model_type": "aix", "sample_rate": 24000,
            "metadata": {"character": True, "direction": direction}}}}}

    calls = []
    a = Takes(rootdir=tmp_path, clock=_clock(), voices=library("calm")).speak(
        "Go", backend="aix", voice="bob", synthesize=_fake(calls))
    again = Takes(rootdir=tmp_path, clock=_clock(), voices=library("calm")).speak(
        "Go", backend="aix", voice="Bobby", synthesize=_fake(calls))
    edited = Takes(rootdir=tmp_path, clock=_clock(), voices=library("furious")).speak(
        "Go", backend="aix", voice="bob", synthesize=_fake(calls))
    assert a == again and len(calls) == 2 and edited != a


def test_a_library_record_with_missing_profile_fields_names_the_voice():
    from voxy.takes import segment_key

    bad = {"sarah": {"name": "sarah", "profiles": {"elevenlabs": {"segment": "v"}}}}
    takes = Takes({}, clock=_clock(), voices=bad)
    keys = takes.keys_for("Go", backend="elevenlabs", voice="sarah", model="m1")
    assert keys == [segment_key("Go", backend="elevenlabs", voice="sarah", model="m1")]  # as given
    from voxy.library import profile_from_record

    with pytest.raises(ValueError, match="sarah"):
        profile_from_record(bad["sarah"], "elevenlabs")


def test_an_object_keyed_by_a_memory_address_is_refused_and_a_dataclass_is_stable():
    from dataclasses import dataclass

    from voxy.takes import segment_key

    class Opaque:
        pass

    with pytest.raises(TypeError, match="memory address"):
        segment_key("Go", backend="b", voice="v", settings={"x": Opaque()})

    @dataclass
    class Knob:
        level: int

    a = segment_key("Go", backend="b", voice="v", settings={"k": Knob(3)})
    assert a == segment_key("Go", backend="b", voice="v", settings={"k": Knob(3)})
    assert a != segment_key("Go", backend="b", voice="v", settings={"k": Knob(4)})


def test_a_dataclass_or_set_setting_is_keyed_stably_and_saved(tmp_path):
    from dataclasses import dataclass

    from voxy.takes import segment_key

    @dataclass
    class Knob:
        level: int

    @dataclass
    class Other:
        level: int

    k = lambda s: segment_key("Go", backend="b", voice="v", settings={"k": s})  # noqa: E731
    assert k(Knob(3)) != k(Other(3)) and k(Knob(3)) != k({"level": 3})
    assert k({"a", "b", "c"}) == k({"c", "b", "a"})
    takes = Takes(rootdir=tmp_path, clock=_clock(), voices={})
    take = takes.speak("Go", backend="b", voice="v", settings={"k": Knob(3)}, synthesize=_fake([]))
    assert takes.chosen(take.key) is not None  # the save did not fail after the synthesis
