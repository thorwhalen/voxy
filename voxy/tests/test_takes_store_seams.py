"""Takes: listing through ``list_prefix``, and ``segment.json`` created only once."""

from voxy.base import Speech
from voxy.takes import Takes


def _speech(text="hi"):
    return Speech(text.encode(), format="mp3", backend="fake", voice="v")


def _add(takes, **kw):
    kw = {"text": "hi", "backend": "fake", "voice": "v", "duration": 1.0, **kw}
    return takes.add(_speech(), **kw)


def test_list_prefix_replaces_the_scan():
    class NoScan(dict):
        def __iter__(self):
            raise AssertionError("scanned the whole store")

    store, asked = NoScan(), []

    def list_prefix(prefix):
        asked.append(prefix)
        return [k for k in dict.keys(store) if k.startswith(prefix)]

    takes = Takes(store, list_prefix=list_prefix, voices={})
    take = _add(takes)
    assert [t.take_id for t in takes.takes(take.key)] == [take.take_id]
    assert asked == [take.key + "/"]


def test_a_segment_record_made_meanwhile_keeps_its_pin(tmp_path):
    takes = Takes(rootdir=tmp_path, voices={})
    first = _add(takes)
    takes.pin(first.key, first.take_id)
    path = f"{first.key}/segment.json"
    takes._create(path, b"{}")  # a second writer that saw no record
    assert takes.segment(first.key)["pinned"] == first.take_id
    assert not list(tmp_path.rglob("*.tmp"))


def test_the_record_says_what_the_key_was_made_from():
    takes = Takes({}, canonical=lambda b, v, m: (b, "resolved", m))
    take = _add(takes)
    assert takes.segment(take.key)["canonical"] == {
        "backend": "fake",
        "voice": "resolved",
        "model": None,
    }


def test_a_tilde_rootdir_keeps_the_take(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    takes = Takes(rootdir="~/data", voices={})
    calls = []

    def synthesize(text, voice, **_):
        calls.append(text)
        return _speech(text)

    kw = {"backend": "fake", "voice": "v", "synthesize": synthesize}
    assert takes.speak("hi", **kw) == takes.speak("hi", **kw)
    assert len(calls) == 1
