"""Cast-script rendering with a fake model: keyed takes, re-render on change, external voices."""

import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from voxy import script
from voxy.base import Speech
from voxy.script import (
    AWAITING,
    AWAITING_TAKE,
    add_take,
    missing_takes,
    plan_script,
    render_script,
    segment_key,
    status,
)
from voxy.wavutil import read_wav, write_wav

SR = 8000
SCRIPT = [
    {"id": "s1", "segments": [{"role": "guide", "text": "Come."}, {"role": "author", "text": "I come."}]},
    {"id": "s2", "segments": [{"role": "author", "text": "Again."}]},
]
VOICES = {"g": {"voice": "gv"}, "a": {"voice": "av", "params": {"seed": 1}}}
CASTING = {"roles": {"guide": "g", "author": "a"}}


class FakeModel:
    calls = []

    def synthesize(self, text, voice, **params):
        FakeModel.calls.append((text, voice, params))
        tone = 0.2 * np.sin(np.linspace(0, 200, SR)).astype(np.float32)
        return Speech(write_wav(tone, SR), format="wav")


def _render(root, **kw):
    kw.setdefault("casting", CASTING)
    kw.setdefault("voices", VOICES)
    return render_script(
        SCRIPT, root, model_factory=lambda backend, **init: FakeModel(),
        voice_loader=lambda spec, root: spec["voice"], log=lambda m: None, **kw,
    )


needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="ffmpeg not installed"
)


def test_unknown_role_is_refused():
    with pytest.raises(ValueError, match="no voice for role"):
        plan_script([{"id": "x", "segments": [{"role": "ghost", "text": "Boo"}]}], CASTING)


def test_text_prep_changes_the_key_not_the_text():
    plan = plan_script(SCRIPT, CASTING, text_prep=str.upper)
    seg = plan[0]["segments"][0]
    assert (seg["text"], seg["tts_text"]) == ("Come.", "COME.")
    assert segment_key(seg, VOICES["g"]) != segment_key({**seg, "tts_text": "Come."}, VOICES["g"])


@needs_ffmpeg
def test_render_makes_takes_and_files_then_only_what_changed(tmp_path):
    FakeModel.calls = []
    index = _render(tmp_path)
    assert [i["status"] for i in index["items"]] == ["done", "done"]
    assert len(FakeModel.calls) == 3
    assert (tmp_path / "sections" / "s1.mp3").exists()
    assert len(list((tmp_path / "segments").glob("*.wav"))) == 3
    assert status(tmp_path)["segments_by_voice"] == {"g": 1, "a": 2}

    FakeModel.calls = []
    _render(tmp_path)  # nothing changed: nothing synthesised
    assert FakeModel.calls == []

    _render(tmp_path, casting={**CASTING, "takes": {"s2": 2}})  # retake of s2: seed moves
    assert [(c[0], c[2]) for c in FakeModel.calls] == [("Again.", {"seed": 2})]
    assert len(list((tmp_path / "segments").glob("*.wav"))) == 4  # the first take is kept


def test_role_without_a_voice_waits(tmp_path):
    index = _render(tmp_path, casting={"roles": {"guide": None, "author": "a"}}, only=[])
    assert [i["status"] for i in index["items"]] == [AWAITING, "pending"]


def test_external_voice_owes_takes_until_filed(tmp_path):
    voices = {**VOICES, "g": {"voice": "gv", "external": True}}
    index = _render(tmp_path, voices=voices, only=[])
    assert index["items"][0]["status"] == AWAITING_TAKE
    (owed,) = missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices)
    assert owed["section"] == "s1" and owed["tts_text"] == "Come."
    add_take(tmp_path, owed, write_wav(np.zeros(SR, np.float32), SR))
    assert missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices) == []
    assert _render(tmp_path, voices=voices, only=[])["items"][0]["status"] == "pending"


# --- engines that do not answer in WAV on their own ---------------------------------------


class Mp3UnlessAsked:
    """As ElevenLabs: MP3 by default, WAV with its ``wav_synth_kwargs``."""

    wav_synth_kwargs = {"output_format": "pcm_24000"}

    def __init__(self):
        self.calls = []

    def synthesize(self, text, voice, *, output_format="mp3", **params):
        self.calls.append(output_format)
        if output_format == "pcm_24000":
            return FakeModel().synthesize(text, voice, **params)
        return Speech(b"\xff\xfb\x90\x00 not a wav", format="mp3")


def _render_with(model, root, monkeypatch, **kw):
    monkeypatch.setattr(script, "finish_section", lambda wavs, out, finish: None)
    monkeypatch.setattr(script, "_seconds", lambda path: 1.0)
    return render_script(
        SCRIPT, root, casting=CASTING, voices=kw.pop("voices", VOICES), model_factory=lambda backend, **init: model,
        voice_loader=lambda spec, root: spec["voice"], log=lambda m: None, **kw,
    )


def test_the_engine_is_asked_for_wav(tmp_path, monkeypatch):
    model = Mp3UnlessAsked()
    index = _render_with(model, tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]
    assert model.calls == ["pcm_24000"] * 3


MP3_VOICES = {
    name: {**v, "params": {"output_format": "mp3"}} for name, v in VOICES.items()
}


def test_an_answer_in_another_format_is_decoded(tmp_path, monkeypatch):
    model = Mp3UnlessAsked()
    asked = []

    def decode(audio, *, audio_format, sample_rate):
        asked.append((audio_format, sample_rate))
        return np.zeros(SR, np.float32), SR

    monkeypatch.setattr(script, "ffmpeg_decode", decode)
    _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert model.calls == ["mp3"] * 3 and asked == [("mp3", None)] * 3  # the voice's own wins
    for wav in (tmp_path / "segments").glob("*.wav"):
        assert read_wav(wav)[1] == SR
    _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert len(model.calls) == 3  # filed, so not paid for again


def test_an_answer_that_cannot_be_decoded_is_kept_and_not_paid_for_again(tmp_path, monkeypatch):
    model = Mp3UnlessAsked()

    def no_ffmpeg(*a, **k):
        raise RuntimeError("This needs ffmpeg")

    monkeypatch.setattr(script, "ffmpeg_decode", no_ffmpeg)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="needs ffmpeg.*without a new call"):
            _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert model.calls == ["mp3"]
    (answer,) = (tmp_path / "segments").glob("*.answer")
    assert answer.read_bytes() == b"\xff\xfb\x90\x00 not a wav"
    monkeypatch.setattr(script, "ffmpeg_decode", lambda *a, **k: (np.zeros(SR, np.float32), SR))
    _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert model.calls == ["mp3"] * 3
    assert not list((tmp_path / "segments").glob("*.answer*"))


@needs_ffmpeg
def test_real_audio_is_decoded_whatever_its_label(tmp_path, monkeypatch):
    from voxy.wavutil import ffmpeg_encode

    tone = 0.2 * np.sin(np.linspace(0, 2000, SR)).astype(np.float32)
    mp3 = ffmpeg_encode(tone, 24000, "mp3")

    class Labelled:
        def __init__(self, audio, label):
            self.answer = SimpleNamespace(audio=audio, **({"format": label} if label else {}))

        def synthesize(self, text, voice, **params):
            return self.answer

    for n, (audio, label) in enumerate(
        [(mp3, "mp3"), (mp3, "wav"), (mp3, "m4a"), (mp3, None), (write_wav(tone, 24000), "mp3"), (write_wav(tone, 24000), None)]
    ):
        _render_with(Labelled(audio, label), tmp_path / str(n), monkeypatch)
        takes = list((tmp_path / str(n) / "segments").glob("*.wav"))
        assert len(takes) == 3
        assert len(read_wav(takes[0])[0]) / read_wav(takes[0])[1] == pytest.approx(SR / 24000, abs=0.1)


def test_a_take_that_is_not_wav_is_refused_and_still_owed(tmp_path):
    voices = {**VOICES, "g": {"voice": "gv", "external": True}}
    owe = lambda: missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices)
    (owed,) = owe()
    with pytest.raises(ValueError, match=f"{owed['key']}.*as WAV"):
        add_take(tmp_path, owed, b"ID3 not a wav")
    with pytest.raises(ValueError, match="no sound"):
        add_take(tmp_path, owed, write_wav(np.zeros(0), SR))
    assert not (tmp_path / "segments").exists()
    assert owe() == [owed]


def test_a_take_without_its_record_is_still_owed(tmp_path):
    """What a stop between the two files leaves, or an earlier version did with a bad take."""
    voices = {**VOICES, "g": {"voice": "gv", "external": True}}
    (owed,) = missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices)
    (tmp_path / "segments").mkdir()
    (tmp_path / "segments" / f"{owed['key']}.wav").write_bytes(b"ID3 not a wav")
    assert missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices) == [owed]
    assert _render(tmp_path, voices=voices, only=[])["items"][0]["status"] == AWAITING_TAKE


@pytest.fixture
def no_mp3_decoder(monkeypatch):
    """ffmpeg is a fake that decodes anything to a second of silence."""
    monkeypatch.setattr(
        script, "ffmpeg_decode", lambda *a, **k: (np.zeros(SR, np.float32), SR)
    )


def test_what_an_earlier_version_paid_for_is_not_paid_for_again(
    tmp_path, monkeypatch, no_mp3_decoder
):
    """It saved an MP3 as the ``.wav`` of the take and stopped before the record."""
    model, segments = Mp3UnlessAsked(), tmp_path / "segments"
    segments.mkdir()
    for section in plan_script(SCRIPT, CASTING):
        for seg in section["segments"]:
            key = segment_key(seg, VOICES[seg["voice"]])
            (segments / f"{key}.wav").write_bytes(b"ID3 an mp3")
    index = _render_with(model, tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]
    assert model.calls == [] and len(list(segments.glob("*.json"))) == 3
    assert not list(segments.glob("*.answer*"))


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
@pytest.mark.parametrize("stop_at", range(1, 5))
def test_a_stop_at_any_file_loses_no_answer(tmp_path, monkeypatch, stop_at, error):
    """Four files are moved into place for a take: the answer's two, then the take's."""
    model, move, moves = Mp3UnlessAsked(), script.os.replace, []

    def stopping(source, target):
        moves.append(target)
        if len(moves) == stop_at:
            raise error("stop")
        move(source, target)

    monkeypatch.setattr(script.os, "replace", stopping)
    with pytest.raises((error, RuntimeError)):
        _render_with(model, tmp_path, monkeypatch)
    _render_with(model, tmp_path, monkeypatch)
    # Only a stop before the answer itself is there costs its call again.
    assert len(model.calls) == (4 if stop_at <= 2 else 3)
    segments = tmp_path / "segments"
    assert len(list(segments.glob("*.wav"))) == len(list(segments.glob("*.json"))) == 3
    assert not list(segments.glob("*.answer*")) and not list(segments.glob(".*"))


def test_a_stop_while_decoding_loses_no_answer(tmp_path, monkeypatch, no_mp3_decoder):
    model, decode = Mp3UnlessAsked(), script.ffmpeg_decode

    def stop(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "ffmpeg_decode", stop)
    with pytest.raises(KeyboardInterrupt):
        _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    monkeypatch.setattr(script, "ffmpeg_decode", decode)
    _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert len(model.calls) == 3


@pytest.mark.parametrize("nothing", [b"", write_wav(np.zeros(0), SR)])
def test_an_empty_answer_is_asked_for_again(tmp_path, monkeypatch, nothing):
    class Empty:
        def synthesize(self, text, voice, **params):
            return Speech(nothing, format="wav")

    with pytest.raises(RuntimeError, match="no sound"):
        _render_with(Empty(), tmp_path, monkeypatch)
    index = _render_with(Mp3UnlessAsked(), tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]


def test_a_take_added_again_is_whole_or_the_earlier_one_stays(tmp_path, monkeypatch):
    voices = {**VOICES, "g": {"voice": "gv", "external": True}}
    owe = lambda: missing_takes(SCRIPT, tmp_path, casting=CASTING, voices=voices)
    (owed,) = owe()
    first = add_take(tmp_path, owed, write_wav(np.zeros(SR, np.float32), SR))
    before = first.read_bytes()
    write = script.Path.write_bytes

    def full(path, data):
        if ".json" in path.name:
            raise OSError("No space left on device")
        return write(path, data)

    monkeypatch.setattr(script.Path, "write_bytes", full)
    with pytest.raises(OSError):
        add_take(tmp_path, owed, write_wav(np.ones(SR, np.float32), SR))
    assert first.read_bytes() == before and owe() == []


def test_a_file_labelled_raw_is_decoded_as_the_file_it_is(monkeypatch):
    asked = []

    def decode(audio, *, audio_format, sample_rate):
        asked.append(audio_format)
        return np.zeros(SR, np.float32), SR

    monkeypatch.setattr(script, "ffmpeg_decode", decode)
    script._as_wav(b"ID3 an mp3", "pcm", 24000)
    script._as_wav(b"\x01\x00\x02\x00", "pcm", 24000)
    assert asked == [None, "pcm"]


def test_a_numpy_sample_rate_is_kept_with_the_answer(tmp_path, monkeypatch, no_mp3_decoder):
    class Raw:
        def synthesize(self, text, voice, **params):
            return Speech(b"\x01\x00", format="pcm", sample_rate=np.int64(24000))

    index = _render_with(Raw(), tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]


def _seed_unfiled(root, audio):
    """What an earlier version left: a ``.wav`` for each segment, and no record."""
    (root / "segments").mkdir()
    for section in plan_script(SCRIPT, CASTING):
        for seg in section["segments"]:
            key = segment_key(seg, VOICES[seg["voice"]])
            (root / "segments" / f"{key}.wav").write_bytes(audio)


WHOLE = write_wav(np.full(SR, 0.1, np.float32), SR)


@pytest.mark.parametrize(
    "audio, n_calls",
    [
        (WHOLE, 0),
        (WHOLE[: len(WHOLE) // 2], 3),
        (WHOLE[:8], 3),
        (WHOLE[:30], 3),
        *(
            (WHOLE[:40] + size.to_bytes(4, "little") + WHOLE[44:], 0)
            for size in (0, 0xFFFFFFFF, 0xFFFFFFFF - 36, 0x7FFFF000, 0x80000000)
        ),
        (write_wav(np.zeros(0), SR), 3),
        (b"", 3),
    ],
)
def test_an_unfiled_take_is_used_only_if_it_is_whole(tmp_path, monkeypatch, audio, n_calls):
    _seed_unfiled(tmp_path, audio)
    model = Mp3UnlessAsked()
    index = _render_with(model, tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]
    assert len(model.calls) == n_calls
    kept = [p.read_bytes() for p in (tmp_path / "segments").glob("*.cut")]
    assert kept == [audio] * n_calls  # never overwritten


def test_a_file_that_cannot_be_used_is_named_and_removing_it_is_enough(tmp_path, monkeypatch):
    _seed_unfiled(tmp_path, b"ID3 broken")

    def broken(*a, **k):
        raise RuntimeError("Invalid data")

    monkeypatch.setattr(script, "ffmpeg_decode", broken)
    model = Mp3UnlessAsked()
    for _ in range(3):
        with pytest.raises(RuntimeError, match="Remove that file") as error:
            _render_with(model, tmp_path, monkeypatch)
        named = str(error.value).split("kept in ")[1].split(", and the next")[0]
        assert named.endswith(".wav")  # used where it lies
        script.Path(named).unlink()
    _render_with(model, tmp_path, monkeypatch)
    assert len(model.calls) == 3


def test_an_answer_whose_record_is_damaged_is_used(tmp_path, monkeypatch, no_mp3_decoder):
    model, move = Mp3UnlessAsked(), script.os.replace

    def stop_before_the_take(source, target):
        if str(target).endswith(".wav"):
            raise KeyboardInterrupt
        move(source, target)

    monkeypatch.setattr(script.os, "replace", stop_before_the_take)
    with pytest.raises(KeyboardInterrupt):
        _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    monkeypatch.setattr(script.os, "replace", move)
    (record,) = (tmp_path / "segments").glob("*.answer.json")
    record.write_text("")
    _render_with(model, tmp_path, monkeypatch, voices=MP3_VOICES)
    assert len(model.calls) == 3


@needs_ffmpeg
def test_raw_samples_are_decoded_at_the_rate_the_engine_gives(tmp_path, monkeypatch):
    class Raw:
        def synthesize(self, text, voice, **params):
            samples = np.zeros(24000, "<i2").tobytes()
            return Speech(bytearray(samples), format="pcm", sample_rate=np.int64(24000))

    _render_with(Raw(), tmp_path, monkeypatch)
    for wav in (tmp_path / "segments").glob("*.wav"):
        samples, sr = read_wav(wav)
        assert len(samples) / sr == pytest.approx(1)
        meta = script.json.loads(wav.with_suffix(".json").read_text())
        assert meta["seconds"] == 1 and meta["generation_seconds"] is not None


def test_what_is_left_of_an_answer_goes_once_its_take_is_filed(tmp_path, monkeypatch):
    model = Mp3UnlessAsked()
    _render_with(model, tmp_path, monkeypatch)
    wav = next((tmp_path / "segments").glob("*.wav"))
    for path in script._answer_paths(tmp_path, wav.stem):
        path.write_bytes(b"{}")
    _render_with(model, tmp_path, monkeypatch)
    assert not list((tmp_path / "segments").glob("*.answer*")) and len(model.calls) == 3


@pytest.mark.parametrize("rate", ["24kHz", np.float32(24000), object()])
def test_a_rate_that_is_not_needed_or_odd_loses_nothing(tmp_path, monkeypatch, rate):
    class Odd:
        def synthesize(self, text, voice, **params):
            return SimpleNamespace(audio=WHOLE, format="wav", sample_rate=rate)

    index = _render_with(Odd(), tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]


def test_a_take_that_another_render_filed_meanwhile_is_taken(tmp_path, monkeypatch):
    def faster(audio, **kwargs):
        for section in plan_script(SCRIPT, CASTING):
            for seg in section["segments"]:
                voice = VOICES[seg["voice"]]
                about = {"section": section["id"], "key": segment_key(seg, voice)}
                add_take(tmp_path, {**seg, **about, "voice_spec": voice}, WHOLE)
        raise RuntimeError("too late")

    monkeypatch.setattr(script, "ffmpeg_decode", faster)
    model = Mp3UnlessAsked()
    model.wav_synth_kwargs = {}
    index = _render_with(model, tmp_path, monkeypatch)
    assert [i["status"] for i in index["items"]] == ["done", "done"]
    assert model.calls == ["mp3"]
