"""Tests for who-said-what in voxy: cluster prints, matching, the registry and its consent gate.

Embeddings are made up (one unit vector per voice); the opt-in test at the end runs the
real ECAPA worker on two synthetic macOS ``say`` voices (``VOXY_TEST_SPEAKER=1``).
"""

import os
import shutil
import sys

import numpy as np
import pytest

from voxy import speakers, voiceprints
from voxy.speakers import Windows

ADA, CARL, DORA = np.eye(8)[0], np.eye(8)[1], np.eye(8)[2]
TURNS = [(0.0, 5.0, "S0"), (5.0, 9.0, "S1"), (9.0, 14.0, "S0"), (14.0, 18.0, "S2")]


def _voice_at(t):
    if t < 5 or 9 <= t < 14:
        return ADA
    return CARL if t < 9 else DORA


def fake_embed(path, *, spans=None, window=2.0, hop=1.0, **_):
    times = []
    for s, e in spans:
        x = s
        while x + window <= e + 1e-9:
            times.append((x, x + window))
            x += hop
    times = np.array(times, dtype=float).reshape(-1, 2)
    return Windows(times, np.array([_voice_at((a + b) / 2) for a, b in times]))


def test_solo_spans_drop_overlap_and_short_turns():
    spans = speakers.solo_spans([(0, 4, "a"), (3.5, 6, "b"), (6, 6.4, "a")])
    assert spans == {"a": [[0.0, 3.5]], "b": [[4.0, 6.0]]}


def test_cluster_prints_one_per_cluster():
    prints = speakers.cluster_prints("x.wav", TURNS, embed=fake_embed)
    assert set(prints) == {"S0", "S1", "S2"}
    assert prints["S0"].vector @ ADA == pytest.approx(1.0)
    assert prints["S0"].seconds == 10.0


def test_match_allows_split_voice_and_threshold():
    enrolled = {"ada": ADA, "carl": CARL}
    m = speakers.match_prints({"S0": ADA, "S3": ADA, "S2": DORA}, enrolled)
    assert m == {"S0": {"person": "ada", "similarity": 1.0}, "S3": {"person": "ada", "similarity": 1.0}}


def test_registry_update_replaces_a_source_and_weights_by_seconds(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 30, source="m1", registry=store, owner="ada", name="Ada")
    voiceprints.enrol("ada", CARL, 10, source="m2", registry=store, owner="ada")
    v = voiceprints.enrolled_vectors(store, owner="ada")["ada"]
    assert v @ ADA > v @ CARL
    voiceprints.enrol("ada", ADA, 10, source="m2", registry=store, owner="ada")  # m2 redone
    assert voiceprints.enrolled_vectors(store, owner="ada")["ada"] @ ADA == pytest.approx(1.0)
    assert store["ada"]["seconds"] == 40 and set(store["ada"]["sources"]) == {"m1", "m2"}
    assert (tmp_path / "voiceprints" / "ada.json").is_file()
    assert voiceprints.forget("ada", registry=store) and "ada" not in store


def test_consent_gate(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    with pytest.raises(voiceprints.ConsentRequired):
        voiceprints.enrol("carl", CARL, 5, source="m1", registry=store, owner="ada")
    with pytest.raises(voiceprints.ConsentRequired):  # nobody is the owner
        voiceprints.enrol("ada", ADA, 5, source="m1", registry=store, owner=None)
    rec = voiceprints.enrol(
        "carl", CARL, 5, source="m1", registry=store, owner="ada",
        consent="Carl agreed by email on 2026-01-01 to be recognised in meeting notes.",
    )
    assert rec["consent"].startswith("Carl agreed") and rec["basis"] == "consent"
    # a later enrolment keeps the recorded consent
    voiceprints.enrol("carl", CARL, 5, source="m2", registry=store, owner="ada")
    with pytest.raises(ValueError):
        voiceprints.enrol("carl", CARL, 0, source="m3", registry=store, owner="ada")


def test_ids_are_lower_case_and_records_belong_to_their_person(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 10, source="m1", registry=store, owner="ada")
    for bad in ("ADA", "Ada"):
        with pytest.raises(ValueError):
            voiceprints.enrol(bad, CARL, 10, source="m2", registry=store, owner="ada", consent="yes")
        with pytest.raises(ValueError):
            voiceprints.forget(bad, registry=store)
    for bad in (float("inf"), float("nan"), -1):
        with pytest.raises(ValueError):
            voiceprints.enrol("ada", ADA, bad, source="m3", registry=store, owner="ada")
    assert store["ada"]["vector"] == pytest.approx(list(ADA))


def test_only_consented_or_current_owner_prints_identify(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 10, source="m1", registry=store, owner="ada")
    store["eve"] = {"person": "eve", "vector": list(DORA), "model": speakers.DFLT_SPEAKER_MODEL}
    store["dora"] = {"person": "dora", "vector": list(DORA), "consent": True}
    assert set(voiceprints.enrolled_vectors(store, owner="ada")) == {"ada"}
    assert voiceprints.enrolled_vectors(store, owner="carl") == {}
    with pytest.raises(voiceprints.ConsentRequired):  # a non-text consent is no consent
        voiceprints.enrol("dora", DORA, 5, source="m1", registry=store, owner="ada")


def test_an_owner_enrolment_is_not_consent_once_the_owner_changes(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    rec = voiceprints.enrol("carl", CARL, 5, source="m1", registry=store, owner="carl")
    assert rec["basis"] == "owner" and "consent" not in rec
    with pytest.raises(voiceprints.ConsentRequired):  # the owner is now someone else
        voiceprints.enrol("carl", CARL, 5, source="m2", registry=store, owner="ada")


def test_two_clusters_of_one_recording_are_two_sources(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    audio = tmp_path / "m.wav"
    audio.write_bytes(b"not really audio")
    result = {"turns": TURNS, "identities": {"S0": {"label": "Ada"}, "S2": {"label": "Ada"}}}
    rec = voiceprints.enrol_from_turns(
        "ada", audio, result, "Ada", registry=store, owner="ada", embed=fake_embed
    )
    assert len(rec["sources"]) == 2 and rec["seconds"] == 14.0
    # the same recording again, its clusters renamed by a new diarization: replaced
    renamed = {"turns": [(s, e, c.replace("S", "T")) for s, e, c in TURNS],
               "identities": {"T0": {"label": "Ada"}}}
    rec = voiceprints.enrol_from_turns(
        "ada", audio, renamed, "Ada", registry=store, owner="ada", embed=fake_embed
    )
    assert len(rec["sources"]) == 1 and rec["seconds"] == 10.0
    with pytest.raises(ValueError, match="No turn"):
        voiceprints.enrol_from_turns("ada", audio, TURNS, "S9", registry=store, owner="ada", embed=fake_embed)


def test_prints_of_another_model_are_neither_mixed_nor_compared(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 30, source="m0", registry=store, owner="ada", model="other/model")
    with pytest.raises(ValueError, match="different models"):
        voiceprints.enrol("ada", ADA, 30, source="m1", registry=store, owner="ada")
    assert voiceprints.enrolled_vectors(store, model=speakers.DFLT_SPEAKER_MODEL, owner="ada") == {}
    assert voiceprints.identifier(store, owner="ada", embed=fake_embed)("x.wav", TURNS) == {}


def test_enrol_from_turns_refuses_before_touching_audio(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)

    def boom(*a, **k):
        raise AssertionError("audio was processed")

    with pytest.raises(voiceprints.ConsentRequired):
        voiceprints.enrol_from_turns(
            "carl", "missing.wav", TURNS, "S1", registry=store, owner="ada", embed=boom
        )


def test_identifier_names_only_enrolled_voices(tmp_path):
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 30, source="m0", registry=store, owner="ada", name="Ada L.")
    ids = voiceprints.identifier(store, owner="ada", embed=fake_embed)("x.wav", TURNS)
    assert set(ids) == {"S0"}  # nothing is said about voices that match no one
    assert ids["S0"]["label"] == "Ada L." and ids["S0"]["person"] == "ada"
    assert ids["S0"]["confidence"] == pytest.approx(1.0)
    ids = voiceprints.identifier(store, owner="ada", embed=fake_embed, keep_best=True)("x.wav", TURNS)
    assert ids["S1"] == {"best": {"person": "ada", "similarity": 0.0}, "seconds": 4.0}


def test_with_scribed_who_said_what(tmp_path):
    pytest.importorskip("scribed.diarize")
    from scribed import Segment, TimeSpan, Transcript, Word
    from scribed import diarize as sd

    from voxy.wavutil import write_wav

    wav = tmp_path / "m.wav"
    wav.write_bytes(write_wav(np.zeros(16000 * 18, dtype="float32"), 16000))
    store = voiceprints.voiceprints_store(rootdir=tmp_path)
    voiceprints.enrol("ada", ADA, 30, source="m0", registry=store, owner="ada", name="Ada")
    words = tuple(Word(f" w{i}", TimeSpan.from_seconds(i + 0.2, i + 0.8)) for i in range(18))
    t = Transcript.from_segments([Segment("", TimeSpan.from_seconds(0, 18), words=words)])
    out = sd.who_said_what(
        str(wav), transcript=t, turns=TURNS,
        identify=voiceprints.identifier(store, owner="ada", embed=fake_embed, keep_best=True),
        labels={"Speaker B": "Dora"},
    )
    assert [s.speaker for s in out] == ["Ada", "Speaker A", "Ada", "Dora"]


@pytest.mark.skipif(
    not (os.environ.get("VOXY_TEST_SPEAKER") and sys.platform == "darwin" and shutil.which("say")),
    reason="opt-in (VOXY_TEST_SPEAKER=1): macOS say, ffmpeg and voxy's speaker environment",
)
def test_real_ecapa_tells_two_synthetic_voices_apart(tmp_path):
    import subprocess

    def say(voice, text, name):
        aiff, wav = tmp_path / f"{name}.aiff", tmp_path / f"{name}.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(aiff), "-ac", "1", "-ar", "16000", str(wav)], check=True)
        return wav

    text = "The data export runs in January, after the backups have been verified twice."
    a1, a2 = say("Samantha", text, "a1"), say("Samantha", text[::-1][:40] + " fine.", "a2")
    b1 = say("Daniel", text, "b1")
    pa = speakers.cluster_prints(a1, [(0, 30, "x")])["x"].vector
    pa2 = speakers.cluster_prints(a2, [(0, 30, "x")])["x"].vector
    pb = speakers.cluster_prints(b1, [(0, 30, "x")])["x"].vector
    speakers.close_speaker()
    assert pa @ pa2 > pa @ pb
