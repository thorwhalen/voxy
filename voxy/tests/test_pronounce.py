"""Tests for voxy.pronounce: CTC scoring of candidate readings, with a fake recogniser."""

import math
from dataclasses import replace

import numpy as np
import pytest

from voxy.base import Speech
from voxy.pronounce import (
    Verdict,
    audit,
    heteronym_readings,
    checks_by_line,
    checks_from_risks,
    crop_scorer,
    load_readings,
    phrase_scorer,
    reading_scorer,
    spot_scorer,
    audit_verifier,
    render_verified,
    speech_renderer,
    ctc_log_likelihood,
    failing,
    log_probs_from_path,
    score_readings,
    tokenize_phonemes,
    verify_words,
    word_spans,
)
from voxy.speechtext import flag_risks

VOCAB = ["<pad>", "ɛ", "s", "t", "ɛ̃", "a"]
READINGS = {"verb": "ɛ", "noun": "ɛst"}


def _ids(symbols):
    return [VOCAB.index(s) for s in symbols]


def test_ctc_matches_brute_force_on_a_tiny_case():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(3, 3))
    lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))

    def collapse(path):
        out, prev = [], None
        for p in path:
            if p != prev and p != 0:
                out.append(p)
            prev = p
        return out

    total = -math.inf
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if collapse([a, b, c]) == [1, 2]:
                    total = np.logaddexp(total, lp[0, a] + lp[1, b] + lp[2, c])
    assert ctc_log_likelihood(lp, [1, 2]) == pytest.approx(total)


def test_ctc_handles_repeated_symbols_and_impossible_targets():
    lp = log_probs_from_path(_ids(["s", "<pad>", "s"]), vocab_size=len(VOCAB))
    ss = tokenize_phonemes("ss", VOCAB)
    assert ctc_log_likelihood(lp, ss) > ctc_log_likelihood(
        lp, tokenize_phonemes("s", VOCAB)
    )
    # "ss" needs a blank between the two s: two frames cannot hold it.
    assert ctc_log_likelihood(lp[:2], ss) == -math.inf


def test_tokenize_prefers_the_longest_symbol_and_rejects_unknown_ones():
    assert tokenize_phonemes("ɛ̃ s", VOCAB) == _ids(["ɛ̃", "s"])
    assert tokenize_phonemes(["ɛ", "t"], VOCAB) == _ids(["ɛ", "t"])
    with pytest.raises(ValueError, match="not in the recogniser"):
        tokenize_phonemes("ʁ", VOCAB)


@pytest.mark.parametrize(
    "heard, best",
    [(["ɛ", "<pad>"], "verb"), (["ɛ", "s", "t", "<pad>"], "noun")],
)
def test_the_reading_heard_scores_best(heard, best):
    lp = log_probs_from_path(_ids(heard), vocab_size=len(VOCAB))
    scores = score_readings(lp, VOCAB, READINGS)
    assert max(scores, key=scores.get) == best


def test_word_spans_ignore_case_and_punctuation():
    words = [
        {"start": 0.0, "end": 0.2, "text": " Mon"},
        {"start": 0.9, "end": 1.1, "text": " Est"},
        {"start": 2.0, "end": 2.2, "text": " est,"},
    ]
    assert word_spans(words, "est") == [(0.9, 1.1), (2.0, 2.2)]


def test_verify_words_flags_the_take_that_said_the_noun():
    text = "Mon frere\nEst parti"
    risks = flag_risks(text, heteronyms={"est": ("verb", "noun")})
    checks = checks_from_risks(
        risks, readings={"Est": READINGS}, expected={"est": "verb"}
    )
    assert checks == [("Est", READINGS, "verb")]
    words = [{"start": 0.9, "end": 1.1, "text": "Est"}]
    calls = []

    def emitter(audio, start, end):  # this take said /ɛst/
        calls.append((audio, start, end))
        heard = _ids(["ɛ", "s", "t", "<pad>"])
        return log_probs_from_path(heard, vocab_size=len(VOCAB)), VOCAB

    verdicts = verify_words("take.wav", checks, words=words, emitter=emitter, scorer="crop")
    assert calls == [("take.wav", pytest.approx(0.82), pytest.approx(1.18))]
    (verdict,) = verdicts
    assert (verdict.heard, verdict.decided, verdict.ok) == ("noun", True, False)
    assert failing(verdicts) == verdicts


def test_an_undecided_or_unexpected_verdict_is_not_a_failure():
    close = Verdict("est", 0, 1, {"verb": -1.0, "noun": -1.2}, expected="verb")
    report_only = Verdict("est", 0, 1, {"verb": -1.0, "noun": -5.0})
    assert (close.decided, close.ok) == (False, None)
    assert report_only.ok is None
    assert failing([close, report_only]) == []


def test_the_phoneme_adapter_imports_nothing_from_voxy():
    from voxy.workers import adapter_path

    source = adapter_path("phonemes").read_text()
    assert "voxy" not in source.split('"""', 2)[-1]


# re-rendering ---------------------------------------------------------------


def _emitter_hearing(takes):
    """A fake recogniser that hears, in each take's audio, the reading listed for it."""

    def emit(audio, start, end):
        return log_probs_from_path(_ids(takes[audio]), vocab_size=len(VOCAB)), VOCAB

    return emit


def _words(audio):
    return [{"start": 0.0, "end": 0.3, "text": "Est"}]


def test_render_verified_stops_at_max_attempts_and_keeps_the_least_bad_take():
    heard = {}

    def render(text, line, attempt):
        audio = f"{line}-{attempt}"
        heard[audio] = "ɛ"  # every take says the verb
        return audio

    checks = {2: [("Est", READINGS, "noun")]}
    first, second = render_verified(
        ["plain line", "à l'Est"],
        checks=checks,
        render=render,
        emitter=_emitter_hearing(heard),
        words_of=_words,
        max_attempts=3,
        scorer="crop",
    )
    assert [t.audio for t in first.takes] == ["1-0"]  # no checks: rendered once
    assert first.verified and first.chosen.findings == () and first.chosen.verdicts == ()
    assert [t.attempt for t in second.takes] == [0, 1, 2]
    assert not second.verified and second.chosen.attempt == 0


def test_a_line_whose_word_asr_never_found_is_not_verified_and_blank_lines_are_skipped():
    heard = {}

    def render(text, line, attempt):
        heard[f"{line}-{attempt}"] = "ɛst"
        return f"{line}-{attempt}"

    blank, line = render_verified(
        ["", "L'Est"],
        checks={2: [("Est", READINGS, "noun")]},
        render=render,
        emitter=_emitter_hearing(heard),
        words_of=lambda audio: [{"start": 0.0, "end": 0.3, "text": "L'Est"}],
        scorer="crop",
    )
    assert blank.takes == () and blank.chosen is None and blank.verified
    assert len(line.takes) == 1 and line.unconfirmed == ["Est"] and not line.verified


def test_render_verified_validates_max_attempts():
    with pytest.raises(ValueError, match="max_attempts"):
        render_verified([], checks={}, render=None, emitter=None, max_attempts=0)


def test_checks_by_line_groups_risks_with_known_readings():
    risks = flag_risks("Il est là\nEst ou ouest\nrien", heteronyms={"est": ()})
    checks = checks_by_line(risks, readings={"est": READINGS}, expected={"est": "verb"})
    assert sorted(checks) == [1, 2]
    assert checks[2] == [("Est", READINGS, "verb")]


def test_speech_renderer_saves_each_take_and_passes_the_attempt(tmp_path):
    calls = []

    class FakeModel:
        def synthesize(self, text, voice=None, **kwargs):
            calls.append((text, voice, kwargs))
            return Speech(b"RIFF", format="wav")

    render = speech_renderer(FakeModel(), "v", outdir=tmp_path, take_kwarg="seed")
    path = render("hello", 3, 1)
    assert path == str(tmp_path / "0003-1.wav") and open(path, "rb").read() == b"RIFF"
    assert calls == [("hello", "v", {"seed": 1})]


def test_load_readings_from_tsv_and_json(tmp_path):
    tsv = tmp_path / "h.tsv"
    tsv.write_text("# word\tname\tipa\nest\tverb\tɛ\n\nest\tnoun\tɛst\n", "utf-8")
    assert load_readings(tsv) == {"est": READINGS}
    js = tmp_path / "h.json"
    js.write_text('{"est": {"verb": "ɛ", "noun": "ɛst"}}', "utf-8")
    assert load_readings(js) == {"est": READINGS}
    bad = tmp_path / "bad.tsv"
    bad.write_text("est\tverb\n", "utf-8")
    with pytest.raises(ValueError, match="bad.tsv:1"):
        load_readings(bad)


def test_checks_by_line_takes_a_detectors_expected_reading():
    from voxy.speechtext import Risk

    risks = [Risk(1, "est", "pos", expected="verb"), Risk(2, "Est", "pos", expected="noun")]
    checks = checks_by_line(risks, readings={"est": READINGS})
    assert checks == {1: [("est", READINGS, "verb")], 2: [("Est", READINGS, "noun")]}
    # text-wide, the two readings conflict: no single expected reading is checked
    assert checks_from_risks(risks, readings={"est": READINGS}) == [("est", READINGS, None)]
    # a resolved reading is not hidden by an earlier unresolved risk of the same word
    risks = [Risk(1, "est", "heteronym"), Risk(2, "est", "pos", expected="verb")]
    assert checks_from_risks(risks, readings={"est": READINGS}) == [("est", READINGS, "verb")]
    # an explicit `expected` still wins
    assert checks_by_line(risks[:1], readings={"est": READINGS}, expected={"est": "noun"}) == {
        1: [("est", READINGS, "noun")]
    }


def test_variants_of_one_reading_do_not_compete_and_count_as_that_reading():
    scores = {"verb": -1.0, "verb~liaison": -1.1, "noun": -3.0}
    verdict = Verdict("est", 0.0, 0.2, scores, expected="verb")
    assert verdict.decided and verdict.reading == "verb" and verdict.ok
    liaison = Verdict("est", 0.0, 0.2, {**scores, "verb~liaison": -0.9}, expected="verb")
    assert liaison.heard == "verb~liaison" and liaison.ok


def test_audit_checks_each_occurrence_against_its_own_expected_reading():
    text = "Il est là\nà l'est du jardin\nil est"
    words = [{"start": float(i), "end": i + 0.3, "text": w} for i, w in
             enumerate(["Il", "est", "là", "à", "l'est", "du", "jardin", "il", "est"])]
    # each window holds the word and its neighbours; the second "est" (a verb) came out as the noun
    first, second = ["a", "ɛ", "ɛ", "<pad>", "a"], ["a", "ɛ", "ɛ", "s", "s", "t", "t", "a"]

    def emitter(audio, start, end):
        return log_probs_from_path(_ids(first if start < 1 else second), vocab_size=len(VOCAB)), VOCAB

    findings = audit(text, "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                     scoring="spot", emitter=emitter, words_of=lambda audio: words)
    # "l'est" (line 2) is flagged too since #47, but {"est": ...} does not name it: report only
    assert [(f.risk.line, f.ok) for f in findings] == [(1, True), (2, None), (3, False)]
    findings = audit(text, "take.wav", readings={"est": READINGS}, expected={"est": "verb", "l’est": "noun"},
                     scoring="spot", emitter=emitter, words_of=lambda audio: words)
    assert [(f.risk.line, f.ok) for f in findings] == [(1, True), (2, True), (3, False)]


def test_audit_refuses_an_expected_reading_the_table_does_not_have_before_any_work():
    asked = []

    def words_of(audio):
        asked.append(audio)
        return [{"start": 0.0, "end": 0.2, "text": "est"}]

    with pytest.raises(ValueError, match=r"'est': 'adjective' not in \['noun', 'verb'\]"):
        audit("est", "take.wav", readings={"est": READINGS}, expected={"est": "adjective"},
              scoring="spot", emitter=lambda *a: None, words_of=words_of)

    class Proposal:  # what a detector yields: a risk with a proposed reading
        line, word, clitic, expected = 1, "est", "", "pronoun"

    assert asked == []  # refused before transcribing anything
    # a detector's proposal is machine output: dropped with a warning, the word reported
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    with pytest.warns(UserWarning, match="'pronoun' not in"):
        findings = audit("est", "take.wav", readings={"est": READINGS}, detectors=[lambda text: [Proposal()]],
                         scoring="spot", emitter=heard, words_of=words_of)
    assert findings[0].expected is None and findings[0].ok is None
    # a variant name of a real reading is fine
    audit("est", "take.wav", readings={"est": READINGS}, expected={"est": "verb~liaison"},
          scoring="spot",
          emitter=lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB),
          words_of=words_of)


def test_audit_aligns_text_and_asr_words_and_leaves_missing_ones_unchecked():
    heard = ["a", "ɛ", "ɛ", "a"]
    findings = audit("est\nest", "take.wav", readings={"est": READINGS}, scoring="spot",
                     expected=lambda risk: "verb" if risk.line == 1 else "noun",
                     emitter=lambda audio, start, end: (log_probs_from_path(_ids(heard), vocab_size=len(VOCAB)), VOCAB),
                     words_of=lambda audio: [{"start": 0.0, "end": 0.2, "text": "est"}])
    assert [(f.risk.line, f.ok) for f in findings] == [(1, True), (2, None)]
    assert findings[1].verdict is None


def test_voxy_ships_a_french_heteronym_table():
    table = heteronym_readings("fr")
    assert {"est", "fils", "plus", "tous", "couvent"} <= set(table)
    with pytest.raises(ValueError, match="no heteronym table"):
        heteronym_readings("xx")


def test_the_pos_rules_name_readings_the_french_table_has():
    from voxy.pronounce import reading_name
    from voxy.speechtext import FRENCH_POS_HETERONYMS

    table = heteronym_readings("fr")
    for word, by_tag in FRENCH_POS_HETERONYMS.items():
        assert set(by_tag.values()) <= {reading_name(n) for n in table[word]}, word


def test_audit_scores_whole_phrases_so_a_neighbours_s_t_is_not_the_nouns():
    # "triste est le": the audio has s t (end of "triste") then ɛ: the verb, said right
    words = [{"start": 0.0, "end": 0.4, "text": "triste"}, {"start": 0.4, "end": 0.6, "text": "est"},
             {"start": 0.6, "end": 0.8, "text": "le"}]
    heard = ["s", "s", "t", "t", "ɛ", "ɛ", "<pad>", "a", "a"]
    ipa = {"triste": "st", "le": "a"}  # what the fake phonemizer writes out (VOCAB has no l, ə)
    findings = audit("triste est le", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                     emitter=lambda audio, start, end: (log_probs_from_path(_ids(heard), vocab_size=len(VOCAB)), VOCAB),
                     phonemize=lambda texts, language: [ipa[t] for t in texts if t],
                     words_of=lambda audio: words)
    assert [f.ok for f in findings] == [True]
    with pytest.raises(ValueError, match="scoring"):
        audit("est", "take.wav", readings={"est": READINGS}, scoring="nope", words_of=lambda audio: words)


# "triste est le": the audio has s t (end of "triste") then ɛ, the verb said right
TRISTE_WORDS = [{"start": 0.0, "end": 0.4, "text": "triste"}, {"start": 0.4, "end": 0.6, "text": "est"},
                {"start": 0.6, "end": 0.8, "text": "le"}]
TRISTE_HEARD = ["s", "s", "t", "t", "ɛ", "ɛ", "<pad>", "a", "a"]


def _triste_phonemize(texts, language):
    ipa = {"triste": "st", "le": "a"}  # VOCAB has no l, ə
    return [ipa[t] for t in texts]


def _triste_emitter(audio, start, end):
    if start > 0.3:  # a crop of "est" alone still holds triste's s t
        return log_probs_from_path(_ids(["s", "t", "ɛ", "<pad>"]), vocab_size=len(VOCAB)), VOCAB
    return log_probs_from_path(_ids(TRISTE_HEARD), vocab_size=len(VOCAB)), VOCAB


TRISTE_PHRASE = phrase_scorer(emitter=_triste_emitter, phonemize=_triste_phonemize)


def test_verify_words_scores_whole_phrases_and_carries_the_scorers_margin():
    checks = [("est", READINGS, "verb")]
    kwargs = dict(words=TRISTE_WORDS, emitter=_triste_emitter)
    (phrase,) = verify_words("take.wav", checks, scorer=TRISTE_PHRASE, **kwargs)
    assert (phrase.reading, phrase.ok, phrase.margin) == ("verb", True, 2.0)
    (crop,) = verify_words("take.wav", checks, scorer="crop", **kwargs)
    assert (crop.reading, crop.margin) == ("noun", 0.5)  # what cropping got wrong
    (crop,) = verify_words("take.wav", checks, scorer=crop_scorer(emitter=_triste_emitter), **kwargs)
    assert crop.margin == 0.5
    (forced,) = verify_words("take.wav", checks, scorer=TRISTE_PHRASE, margin=9.0, **kwargs)
    assert forced.margin == 9.0 and forced.ok is None  # a margin given wins
    with pytest.raises(ValueError, match="scoring"):
        verify_words("take.wav", checks, scorer="nope", **kwargs)


def test_render_verified_passes_its_scorer_to_verify_words():
    renders = []

    def render(text, line, attempt):
        renders.append(attempt)
        return f"take-{attempt}"

    kwargs = dict(render=render, emitter=_triste_emitter, words_of=lambda audio: TRISTE_WORDS)
    checks = {1: [("est", READINGS, "verb")]}
    [line] = render_verified(["triste est le"], checks=checks, scorer=TRISTE_PHRASE, **kwargs)
    assert line.verified and renders == [0]  # phrase scoring hears the verb: one take
    renders.clear()
    [line] = render_verified(["triste est le"], checks=checks, scorer="crop", **kwargs)
    assert not line.verified and renders == [0, 1, 2]  # cropping "hears" the noun every take
    with pytest.raises(ValueError, match="scoring"):
        render_verified([], checks={}, render=render, emitter=None, scorer="nope")


def test_reading_scorer_rejects_an_unknown_scoring():
    with pytest.raises(ValueError, match="scoring"):
        reading_scorer("nope", emitter=_triste_emitter)


def test_each_scorer_carries_the_margin_it_is_calibrated_for():
    margins = {
        "phrase": phrase_scorer(emitter=_triste_emitter, phonemize=_triste_phonemize).margin,
        "spot": spot_scorer(emitter=_triste_emitter).margin,
        "crop": crop_scorer(emitter=_triste_emitter).margin,
    }
    assert margins == {"phrase": 2.0, "spot": 2.0, "crop": 0.5}
    assert reading_scorer("crop", emitter=_triste_emitter, margin=1.0).margin == 1.0
    with pytest.raises(TypeError):  # a scorer takes only its own options
        crop_scorer(emitter=_triste_emitter, phonemize=_triste_phonemize)


def test_a_phonemizer_that_drops_texts_is_an_error_not_a_short_zip():
    scorer = phrase_scorer(emitter=_triste_emitter, phonemize=lambda texts, language: ["st"])
    with pytest.raises(ValueError, match="1 IPA for 2 texts"):
        scorer("take.wav", TRISTE_WORDS, 1, READINGS)


def test_audit_takes_a_ready_scorer_over_its_scoring_options():
    findings = audit("triste est le", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                     scorer=TRISTE_PHRASE, scoring="crop", words_of=lambda audio: TRISTE_WORDS)
    assert [(f.ok, f.verdict.margin) for f in findings] == [(True, 2.0)]
    (crop,) = audit("triste est le", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                    scoring="crop", phonemize=_triste_phonemize, emitter=_triste_emitter,
                    words_of=lambda audio: TRISTE_WORDS)
    assert (crop.verdict.reading, crop.verdict.margin) == ("noun", 0.5)  # options it does not take are ignored


def test_audit_forwards_each_option_to_the_scorer_that_takes_it():
    words = [{"start": float(i), "end": i + 0.5, "text": w} for i, w in enumerate(["a", "b", "est", "c", "d"])]
    windows, languages = [], []

    def emitter(audio, start, end):
        windows.append((start, end))
        return log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB

    def phonemize(texts, language):
        languages.append(language)
        return ["a" for _ in texts]

    common = dict(readings={"est": READINGS}, emitter=emitter, words_of=lambda audio: words)
    audit("a b est c d", "t.wav", scoring="phrase", context=2, padding=0.0, language="en",
          phonemize=phonemize, **common)
    assert windows[-1] == (0.0, 4.5) and languages == ["en"]  # context and language reached it
    audit("a b est c d", "t.wav", scoring="crop", padding=0.25, **common)
    assert windows[-1] == (1.75, 2.75)  # padding reached the crop scorer
    lo, hi = (audit("a b est c d", "t.wav", scoring="spot", filler_penalty=f, **common)[0].verdict.scores
              for f in (0.5, 3.0))
    assert lo != hi  # filler_penalty reached the spot scorer


def test_an_explicit_margin_wins_over_the_scorers_in_audit_and_render_verified():
    words = [{"start": 0.0, "end": 0.3, "text": "est"}]
    emitter = _emitter_hearing({"take": ["ɛ"]})
    [finding] = audit("est", "take", readings={"est": READINGS}, scoring="crop", margin=7.0,
                      emitter=emitter, words_of=lambda audio: words)
    assert finding.verdict.margin == 7.0
    [line] = render_verified(["est"], checks={1: [("est", READINGS, "verb")]}, render=lambda *a: "take",
                             emitter=emitter, words_of=lambda audio: words, scorer="crop", margin=7.0)
    assert line.chosen.verdicts[0].margin == 7.0


# heteronyms elided onto a clitic (#47) ----------------------------------------


def test_flag_risks_flags_a_heteronym_after_a_noun_clitic_only():
    from voxy.speechtext import NOUN_CLITICS

    text = "Il est à l'Est, c'est loin, vent d’est"
    risks = flag_risks(text, heteronyms={"est": ()}, clitics=NOUN_CLITICS["fr"])
    assert [(r.clitic, r.word) for r in risks] == [("", "est"), ("l'", "Est"), ("d’", "est")]
    assert [r.word for r in flag_risks(text, heteronyms={"est": ()})] == ["est"]  # default: as before


def test_audit_keeps_c_est_l_est_and_est_apart_on_one_line():
    from voxy.speechtext import Risk

    text = "C'est à l'Est, il est là"
    # Whisper's split: the apostrophe goes with the word
    said = [" C", "'est", " à", " l", "'est", " il", " est", " là."]
    words = [{"start": float(i), "end": i + 0.3, "text": w} for i, w in enumerate(said)]

    def emitter(audio, start, end):  # the noun around "l'Est" (t = 4), the verb elsewhere
        noun, verb = ["a", "ɛ", "ɛ", "s", "s", "t", "t", "a"], ["a", "ɛ", "ɛ", "<pad>", "a"]
        heard = noun if 3 <= start + 0.08 < 5 else verb
        return log_probs_from_path(_ids(heard), vocab_size=len(VOCAB)), VOCAB

    def spacy_like(text):  # what pos_detector proposes: c'est's est comes first
        return [Risk(1, "est", "pos", expected="verb", clitic="C'"),
                Risk(1, "Est", "pos", expected="noun", clitic="l'"),
                Risk(1, "est", "pos", expected="verb")]

    findings = audit(text, "take.wav", readings={"est": READINGS}, detectors=[spacy_like],
                     scoring="spot", context=0, emitter=emitter, words_of=lambda audio: words)
    assert [(f.risk.clitic, f.verdict.expected, f.verdict.start, f.ok) for f in findings] == [
        ("l'", "noun", 4.0, True), ("", "verb", 6.0, True)]


def test_render_checks_skip_elided_risks_and_leave_that_words_reading_open():
    from voxy.speechtext import Risk

    risks = [Risk(1, "est", "pos", expected="verb"), Risk(1, "Est", "pos", expected="noun", clitic="l'"),
             Risk(2, "est", "pos", expected="verb"), Risk(3, "Est", "pos", expected="noun", clitic="l'")]
    # line 1: an ASR hearing "l'" | "Est" would judge that noun by "verb", so no reading;
    # line 2: no elided form, checked as before; line 3: only the elided form, not checked
    assert checks_by_line(risks, readings={"est": READINGS}) == {
        1: [("est", READINGS, None)], 2: [("est", READINGS, "verb")]}


def test_noun_clitics_are_elisions_and_a_line_initial_elided_capital_is_the_trigger():
    from voxy.speechtext import ELISIONS, NOUN_CLITICS

    for language, clitics in NOUN_CLITICS.items():
        assert set(clitics) <= set(ELISIONS[language]), language
    [risk] = flag_risks("Il dort,\nL'est du ciel", heteronyms={"est": ()}, clitics=("l'",))
    assert (risk.clitic, risk.word, risk.line_initial_capital) == ("L'", "est", True)


def test_phrase_scoring_writes_an_elided_clitic_instead_of_its_letter_name():
    from voxy.pronounce import phrase_readings, phrase_scorer, spoken_context

    fr = {"l'": "l", "d'": "d"}
    # Whisper's split inside the context, and a curly, capitalised clitic left at the end
    assert spoken_context([{"text": " l"}, {"text": "'aube"}, {"text": " L’"}], elisions=fr) == ("l'aube", "l")
    assert spoken_context([{"text": " read"}, {"text": " 'War"}], elisions=fr) == ("read 'War", "")
    vocab = ["<pad>", "ɛ", "s", "t", "a", "l", "d"]
    # "à l'Est d'": the clitics on both sides are written out, never phonemized
    words = [{"start": 0.0, "end": 0.2, "text": "à"}, {"start": 0.2, "end": 0.3, "text": "l'"},
             {"start": 0.3, "end": 0.6, "text": "Est"}, {"start": 0.6, "end": 0.7, "text": "d'"}]
    log_probs = log_probs_from_path([4, 5, 1, 2, 3, 6], vocab_size=len(vocab))
    asked = []

    def phonemize(texts, language):  # espeak's habit: a standalone l' is /ɛl/
        asked.extend(texts)
        return [t.replace("à", "a").replace("l'", "ɛl").replace(" ", "") for t in texts]

    emit = lambda audio, start, end: (log_probs, vocab)
    scores = phrase_scorer(emitter=emit, phonemize=phonemize, context=2)("take.wav", words, 2, READINGS)
    assert asked == ["à"] and scores == phrase_readings(log_probs, vocab, READINGS, before="al", after="d")
    asked.clear()  # no elision table: the old behaviour
    phrase_scorer(emitter=emit, phonemize=phonemize, context=2, elisions={})("take.wav", words, 2, READINGS)
    assert asked == ["à l'", "d'"]


def test_c_est_does_not_turn_off_the_check_of_a_plain_est():
    from voxy.speechtext import Risk, pos_detector

    tags = [(0, "C'", "PRON"), (2, "est", "AUX"), (6, "ici", "ADV"), (10, "qu'", "SCONJ"),
            (13, "il", "PRON"), (16, "est", "AUX"), (20, "né", "VERB")]
    risks = pos_detector(tagger=lambda text: tags)("C'est ici qu'il est né")
    assert [r.clitic for r in risks] == ["C'", ""]
    assert checks_by_line(risks, readings={"est": READINGS}) == {1: [("est", READINGS, "verb")]}
    # a clitic token that is not right against the word ("l' Est") is not its clitic
    spaced = pos_detector(tagger=lambda text: [(0, "l'", "DET"), (3, "Est", "PROPN")])("l' Est")
    assert [r.clitic for r in spaced] == [""]


# render_verified through audit (#48) --------------------------------------------


def test_render_verified_with_audit_options_retries_an_elided_heteronym():
    heard = {}

    def render(text, line, attempt):
        heard[f"{line}-{attempt}"] = ["ɛ"] if attempt == 0 else ["ɛ", "s", "t"]  # noun on take 2
        return f"{line}-{attempt}"

    words = lambda audio: [{"start": 0.0, "end": 0.1, "text": " à"}, {"start": 0.1, "end": 0.2, "text": " l'"},
                           {"start": 0.2, "end": 0.5, "text": "Est"}]
    verify = audit_verifier(
        ["à l'Est"], emitter=_emitter_hearing(heard), words_of=words, scorer="crop",
        readings={"est": READINGS}, expected={"l'est": "noun"},
    )
    [line] = render_verified(["à l'Est"], render=render, verify=verify)
    assert [t.audio for t in line.takes] == ["1-0", "1-1"]  # the misread "l'Est" was retried
    assert line.chosen.attempt == 1 and line.verified and line.unconfirmed == []


def test_render_verified_with_audit_options_tells_occurrences_apart_and_gives_real_line_numbers():
    seen = []

    def expected(risk):  # one reading per occurrence, decided by the risk, on its real line
        seen.append(risk.line)
        return "noun" if risk.clitic else "verb"

    heard = {"2-0": ["ɛ"]}  # every window sounds like the verb: "l'Est" must fail, "est" pass
    said = [" il", " est", " à", " l'", "Est"]
    words = lambda audio: [{"start": i * 0.3, "end": i * 0.3 + 0.2, "text": w} for i, w in enumerate(said)]
    lines = ["rien", "il est à l'Est"]
    verify = audit_verifier(
        lines, emitter=_emitter_hearing(heard), words_of=words, scorer="crop",
        readings={"est": READINGS}, expected=expected,
    )
    first, second = render_verified(
        lines, render=lambda text, line, attempt: f"{line}-{attempt}", verify=verify, max_attempts=1,
    )
    assert first.verified and first.chosen.findings == ()
    assert set(seen) == {2}
    assert [(f.risk.clitic, f.ok) for f in second.chosen.findings] == [("", True), ("l'", False)]
    assert not second.verified


def test_render_verified_runs_detectors_once_on_the_full_text():
    from voxy.speechtext import Risk

    texts = []

    def detector(text):  # sees the whole text; proposes the noun for the "est" of line 2
        texts.append(text)
        return [Risk(line=2, word="est", reason="heteronym", expected="noun")]

    heard = {"1-0": ["ɛ"], "2-0": ["ɛ"], "2-1": ["ɛ", "s", "t"]}
    words = lambda audio: [{"start": 0.0, "end": 0.3, "text": "est"}]
    lines = ["il est la", "est finie"]
    verify = audit_verifier(
        lines, emitter=_emitter_hearing(heard), words_of=words, scorer="crop",
        readings={"est": READINGS}, detectors=[detector],
    )
    first, second = render_verified(
        lines, render=lambda text, line, attempt: f"{line}-{attempt}", verify=verify, max_attempts=2,
    )
    assert texts == ["il est la\nest finie"]  # once, not once per take or line
    assert [f.expected for f in first.chosen.findings] == [None]  # not line 2's proposal
    assert second.chosen.attempt == 1 and second.verified  # the proposal reached line 2


def test_render_verified_refuses_a_line_with_a_newline():
    with pytest.raises(ValueError, match="single line"):
        audit_verifier(["a\nb"])


def test_render_verified_takes_verify_or_checks_not_both():
    with pytest.raises(ValueError, match="not both"):
        render_verified([], checks={}, verify=lambda *a: [], render=None)


def test_render_verified_takes_any_verifier_and_derives_verdicts_from_findings():
    from voxy.pronounce import Finding, Verdict
    from voxy.speechtext import Risk

    bad = Verdict("est", 0, 1, {"verb": -9.0, "noun": -1.0}, expected="verb")
    calls = []

    def verify(text, audio, line):  # a custom seam: bad on the first take, then clean
        calls.append((text, audio, line))
        risk = Risk(line, "est", "heteronym")
        return [Finding(risk, bad if audio.endswith("-0") else None)]

    [line] = render_verified(["il est"], render=lambda t, n, a: f"{n}-{a}", verify=verify)
    assert calls == [("il est", "1-0", 1), ("il est", "1-1", 1)]
    first, second = line.takes
    assert first.verdicts == (bad,) and first.failing == [bad] and second.verdicts == ()
    assert line.chosen is second


def test_render_verified_audit_mode_empty_options_still_retries_and_reports_real_lines():
    heard = {}

    def render(text, line, attempt):
        heard[f"{line}-{attempt}"] = ["ɛ"]  # always the verb; the noun is expected
        return f"{line}-{attempt}"

    words = lambda audio: [{"start": 0.0, "end": 0.3, "text": "est"}]
    lines = ["", "est"]
    blank, line = render_verified(
        lines, render=render, max_attempts=2,
        verify=audit_verifier(lines, emitter=_emitter_hearing(heard), words_of=words, scorer="crop",
                              readings={"est": READINGS}, expected={"est": "noun"}),
    )
    assert blank.takes == () and len(line.takes) == 2  # retried: the word was misread
    assert [f.risk.line for f in line.chosen.findings] == [2]
    [only] = render_verified(["rien"], render=render, max_attempts=3,
                             verify=audit_verifier(["rien"], readings={"est": READINGS},
                                                   emitter=_emitter_hearing(heard), words_of=words))
    assert len(only.takes) == 1  # no risk, one render
    [empty] = render_verified(
        ["est"], render=render, max_attempts=2,
        verify=audit_verifier(["est"], readings={"est": READINGS}, expected={"est": "noun"},
                              emitter=_emitter_hearing(heard), words_of=lambda audio: [], scorer="crop"))
    assert empty.unconfirmed == ["est"] and not empty.verified  # ASR never found it


def test_audit_verifier_options_scoring_beats_the_outer_scorer():
    from voxy.pronounce import _line_audit_options

    kwargs = _line_audit_options({"scoring": "spot"}, 3, scorer=TRISTE_PHRASE)
    assert kwargs["scoring"] == "spot" and "scorer" not in kwargs


def test_an_llm_proposal_for_an_elided_noun_reaches_audit_on_the_elided_place():
    from voxy.speechtext import llm_detector

    chat = lambda _: '[{"line": 1, "word": "l\'Est", "readings": ["verb", "noun"], "expected": "noun"}]'
    said = [" Il", " est", " à", " l", "'Est"]
    words = [{"start": float(i), "end": i + 0.3, "text": w} for i, w in enumerate(said)]

    def emitter(audio, start, end):  # the verb around "est" (t = 1), the noun around "l'Est"
        heard = ["a", "ɛ", "s", "t", "a"] if start + 0.08 > 3 else ["a", "ɛ", "a"]
        return log_probs_from_path([VOCAB.index(x) for x in heard], vocab_size=len(VOCAB)), VOCAB

    findings = audit("Il est à l'Est", "t.wav", readings={"est": READINGS}, detectors=[llm_detector(chat=chat)],
                     scoring="spot", context=0, emitter=emitter, words_of=lambda audio: words)
    assert [(f.risk.clitic, f.verdict.expected) for f in findings] == [("", None), ("l'", "noun")]


def test_a_detectors_bad_proposal_is_not_blamed_on_the_callers_mapping():
    class Proposal:  # the detector names a reading "as" does not have
        line, word, clitic, expected = 1, "as", "", "pronoun"

    readings = {"est": READINGS, "as": {"verb": "a", "noun": "as"}}
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    words = [{"start": 0.0, "end": 0.2, "text": "est"}, {"start": 1.0, "end": 1.2, "text": "as"}]
    with pytest.warns(UserWarning, match="line 1 'as': 'pronoun'"):
        findings = audit("est as", "take.wav", readings=readings, scoring="spot",
                         expected={"est": "verb"}, detectors=[lambda text: [Proposal()]],
                         emitter=heard, words_of=lambda audio: words)
    assert [(f.risk.word, f.expected) for f in findings] == [("est", "verb"), ("as", None)]


def test_audit_checks_an_expected_mapping_whole_key_typos_and_clitic_keys_included():
    def never(*args):
        raise AssertionError("called before the expected readings were checked")

    run = lambda text, expected: audit(text, "take.wav", readings={"est": READINGS}, expected=expected,
                                       scoring="spot", emitter=never, words_of=never)
    with pytest.raises(ValueError, match=r"'ets': 'ets' is not a word of the readings table"):
        run("est", {"est": "verb", "ets": "noun"})  # a typo would silently never match
    with pytest.raises(ValueError, match=r"\"l'est\": 'x' not in \['noun', 'verb'\]"):
        run("à l'Est", {"l'est": "x"})
    with pytest.raises(ValueError, match=r"'L’esst': 'esst' is not a word"):
        run("à l'Est", {"L’esst": "noun"})
    with pytest.raises(ValueError, match=r"'rien': 'rien' is not a word"):
        run("rien", {"rien": "noun"})  # checked even when the text flags nothing


def test_audit_refuses_a_bad_name_from_an_expected_function():
    def never(*args):
        raise AssertionError("called before the expected readings were checked")

    with pytest.raises(ValueError, match=r"line 2 'est': 'adjective' not in"):
        audit("rien\nest", "take.wav", readings={"est": READINGS}, scoring="spot",
              expected=lambda risk: "adjective", emitter=never, words_of=never)


def test_audit_verifier_refuses_a_bad_expected_name_before_any_render_with_its_real_line():
    lines = ["rien", "", "il est là"]
    with pytest.raises(ValueError, match=r"line 3 'est': 'adjective' not in"):
        audit_verifier(lines, readings={"est": READINGS},
                       expected=lambda risk: "noun" if risk.clitic else "adjective")
    with pytest.raises(ValueError, match=r"'ets': 'ets' is not a word"):
        audit_verifier(lines, readings={"est": READINGS}, expected={"ets": "noun"})
    rendered = []
    with pytest.raises(ValueError, match="'adjective' not in"):
        render_verified(lines, render=lambda *a: rendered.append(a),
                        verify=audit_verifier(lines, readings={"est": READINGS}, expected={"est": "adjective"}))
    assert rendered == []  # refused before the first (paid) render


def test_audit_verifier_warns_once_about_every_bad_proposal_with_its_real_line():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Proposal:
        line: int
        word: str
        expected: str
        clitic: str = ""

    def detector(text):
        return [Proposal(2, "est", "pronoun"), Proposal(3, "est", "pronoun"), Proposal(4, "est", "verb")]

    lines = ["rien", "il est", "il est", "il est"]
    with pytest.warns(UserWarning) as caught:
        audit_verifier(lines, readings={"est": READINGS}, detectors=[detector])
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "line 2 'est'" in message and "line 3 'est'" in message and "line 4" not in message


def test_a_word_asr_heard_as_another_is_scored_where_the_aligned_text_puts_it():
    """#109: audit(align_missing=...) checks what ASR could not place."""
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    asr = [{"start": 0.0, "end": 0.2, "text": "lait"}]  # ASR heard another word
    aligned = []

    def align_missing(audio, words, **crop):
        aligned.append(list(words))
        return [{"start": 0.0, "end": 0.3}]

    text = "est"
    without = audit(text, "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                    scoring="spot", emitter=heard, words_of=lambda audio: asr)
    assert without[0].verdict is None and without[0].located is None
    found = audit(text, "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                  scoring="spot", emitter=heard, words_of=lambda audio: asr,
                  align_missing=align_missing)
    assert aligned == [["est"]] and found[0].located == "text" and found[0].ok is True


def test_words_asr_placed_keep_their_asr_timing_and_say_so():
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    calls = []
    found = audit("est", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                  scoring="spot", emitter=heard,
                  words_of=lambda audio: [{"start": 0.0, "end": 0.2, "text": "est"}],
                  align_missing=lambda audio, words, **crop: calls.append(words) or [])
    assert found[0].located == "asr" and calls == []  # never aligned: nothing missing


def test_a_failed_alignment_warns_and_leaves_the_word_unchecked():
    def too_long(audio, words, **crop):
        raise ValueError("31 s of audio is over max_seconds=30.0")

    with pytest.warns(UserWarning, match="could not align"):
        found = audit("est", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                      scoring="spot", emitter=lambda *a: None,
                      words_of=lambda audio: [{"start": 0.0, "end": 0.2, "text": "lait"}],
                      align_missing=too_long)
    assert found[0].verdict is None



def test_a_worker_error_from_the_aligner_also_warns_rather_than_crashes():
    from voxy.worker import WorkerError

    def worker_refuses(audio, words, **crop):
        raise WorkerError("ValueError: 39 s of audio is over max_seconds=30.0")

    with pytest.warns(UserWarning, match="could not align"):
        found = audit("est", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                      scoring="spot", emitter=lambda *a: None,
                      words_of=lambda audio: [{"start": 0.0, "end": 0.2, "text": "lait"}],
                      align_missing=worker_refuses)
    assert found[0].verdict is None


def test_an_untimed_neighbour_is_left_out_of_the_context():
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    spans = [{"start": None, "end": None}, {"start": 0.3, "end": 0.6}]  # "il" untimed, then "est"
    found = audit("il est", "take.wav", readings={"est": READINGS}, expected={"est": "verb"},
                  scoring="spot", emitter=heard,
                  words_of=lambda audio: [{"start": 0.0, "end": 0.2, "text": "lait"}],
                  align_missing=lambda audio, words, **crop: spans)
    assert found[0].located == "text" and found[0].verdict.start == 0.3


def test_align_missing_aligns_only_the_gap_between_the_words_asr_placed():
    """#112: the stretch between the nearest placed words, not the whole recording."""
    heard = lambda audio, start, end: (log_probs_from_path(_ids(["a", "ɛ", "a"]), vocab_size=len(VOCAB)), VOCAB)
    asr = [{"start": float(i), "end": i + 0.5, "text": w}
           for i, w in enumerate(["un", "deux", "lait", "trois", "quatre"])]
    calls = []

    def align_missing(audio, words, *, start=None, end=None):
        calls.append((list(words), start, end))
        return [{"start": start + k * 0.5, "end": start + k * 0.5 + 0.4} for k, _ in enumerate(words)]

    found = audit("un deux est trois quatre", "take.wav", readings={"est": READINGS},
                  expected={"est": "verb"}, scoring="spot", emitter=heard,
                  words_of=lambda audio: asr, align_missing=align_missing)
    # two placed words each side, plus a margin: "un deux est trois quatre", 0.0-4.65 s
    assert calls == [(["un", "deux", "est", "trois", "quatre"], 0.0, 4.65)]
    assert found[0].located == "text" and found[0].verdict.start == 1.0


def test_align_words_gives_the_pairs_the_old_matcher_gave():
    """voxy#135: the fleet's aligner (mixing) pairs words as voxy's difflib matcher did."""
    from difflib import SequenceMatcher

    from voxy.pronounce import _text_words, align_words, normal_word, split_elisions

    def old(text, words, elisions=()):
        said = [normal_word(w) for _, w, _ in _text_words(text, elisions=elisions)]
        heard = [normal_word(w["text"]) for w in words]
        blocks = SequenceMatcher(None, said, heard, autojunk=False).get_matching_blocks()
        return {b.a + k: b.b + k for b in blocks for k in range(b.size)}

    def timed(*texts):
        return [{"text": t, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, t in enumerate(texts)]

    cases = [
        ("Il est là", timed(" Il", " et", " est", " là."), ()),
        ("the cat sat on the mat", timed(" The", " cat,", " sat", " on", " a", " mat."), ()),
        ("rates will stay high", timed(" um", " rates", " will", " will", " stay", " high"), ()),
        ("c'est l'été à Paris", split_elisions(timed(" c'est", " l'été", " à", " Paris."), elisions=("c", "l")), ("c", "l")),
    ]
    for text, words, elisions in cases:
        assert align_words(text, words, elisions=elisions) == old(text, words, elisions), text


def test_a_heard_word_that_is_only_punctuation_is_never_paired():
    from voxy.pronounce import align_words

    heard = [{"text": " so", "start": 0.0, "end": 0.2}, {"text": " ...", "start": 0.2, "end": 0.3},
             {"text": " yes", "start": 0.3, "end": 0.5}]
    assert align_words("so yes", heard) == {0: 0, 1: 2}


def test_align_words_orders_heard_words_a_few_ms_apart():
    from voxy.pronounce import align_words

    heard = [
        {"text": " yes", "start": 0.51, "end": 0.9},
        {"text": " so", "start": 0.5, "end": 0.505},  # a hair out of order
    ]
    assert align_words("so yes", heard) == {0: 1, 1: 0}


def test_align_words_ignores_a_heard_word_with_no_times():
    from voxy.pronounce import align_words

    heard = [{"text": " so"}, {"text": " so", "start": 0.0, "end": 0.3}, {"text": " yes", "start": 0.3, "end": 0.6}]
    assert align_words("so yes", heard) == {0: 1, 1: 2}


# a verb before its pronoun -------------------------------------------------------


@pytest.mark.parametrize("said", [
    [" Est", "-ce", " vous", " à", " l", "'est?"],  # Whisper's cut: before the hyphen
    [" Est-ce", " vous", " à", " l'est?"],
])
def test_audit_checks_the_verb_of_an_inversion_where_it_was_said(said):
    words = [{"start": float(i), "end": i + 0.3, "text": w} for i, w in enumerate(said)]

    def emitter(audio, start, end):  # everything is said as the noun
        return log_probs_from_path(_ids(["a", "ɛ", "ɛ", "s", "s", "t", "t", "a"]), vocab_size=len(VOCAB)), VOCAB

    first, second = audit("Est-ce vous à l'est ?", "take.wav", readings={"est": READINGS}, scoring="spot",
                          context=0, emitter=emitter, words_of=lambda audio: words)
    assert (first.risk.word, first.risk.pronouns, first.expected) == ("Est", "-ce", "verb")
    assert first.verdict.start == 0.0 and first.ok is False  # misread, with no detector to say so
    assert second.risk.clitic == "l'" and second.verdict.start == float(len(said) - 1)


def test_audit_keeps_an_inversion_and_the_plain_word_apart():
    from voxy.speechtext import Risk

    text = "Est-ce que l'aube est là"
    words = [{"start": float(i), "end": i + 0.3, "text": w}
             for i, w in enumerate([" Est", "-ce", " que", " l", "'aube", " est", " là"])]
    detector = lambda text: [Risk(1, "est", "x", expected="noun")]  # noqa: E731

    def run(**options):
        found = audit(text, "take.wav", readings={"est": READINGS}, scoring="spot", context=0,
                      emitter=lambda *a: (log_probs_from_path([4], vocab_size=len(VOCAB)), VOCAB),
                      words_of=lambda audio: words, **options)
        return [(f.risk.pronouns, f.expected, f.verdict.start) for f in found]

    assert run() == [("-ce", "verb", 0.0), ("", None, 5.0)]
    assert run(detectors=[detector]) == [("-ce", "verb", 0.0), ("", "noun", 5.0)]
    assert run(expected={"est": "noun"}) == [("-ce", "verb", 0.0), ("", "noun", 5.0)]
    assert run(expected={"Est-ce": "noun"}) == [("-ce", "noun", 0.0), ("", None, 5.0)]
    assert run(pronouns=()) == [("", None, 5.0)]


def test_words_split_before_each_pronoun_as_whisper_cuts_them():
    from voxy.pronounce import split_elisions, spoken_context
    from voxy.speechtext import INVERSIONS

    words = [{"text": " A-t-il,", "start": 0, "end": 1}, {"text": " là-bas", "start": 1, "end": 2}]
    assert [(w["text"], w["start"], w["end"]) for w in split_elisions(words, pronouns=INVERSIONS["fr"])] == [
        (" A", 0, 1), ("-t", 1, 1), ("-il,", 1, 1), (" là-bas", 1, 2)]
    # the neighbours of the flagged word are spoken as one written word
    assert spoken_context([{"text": "-ce"}, {"text": " vous"}]) == ("ce vous", "")
    assert spoken_context([{"text": " a"}, {"text": "-t"}, {"text": "-il"}, {"text": " -5"}]) == ("a-t-il -5", "")


def test_checks_by_line_does_not_lend_an_inversions_verb_to_the_plain_word():
    def risks(text, **expected):
        found = flag_risks(text, heteronyms={"est": READINGS})
        return [replace(r, expected=expected.get("plain")) if not r.pronouns else r for r in found]

    table = {"est": READINGS}
    assert checks_by_line(risks("Est-ce l est"), readings=table) == {1: [("est", READINGS, None)]}
    assert checks_by_line(risks("Est-ce l est", plain="verb"), readings=table) == {1: [("est", READINGS, "verb")]}
    # an ASR hearing "Est" | "-ce" would judge that verb by the noun: left open
    assert checks_by_line(risks("Est-ce l est", plain="noun"), readings=table) == {1: [("est", READINGS, None)]}
    assert checks_by_line(risks("Est-ce loin"), readings=table) == {}


def _spot(text, said, **options):
    """``[(word, pronouns, expected, start)]`` of an audit that hears nothing decisive."""
    options = {"readings": {"est": READINGS}, **options}
    found = audit(text, "take.wav", scoring="spot", context=0, words_of=lambda audio: said,
                  emitter=lambda *a: (log_probs_from_path([5], vocab_size=len(VOCAB)), VOCAB), **options)
    return [(f.risk.word, f.risk.pronouns, f.expected, f.verdict and f.verdict.start) for f in found]


def _heard(*words):
    return [{"text": t, "start": a, "end": b} for t, a, b in words]


def test_a_hyphenated_word_the_table_lists_is_located_whole():
    said = _heard((" Est-ce", 0.0, 0.4), (" vous", 0.5, 0.9))
    assert _spot("Est-ce vous", said, readings={"est-ce": READINGS}) == [("Est-ce", "", None, 0.0)]
    assert _spot("Est-ce vous", said, readings={"est-ce": READINGS}, expected={"est-ce": "noun"})[0][2] == "noun"


@pytest.mark.parametrize("said", [
    [(" Est-", 0.0, 0.2), ("ce", 0.2, 0.4)],
    [(" Est", 0.0, 0.2), (" -ce", 0.2, 0.4)],
    [(" Est\u2011ce", 0.0, 0.4)],
])
def test_an_inversion_is_located_however_its_hyphen_was_heard(said):
    assert _spot("Est-ce loin", _heard(*said, (" loin", 0.5, 0.9))) == [("Est", "-ce", "verb", 0.0)]


def test_words_that_overlap_or_have_no_time_do_not_hide_the_ones_after_an_inversion():
    said = _heard((" Dit-il", 0.0, 0.5), (" est", 0.45, 0.7), (" là", 0.7, 1.2))
    assert _spot("Dit-il est là", said) == [("est", "", None, 0.45)]
    said = [*_heard((" il", 0.0, 0.2), (" est", 0.2, 0.4)), {"text": " rendez-vous"}, {"text": " l'est"}]
    assert _spot("il est rendez-vous", said) == [("est", "", None, 0.2)]


def test_a_missing_word_is_aligned_with_the_whole_inversion_beside_it():
    asked = []

    def aligner(audio, words, *, start, end):
        asked.append((words, start, end))
        return [{"start": float(i), "end": i + 0.5} for i, _ in enumerate(words)]

    said = _heard((" Oui", 0.0, 0.3), (" parle-t-il", 0.3, 0.8), (" et", 0.8, 1.0), (" encore", 1.0, 1.4),
                  (" dit-il", 1.4, 2.0), (" là", 2.0, 2.4))
    found = _spot("Oui parle-t-il est encore dit-il là", said, align_missing=aligner)
    assert found == [("est", "", None, 4.0)]
    [(words, start, end)] = asked
    assert words == ["Oui", "parle", "-t", "-il", "est", "encore", "dit", "-il"]
    assert (start, end) == (0.0, pytest.approx(2.15))


def test_audit_verifier_knows_an_inversion_by_its_place():
    said = _heard((" Est-ce", 0.0, 0.4), (" là", 0.5, 0.9))
    options = dict(readings={"est": READINGS}, words_of=lambda audio: said, scorer="spot",
                   emitter=lambda *a: (log_probs_from_path([5], vocab_size=len(VOCAB)), VOCAB))
    verify = audit_verifier(["Oui", "Est-ce là"], expected={"est-ce": "noun"}, **options)
    [found] = verify("Est-ce là", "take.wav", 2)
    assert (found.risk.line, found.risk.pronouns, found.expected) == (2, "-ce", "noun")
    with pytest.raises(ValueError, match="est-ce"):
        audit_verifier(["Est-ce là"], expected={"est-ce": "noun"}, pronouns=(), **options)


def test_a_piece_of_a_compound_is_not_the_plain_word():
    from voxy.splice import find_phrase

    said = _heard((" Le", 0.0, 0.4), (" sud", 1.0, 1.4), ("-est", 2.0, 2.4), (" est", 3.0, 3.4), (" froid", 4.0, 4.4))
    assert word_spans(said, "est") == [(3.0, 3.4)]
    assert _spot("Le sud-est est froid", said) == [("est", "", None, 3.0)]
    misheard = [w if w["start"] != 3.0 else {**w, "text": " et"} for w in said]
    assert _spot("Le sud-est est froid", misheard) == [("est", "", None, None)]
    bas = _heard((" là", 0.0, 0.4), ("-bas", 0.4, 0.8), (" un", 1.0, 1.2), (" bas", 1.2, 1.5))
    assert find_phrase(bas, "bas")[:2] == (3, 3)


def test_a_dash_before_a_reply_is_not_a_hyphen():
    from voxy.pronounce import split_elisions
    from voxy.speechtext import INVERSIONS

    for said in ([" -", " Ce", " soir"], [" oui-", " il", " est"], ["-", "Ce"]):
        words = _heard(*((t, i, i + 0.5) for i, t in enumerate(said)))
        assert [w["text"] for w in split_elisions(words, pronouns=INVERSIONS["fr"])] == said


def test_an_inversion_beside_words_with_no_time_or_the_same_time():
    untimed = [*_heard((" Dit-il", 0.0, 0.5)), {"text": " euh"}, *_heard((" est", 0.45, 0.7), (" là", 0.7, 1.2))]
    assert _spot("Dit-il est là", untimed) == [("est", "", None, 0.45)]
    together = _heard((" Dit-il", 0.0, 0.5), (" est", 0.0, 0.7), (" là", 0.7, 1.2))
    assert _spot("Dit-il est là", together) == [("est", "", None, 0.0)]


def test_a_mapping_cannot_name_an_inversion_that_is_never_flagged():
    table = {"convient": {"convenir": "ɛ", "convier": "ɛst"}}
    said = _heard((" Convient", 0.0, 0.3), ("-il", 0.3, 0.4), (" ici", 0.5, 0.8), (" il", 0.8, 0.9), (" convient", 1.0, 1.4))
    with pytest.raises(ValueError, match="convient-il"):
        _spot("Convient-il", said, readings=table, expected={"convient-il": "convenir"})
    # and the plain word of the line is found in its own place
    assert _spot("Convient-il ici, il convient", said, readings=table) == [("convient", "", None, 1.0)]
