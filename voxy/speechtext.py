"""Display text vs speech text, and spotting words a model may misread.

A text a person reads and the text a model should be given are not always the same.
Measured case (French, a Qwen3-TTS clone): a verse line starting with a capitalised
verb, "Est parti" after a line "Mon frere", was read as the noun /est/ ("l'Est") in 4
of 4 takes; lowercased ("est parti") it was read correctly in 4 of 4. The capital, not
the line break, is the trigger: line-initial "Est" tokenises like the noun in "l'Est".
ASR checks cannot catch this (Whisper hears "est" either way), so the fix is upstream:

1. :func:`prepare_speech_text` turns display text into speech text: it lowercases a
   *verse-initial* capital that does not start a sentence (keeping deliberate capitals:
   words also capitalised mid-line, or named in ``keep``), then applies a per-language
   respelling table and proper-name aliases, and returns every change it made.
2. :func:`flag_risks` lists the words of a text a model may misread (heteronyms you
   supply, e.g. from Lexique; more detectors plug in through ``extra``), saying which
   ones sit where the capital trigger bites. :func:`pos_detector` is one such
   detector: it tags the text and, for heteronyms whose part of speech picks the
   reading (French "est": verb /ɛ/, noun /ɛst/), names the ``expected`` reading;
   :func:`llm_detector` asks a language model for the risky words and their readings.

Engines differ in what they accept: for several local models text is the only lever
(they take no phonemes or SSML), so this is a text-level step; it plugs into
``LocalCloneSpeechModel(text_prep=...)``. Verifying the audio itself (phoneme
recognition of the flagged words) is :mod:`voxy.pronounce`.

>>> text = "Mon frere\\nEst parti\\nLoin d'ici."
>>> prepare_speech_text(text).speech
"Mon frere\\nest parti\\nloin d'ici."
>>> prepare_speech_text(text, keep={"Est", "Loin"}).speech == text
True
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field

#: What closes a sentence: the next line's capital then starts a new one.
SENTENCE_END = re.compile(r"[.!?…]['\"”’»)\]]*\s*$")
#: Elided clitics as said before a vowel, by language: a phonemizer reads one left
#: standalone (``l'`` split by ASR from ``Est``) as a letter name (espeak: ``l'`` /ɛl/,
#: ``d'`` /de/, ``j'`` /ʒi/), a vowel that is not in the audio.
ELISIONS: dict[str, dict[str, str]] = {
    "fr": {
        "l'": "l",
        "d'": "d",
        "j'": "ʒ",
        "m'": "m",
        "t'": "t",
        "s'": "s",
        "n'": "n",
        "c'": "s",
        "qu'": "k",
        "jusqu'": "ʒysk",
        "lorsqu'": "lɔʁsk",
        "puisqu'": "pɥisk",
        "quoiqu'": "kwak",
    },
}

#: Clitics after which a heteronym is still flagged, by language: those that can come
#: before its noun reading ("l'Est", "vent d'est"). After the others ("c'est", "s'est",
#: "n'est") only the verb fits, and flagging every "c'est" would swamp a French text.
NOUN_CLITICS: dict[str, tuple[str, ...]] = {"fr": ("l'", "d'")}


def split_clitic(word: str, clitics: Collection[str]) -> tuple[str, str]:
    """``(clitic, rest)`` of ``word`` when it starts with one of ``clitics`` (written
    with a straight apostrophe, lowercase), else ``("", word)``.

    >>> split_clitic("L’Est", ("l'",)), split_clitic("c'est", ("l'",))
    (('L’', 'Est'), ('', "c'est"))
    >>> split_clitic("l'", ("l'",))  # a clitic alone is a word
    ('', "l'")
    """
    normal = word.replace("’", "'").casefold()
    for clitic in sorted(clitics, key=len, reverse=True):
        if normal.startswith(clitic) and len(word) > len(clitic):
            return word[: len(clitic)], word[len(clitic) :]
    return "", word


_WORD = re.compile(r"[^\W\d_][\w'’-]*", re.UNICODE)
_LEADING_WORD = re.compile(r"^(\s*[\"'“‘«(\[—–-]*\s*)([^\W\d_][\w'’-]*)", re.UNICODE)


@dataclass(frozen=True)
class Change:
    """One edit :func:`prepare_speech_text` made (``line`` counts from 1)."""

    line: int
    original: str
    replacement: str
    reason: str


@dataclass(frozen=True)
class SpeechText:
    """The text to show (``display``), the text to speak (``speech``) and what changed."""

    display: str
    speech: str
    changes: tuple[Change, ...] = ()

    def __str__(self) -> str:
        return self.speech


@dataclass(frozen=True)
class Risk:
    """A word a model may misread: where it is, why it is flagged, its known readings."""

    line: int
    word: str
    reason: str
    readings: tuple[str, ...] = ()
    line_initial_capital: bool = False
    #: The reading the context picks (a name among ``readings``), when a detector knows it.
    expected: str | None = None
    #: The clitic the word is elided onto, as written ("l'" of "l'Est"); ``word`` is "Est".
    clitic: str = ""


def _starts_sentence(previous_line: str | None) -> bool:
    """Whether a line begins a sentence: it opens a paragraph, or the line before ended one."""
    return previous_line is None or bool(SENTENCE_END.search(previous_line))


def _mid_line_capitals(lines: list[str]) -> set[str]:
    """Words that appear capitalised somewhere other than the start of a line (deliberate)."""
    found = set()
    for line in lines:
        words = _WORD.findall(line)
        for word in words[1:]:
            if word[0].isupper():
                found.add(word)
    return found


def _replace_words(
    line: str, table: Mapping[str, str]
) -> tuple[str, list[tuple[str, str]]]:
    """Replace whole words of ``line`` found in ``table`` (case-insensitive); list the swaps."""
    lowered = {key.casefold(): value for key, value in table.items()}
    swaps: list[tuple[str, str]] = []

    def swap(match: re.Match) -> str:
        word = match.group(0)
        value = lowered.get(word.casefold())
        if value is None or value == word:
            return word
        swaps.append((word, value))
        return value

    return _WORD.sub(swap, line), swaps


def prepare_speech_text(
    text: str,
    *,
    lowercase_verse_initial: bool = True,
    keep: Collection[str] = (),
    respellings: Mapping[str, str] | None = None,
    aliases: Mapping[str, str] | None = None,
    transforms: Iterable[Callable[[str], str]] = (),
) -> SpeechText:
    """Display text in, speech text out, with a record of every change.

    Args:
        text: The text as a reader sees it (lines may be verse lines).
        lowercase_verse_initial: Lowercase a line-initial capital that does not start
            a sentence (the first line of a paragraph, or a line after one ending in
            ``. ! ? …``, keeps its capital).
        keep: Words whose capital is deliberate and stays (compared exactly). Words
            also capitalised elsewhere in a line are kept automatically.
        respellings: Word -> same-sound spelling, whole words, case-insensitive (e.g.
            a language's ambiguous forms written unambiguously).
        aliases: Proper name -> pronounceable spelling, whole words, case-insensitive.
        transforms: Extra ``text -> text`` steps applied last, over the whole text.

    Returns:
        A :class:`SpeechText`.
    """
    lines = text.split("\n")
    deliberate = set(keep) | _mid_line_capitals(lines)
    changes: list[Change] = []
    out: list[str] = []
    previous: str | None = None
    for number, line in enumerate(lines, 1):
        new = line
        if lowercase_verse_initial and line.strip():
            lead = _LEADING_WORD.match(line)
            if lead and lead.group(2)[0].isupper() and lead.group(2) not in deliberate:
                if not _starts_sentence(previous):
                    word = lead.group(2)
                    lowered = word[0].lower() + word[1:]
                    new = lead.group(1) + lowered + line[lead.end() :]
                    changes.append(
                        Change(
                            number,
                            word,
                            lowered,
                            "verse-initial capital, not a sentence start",
                        )
                    )
        for table, reason in ((aliases, "alias"), (respellings, "respelling")):
            if table:
                new, swaps = _replace_words(new, table)
                changes += [Change(number, a, b, reason) for a, b in swaps]
        out.append(new)
        previous = line if line.strip() else None  # a blank line opens a paragraph
    speech = "\n".join(out)
    for transform in transforms:
        speech = transform(speech)
    return SpeechText(display=text, speech=speech, changes=tuple(changes))


def flag_risks(
    text: str,
    *,
    heteronyms: Mapping[str, Iterable[str]] | Collection[str] = (),
    extra: Iterable[Callable[[str], Iterable[Risk]]] = (),
    clitics: Collection[str] = (),
) -> list[Risk]:
    """Words of ``text`` a model may misread, in text order.

    Args:
        text: The text that will be spoken (run it through :func:`prepare_speech_text`
            first to see what is left).
        heteronyms: Words with more than one reading, as a collection or as
            ``{word: readings}`` (e.g. from Lexique). Matched case-insensitively.
        extra: More detectors, each ``text -> risks`` (a part-of-speech rule, an LLM
            proposer). Their risks are merged in by line.
        clitics: Clitics a heteronym may be elided onto and still be flagged
            (e.g. :data:`NOUN_CLITICS`): "l'Est" is then the risk ``Est`` with
            ``clitic="l'"``.

    A heteronym that is capitalised at a line start where no sentence begins is flagged
    with ``line_initial_capital=True``: that is where the capital trigger bites.
    """
    table = (
        {k.casefold(): tuple(v) for k, v in heteronyms.items()}
        if isinstance(heteronyms, Mapping)
        else {w.casefold(): () for w in heteronyms}
    )
    risks: list[Risk] = []
    previous: str | None = None
    for number, line in enumerate(text.split("\n"), 1):
        lead = _LEADING_WORD.match(line)
        for match in _WORD.finditer(line):
            clitic, word = split_clitic(match.group(0), clitics)
            if word.casefold() not in table:
                continue
            first = bool(lead) and match.start() == lead.start(2)
            capital_trigger = (
                first and match.group(0)[0].isupper() and not _starts_sentence(previous)
            )
            risks.append(
                Risk(
                    number,
                    word,
                    "a capital at the start of a verse line that does not start a sentence"
                    if capital_trigger
                    else "a word with more than one reading",
                    table[word.casefold()],
                    capital_trigger,
                    clitic=clitic,
                )
            )
        previous = line if line.strip() else None
    for detector in extra:
        risks += list(detector(text))
    return sorted(risks, key=lambda r: r.line)


# Part-of-speech detector ------------------------------------------------------------

#: A tagger: ``text -> (char offset, token, universal POS tag)`` for every token.
Tagger = Callable[[str], Iterable[tuple[int, str, str]]]

#: The spaCy model :func:`spacy_tagger` loads by default (French).
DFLT_SPACY_MODEL = "fr_core_news_sm"

#: French reading names by universal POS tag, the one place they are spelled: the names
#: of voxy's French table (``voxy.pronounce.heteronym_readings``), of
#: :data:`FRENCH_POS_HETERONYMS` and of the readings ``voxy.lexique`` derives.
FRENCH_READING_NAMES: Mapping[str, str] = {
    "NOUN": "noun",
    "PROPN": "noun",
    "VERB": "verb",
    "AUX": "verb",
    "ADJ": "adjective",
    "ADV": "adverb",
    "PRON": "pronoun",
    "DET": "det",
    "NUM": "numeral",
    "ADP": "preposition",
    "CCONJ": "conjunction",
    "SCONJ": "conjunction",
    "INTJ": "interjection",
}


def _reading_names(*tags: str) -> dict[str, str]:
    """``{UPOS: reading name}`` for ``tags``, from :data:`FRENCH_READING_NAMES`."""
    return {tag: FRENCH_READING_NAMES[tag] for tag in tags}


#: French heteronyms whose part of speech picks the reading: ``{word: {UPOS: reading}}``.
#: Not here: *fils* and *plus*, whose readings share a part of speech (meaning decides).
_VERB = _reading_names("AUX", "VERB")
_NOUN = _reading_names("NOUN", "PROPN")
_ADJECTIVE = _reading_names("ADJ")
#: 3rd-plural verbs whose *-ent* is silent, against a noun or adjective in /ɑ̃/.
_ENT_NOUNS = (
    "parent",
    "président",
    "résident",
    "talent",
    "ferment",
    "équivalent",
    "affluent",
    "expédient",
)
_ENT_ADJECTIVES = (
    "content",
    "violent",
    "excellent",
    "négligent",
    "influent",
    "convergent",
    "divergent",
    "émergent",
    "évident",
    "insolent",
    "somnolent",
    "urgent",
    "coïncident",
)
#: Nouns in *-tions* against a 1st-plural verb (*nous portions*).
_TIONS = (
    "portions",
    "inventions",
    "intentions",
    "relations",
    "mentions",
    "options",
    "éditions",
    "affections",
    "exceptions",
)
FRENCH_POS_HETERONYMS: Mapping[str, Mapping[str, str]] = {
    "est": {**_VERB, **_NOUN, "ADJ": FRENCH_READING_NAMES["NOUN"]},
    "sens": {**_NOUN, **_VERB},
    "as": {**_VERB, **_NOUN},
    "lis": {**_NOUN, **_VERB},
    "couvent": {**_NOUN, **_VERB},
    "fier": {**_ADJECTIVE, **_VERB},
    "vis": {**_VERB, **_NOUN},
    "tous": _reading_names("DET", "PRON"),
    **{w: {**_NOUN, **_VERB} for w in _ENT_NOUNS + _TIONS},
    **{w: {**_ADJECTIVE, **_VERB} for w in _ENT_ADJECTIVES},
}


def spacy_tagger(model: str = DFLT_SPACY_MODEL) -> Tagger:
    """A :data:`Tagger` over a spaCy pipeline, loaded on first use.

    Needs ``pip install 'voxy[pos]'`` and the model itself
    (``python -m spacy download fr_core_news_sm``).
    """
    nlp = None

    def tag(text: str) -> Iterable[tuple[int, str, str]]:
        nonlocal nlp
        if nlp is None:
            try:
                import spacy
            except ImportError as error:
                raise ImportError(
                    "the part-of-speech detector needs spaCy: pip install 'voxy[pos]'"
                ) from error
            try:
                nlp = spacy.load(model)
            except OSError as error:
                raise OSError(
                    f"spaCy model {model!r} is not installed: "
                    f"python -m spacy download {model}"
                ) from error
        return [(t.idx, t.text, t.pos_) for t in nlp(text)]

    return tag


def pos_detector(
    rules: Mapping[str, Mapping[str, str]] = FRENCH_POS_HETERONYMS,
    *,
    tagger: Tagger | None = None,
    clitics: Collection[str] = tuple(ELISIONS["fr"]),
) -> Callable[[str], list[Risk]]:
    """A :func:`flag_risks` ``extra`` detector: heteronyms whose part of speech picks the reading.

    Run it on the *speech* text (:func:`prepare_speech_text`): a stray verse-initial
    capital fools the tagger the same way it fools the speech model.

    Args:
        rules: ``{word: {UPOS tag: reading name}}``, words matched case-insensitively
            (default :data:`FRENCH_POS_HETERONYMS`).
        tagger: ``text -> (offset, token, UPOS)``; default :func:`spacy_tagger`
            (French), loaded on first use.
        clitics: Elision clitics (straight apostrophe, lowercase): a risk right after
            one of them ("l'" then "Est") gets it as its ``clitic``; an opening quote
            does not count.

    >>> fake = lambda text: [(0, "Il", "PRON"), (3, "est", "AUX"), (7, "parti", "VERB")]
    >>> [(r.word, r.expected) for r in pos_detector(tagger=fake)("Il est parti")]
    [('est', 'verb')]
    >>> fake = lambda text: [(0, "à", "ADP"), (2, "l'", "DET"), (4, "Est", "PROPN")]
    >>> [(r.clitic, r.word, r.expected) for r in pos_detector(tagger=fake)("à l'Est")]
    [("l'", 'Est', 'noun')]
    >>> fake = lambda text: [(0, "'", "PUNCT"), (1, "est", "AUX")]  # a quote, not a clitic
    >>> [(r.clitic, r.word) for r in pos_detector(tagger=fake)("'est")]
    [('', 'est')]
    """
    table = {w.casefold(): dict(by_tag) for w, by_tag in rules.items()}
    tag = tagger

    def detect(text: str) -> list[Risk]:
        nonlocal tag
        if tag is None:
            tag = spacy_tagger()
        risks = []
        previous_end, previous = -1, ""
        for offset, token, pos in tag(text):
            # an elided token ("l'" then "Est", adjacent) is the risk's clitic
            elided = previous.replace("’", "'").casefold() in clitics
            clitic = previous if elided and previous_end == offset else ""
            previous_end, previous = offset + len(token), token
            by_tag = table.get(token.casefold())
            if not by_tag:
                continue
            reading = by_tag.get(pos)
            risks.append(
                Risk(
                    text.count("\n", 0, offset) + 1,
                    token,
                    f"tagged {pos}: its part of speech picks the reading"
                    if reading
                    else f"tagged {pos}, which picks no known reading",
                    tuple(dict.fromkeys(by_tag.values())),
                    expected=reading,
                    clitic=clitic,
                )
            )
        return risks

    return detect


# LLM proposer -----------------------------------------------------------------------

#: The prompt :func:`llm_detector` sends; ``$language`` and ``$text`` are filled in.
LLM_RISK_PROMPT = """You help a text-to-speech system avoid misreadings. Below is a $language text, \
its lines numbered. List the words a speech model may misread: heteronyms (words with \
more than one pronunciation, such as French "est" as a verb or as a noun), names, \
abbreviations. For each, give the line, the word exactly as written, short \
names of its possible readings, and the reading this context needs.

Answer with a JSON list only, one object per word:
[{"line": 2, "word": "est", "readings": ["verb", "noun"], "expected": "verb", "why": "..."}]
Use "expected": null when the context does not decide. Answer [] if nothing is risky.

$text
"""


def _json_list(reply: str) -> list:
    """The first JSON list in a model's ``reply`` (fenced or not); ``[]`` if none parses."""
    import json

    start = reply.find("[")
    while start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(reply[start:])
        except ValueError:
            start = reply.find("[", start + 1)
            continue
        if isinstance(value, list):
            return value
        start = reply.find("[", start + 1)
    return []


def elided_words(line: str, clitics: Collection[str]) -> list[tuple[str, str]]:
    """``(word, clitic)`` of each word of ``line``, as written (clitic ``""`` when none).

    >>> elided_words("Il est à l’Est", ("l'",))
    [('Il', ''), ('est', ''), ('à', ''), ('Est', 'l’')]
    """
    out = []
    for match in _WORD.finditer(line):
        clitic, word = split_clitic(match.group(0), clitics)
        out.append((word, clitic))
    return out


def _same_clitic(a: str, b: str) -> bool:
    return a.replace("’", "'").casefold() == b.replace("’", "'").casefold()


def _proposed_risk(
    item,
    lines: list[str],
    used: set[tuple[int, int]],
    *,
    clitics: Collection[str] = (),
) -> Risk | None:
    """``item`` as a :class:`Risk` if it names a word really on its line, else ``None``.

    A word elided onto one of ``clitics`` ("l'Est") is the risk ``Est`` with that
    ``clitic``. The model may write it elided or bare: a bare word takes the place whose
    spelling (case included) fits, the plain word before an elided one; the n-th
    proposal of a word takes the n-th place (``used`` holds those taken), so a bare
    word that fits several elided places equally ("c'est", "l'est") takes the first:
    write it elided to say which.
    """
    if not isinstance(item, dict):
        return None
    line, word = item.get("line"), item.get("word")
    if not (
        isinstance(line, int) and isinstance(word, str) and 1 <= line <= len(lines)
    ):
        return None
    bare = word.rstrip(".")  # "Dr." is the word "Dr"
    asked_clitic, asked = split_clitic(bare, clitics)
    places = [
        (i, token)
        for i, token in enumerate(elided_words(lines[line - 1], clitics))
        if (line, i) not in used
        and token[0].casefold() == asked.casefold()
        and (not asked_clitic or _same_clitic(token[1], asked_clitic))
    ]
    clitic = ""
    if places:

        def fit(place):  # the spelling fits (case included), then the plain word first
            _, (spelled, elided) = place
            return spelled != asked, elided != ""

        places.sort(key=fit)  # stable: ties go in text order
        (i, (_, clitic)) = places[0]
        used.add((line, i))
        word = asked if asked_clitic else word
    else:  # "d'ici" holds "ici" (an apostrophe that is not one of the clitics)
        parts = {
            part.casefold()
            for m in _WORD.finditer(lines[line - 1])
            for part in re.split(r"['’]", m.group(0))
        }
        if asked_clitic or bare.casefold() not in parts:
            return None  # a word the model made up, or put on the wrong line
    readings = tuple(r for r in item.get("readings") or () if isinstance(r, str))
    expected = item.get("expected")
    why = item.get("why")
    return Risk(
        line,
        word,
        f"proposed by a language model: {why}"
        if isinstance(why, str) and why
        else "proposed by a language model",
        readings,
        expected=expected
        if isinstance(expected, str) and expected in readings
        else None,
        clitic=clitic,
    )


def llm_detector(
    *,
    chat: Callable[[str], str] | None = None,
    language: str = "French",
    prompt: str = LLM_RISK_PROMPT,
    clitics: Collection[str] = tuple(ELISIONS["fr"]),
) -> Callable[[str], list[Risk]]:
    """A :func:`flag_risks` ``extra`` detector that asks a language model for risky words.

    The model's proposals are kept only when the word is really on the line it names,
    and an ``expected`` reading only when it is one of the proposed ``readings``; a
    reply that is not a JSON list proposes nothing.

    Use it beside a heteronym table and :func:`pos_detector`, not instead of them: on one
    chapter of French prose (35 heteronyms) those two flagged all 35 together, and this
    one 20 and 5 with two models (thorwhalen/voxy#20). What it adds is mostly names.

    Args:
        chat: ``prompt -> reply text``; default ``aix.chat`` (``pip install 'voxy[aix]'``,
            keys and model from aix's own config). Each call costs a model request.
        language: The text's language, named in the prompt.
        prompt: A ``string.Template`` with ``$language`` and ``$text`` (numbered lines).
        clitics: The clitics a word is elided onto in ``language`` (as ``pos_detector``); a proposal for
            "l'Est" (or for "Est", when the line only has it elided) carries the
            ``clitic``, as :func:`flag_risks` gives it.

    >>> fake = lambda prompt: '[{"line": 1, "word": "est", "readings": ["verb", "noun"], "expected": "verb"}]'
    >>> [(r.line, r.word, r.expected) for r in llm_detector(chat=fake)("Il est parti")]
    [(1, 'est', 'verb')]
    """
    from string import Template

    template = Template(prompt)

    def detect(text: str) -> list[Risk]:
        nonlocal chat
        if chat is None:
            try:
                from aix import chat as aix_chat
            except ImportError as error:
                raise ImportError(
                    "the LLM proposer needs aix (or pass chat=): pip install 'voxy[aix]'"
                ) from error
            chat = aix_chat
        lines = text.split("\n")
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
        reply = chat(template.substitute(language=language, text=numbered))
        if not isinstance(reply, str):  # a streaming chat yields chunks
            reply = "".join(reply)
        used: set[tuple[int, int]] = set()
        risks = (
            _proposed_risk(item, lines, used, clitics=clitics)
            for item in _json_list(reply)
        )
        return [r for r in risks if r is not None]

    return detect
