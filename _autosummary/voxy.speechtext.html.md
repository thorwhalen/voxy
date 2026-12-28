# voxy.speechtext

Display text vs speech text, and spotting words a model may misread.

A text a person reads and the text a model should be given are not always the same.
Measured case (French, a Qwen3-TTS clone): a verse line starting with a capitalised
verb, “Est parti” after a line “Mon frere”, was read as the noun /est/ (“l’Est”) in 4
of 4 takes; lowercased (“est parti”) it was read correctly in 4 of 4. The capital, not
the line break, is the trigger: line-initial “Est” tokenises like the noun in “l’Est”.
ASR checks cannot catch this (Whisper hears “est” either way), so the fix is upstream:

1. [`prepare_speech_text()`](#voxy.speechtext.prepare_speech_text) turns display text into speech text: it lowercases a
   *verse-initial* capital that does not start a sentence (keeping deliberate capitals:
   words also capitalised mid-line, or named in `keep`), then applies a per-language
   respelling table and proper-name aliases, and returns every change it made.
2. [`flag_risks()`](#voxy.speechtext.flag_risks) lists the words of a text a model may misread (heteronyms you
   supply, e.g. from Lexique; more detectors plug in through `extra`), saying which
   ones sit where the capital trigger bites. [`pos_detector()`](#voxy.speechtext.pos_detector) is one such
   detector: it tags the text and, for heteronyms whose part of speech picks the
   reading (French “est”: verb /ɛ/, noun /ɛst/), names the `expected` reading;
   [`llm_detector()`](#voxy.speechtext.llm_detector) asks a language model for the risky words and their readings.

Engines differ in what they accept: for several local models text is the only lever
(they take no phonemes or SSML), so this is a text-level step; it plugs into
`LocalCloneSpeechModel(text_prep=...)`. Verifying the audio itself (phoneme
recognition of the flagged words) is [`voxy.pronounce`](voxy.pronounce.html.md#module-voxy.pronounce).

```pycon
>>> text = "Mon frere\nEst parti\nLoin d'ici."
>>> prepare_speech_text(text).speech
"Mon frere\nest parti\nloin d'ici."
>>> prepare_speech_text(text, keep={"Est", "Loin"}).speech == text
True
```

### Module Attributes

| [`SENTENCE_END`](#voxy.speechtext.SENTENCE_END)         | the next line's capital then starts a new one.                                                                                                                      |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ELISIONS`](#voxy.speechtext.ELISIONS)             | a phonemizer reads one left standalone (`l'` split by ASR from `Est`) as a letter name (espeak: `l'` /ɛl/, `d'` /de/, `j'` /ʒi/), a vowel that is not in the audio. |
| [`NOUN_CLITICS`](#voxy.speechtext.NOUN_CLITICS)         | those that can come before its noun reading ("l'Est", "vent d'est").                                                                                                |
| [`INVERSIONS`](#voxy.speechtext.INVERSIONS)           | Pronouns that follow a verb after a hyphen, by language ("Est-ce", "a-t-il", "lis-le").                                                                             |
| [`Tagger`](#voxy.speechtext.Tagger)               | `text -> (char offset, token, universal POS tag)` for every token.                                                                                                  |
| [`DFLT_SPACY_MODEL`](#voxy.speechtext.DFLT_SPACY_MODEL)     | The spaCy model [`spacy_tagger()`](#voxy.speechtext.spacy_tagger) loads by default (French).                                                          |
| [`FRENCH_READING_NAMES`](#voxy.speechtext.FRENCH_READING_NAMES) | the names of voxy's French table (`voxy.pronounce.heteronym_readings`), of `FRENCH_POS_HETERONYMS` and of the readings `voxy.lexique` derives.                      |
| [`VERB_READING`](#voxy.speechtext.VERB_READING)         | The reading a word has before a pronoun of [`INVERSIONS`](#voxy.speechtext.INVERSIONS).                                                             |
| [`LLM_RISK_PROMPT`](#voxy.speechtext.LLM_RISK_PROMPT)      | The prompt [`llm_detector()`](#voxy.speechtext.llm_detector) sends; `$language` and `$text` are filled in.                                            |

### Functions

| [`elided_words`](#voxy.speechtext.elided_words)(line, clitics)                      | `(word, clitic)` of each word of `line`, as written (clitic `""` when none).                                                         |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| [`flag_risks`](#voxy.speechtext.flag_risks)(text, \*[, heteronyms, extra, ...])   | Words of `text` a model may misread, in text order.                                                                                  |
| [`llm_detector`](#voxy.speechtext.llm_detector)(\*[, chat, language, prompt, ...])  | A [`flag_risks()`](#voxy.speechtext.flag_risks) `extra` detector that asks a language model for risky words.         |
| [`pos_detector`](#voxy.speechtext.pos_detector)([rules, tagger, clitics, pronouns]) | A [`flag_risks()`](#voxy.speechtext.flag_risks) `extra` detector: heteronyms whose part of speech picks the reading. |
| [`prepare_speech_text`](#voxy.speechtext.prepare_speech_text)(text, \*[, ...])             | Display text in, speech text out, with a record of every change.                                                                     |
| [`spacy_tagger`](#voxy.speechtext.spacy_tagger)([model])                            | A [`Tagger`](#voxy.speechtext.Tagger) over a spaCy pipeline, loaded on first use.                                |
| [`split_clitic`](#voxy.speechtext.split_clitic)(word, clitics)                      | `(clitic, rest)` of `word` when it starts with one of `clitics` (written with a straight apostrophe, lowercase), else `("", word)`.  |
| [`split_pronouns`](#voxy.speechtext.split_pronouns)(word, pronouns, \*[, whole])      | `(rest, tail)` of `word` when it ends with one or more of `pronouns` (written with their hyphen, lowercase), else `(word, "")`.      |

### Classes

| [`Change`](#voxy.speechtext.Change)(line, original, replacement, reason)   | One edit [`prepare_speech_text()`](#voxy.speechtext.prepare_speech_text) made (`line` counts from 1).   |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| [`Risk`](#voxy.speechtext.Risk)(line, word, reason[, readings, ...])     | A word a model may misread: where it is, why it is flagged, its known readings.                                |
| [`SpeechText`](#voxy.speechtext.SpeechText)(display, speech[, changes])        | The text to show (`display`), the text to speak (`speech`) and what changed.                                   |

### *class* voxy.speechtext.Change(line, original, replacement, reason)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One edit [`prepare_speech_text()`](#voxy.speechtext.prepare_speech_text) made (`line` counts from 1).

### voxy.speechtext.DFLT_SPACY_MODEL *= 'fr_core_news_sm'*

The spaCy model [`spacy_tagger()`](#voxy.speechtext.spacy_tagger) loads by default (French).

### voxy.speechtext.ELISIONS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)]]* *= {'fr': {"c'": 's', "d'": 'd', "j'": 'ʒ', "jusqu'": 'ʒysk', "l'": 'l', "lorsqu'": 'lɔʁsk', "m'": 'm', "n'": 'n', "puisqu'": 'pɥisk', "qu'": 'k', "quoiqu'": 'kwak', "s'": 's', "t'": 't'}}*

a phonemizer reads one left
standalone (`l'` split by ASR from `Est`) as a letter name (espeak: `l'` /ɛl/,
`d'` /de/, `j'` /ʒi/), a vowel that is not in the audio.

* **Type:**
  Elided clitics as said before a vowel, by language

### voxy.speechtext.FRENCH_READING_NAMES *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)]* *= {'ADJ': 'adjective', 'ADP': 'preposition', 'ADV': 'adverb', 'AUX': 'verb', 'CCONJ': 'conjunction', 'DET': 'det', 'INTJ': 'interjection', 'NOUN': 'noun', 'NUM': 'numeral', 'PRON': 'pronoun', 'PROPN': 'noun', 'SCONJ': 'conjunction', 'VERB': 'verb'}*

the names
of voxy’s French table (`voxy.pronounce.heteronym_readings`), of
`FRENCH_POS_HETERONYMS` and of the readings `voxy.lexique` derives.

* **Type:**
  French reading names by universal POS tag, the one place they are spelled

### voxy.speechtext.INVERSIONS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), ...]]* *= {'fr': ('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en')}*

Pronouns that follow a verb after a hyphen, by language (“Est-ce”, “a-t-il”, “lis-le”).
Before one of them only the verb reading of a heteronym fits.

### voxy.speechtext.LLM_RISK_PROMPT *= 'You help a text-to-speech system avoid misreadings. Below is a $language text, its lines numbered. List the words a speech model may misread: heteronyms (words with more than one pronunciation, such as French "est" as a verb or as a noun), names, abbreviations. For each, give the line, the word exactly as written, short names of its possible readings, and the reading this context needs.\\n\\nAnswer with a JSON list only, one object per word:\\n[{"line": 2, "word": "est", "readings": ["verb", "noun"], "expected": "verb", "why": "..."}]\\nUse "expected": null when the context does not decide. Answer [] if nothing is risky.\\n\\n$text\\n'*

The prompt [`llm_detector()`](#voxy.speechtext.llm_detector) sends; `$language` and `$text` are filled in.

### voxy.speechtext.NOUN_CLITICS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), ...]]* *= {'fr': ("l'", "d'")}*

those that can come
before its noun reading (“l’Est”, “vent d’est”). After the others (“c’est”, “s’est”,
“n’est”) only the verb fits, and flagging every “c’est” would swamp a French text.

* **Type:**
  Clitics after which a heteronym is still flagged, by language

### *class* voxy.speechtext.Risk(line, word, reason, readings=(), line_initial_capital=False, expected=None, clitic='', pronouns='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A word a model may misread: where it is, why it is flagged, its known readings.

#### clitic *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The clitic the word is elided onto, as written (“l’” of “l’Est”); `word` is “Est”.

#### expected *: [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)* *= None*

The reading the context picks (a name among `readings`), when a detector knows it.

#### pronouns *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The pronouns that follow it after a hyphen, as written (“-ce” of “Est-ce”).

### voxy.speechtext.SENTENCE_END *= re.compile('[.!?…][\\'\\\\"”’»)\\\\]]\*\\\\s\*$')*

the next line’s capital then starts a new one.

* **Type:**
  What closes a sentence

### *class* voxy.speechtext.SpeechText(display, speech, changes=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The text to show (`display`), the text to speak (`speech`) and what changed.

### voxy.speechtext.Tagger

`text -> (char offset, token, universal POS tag)` for every token.

* **Type:**
  A tagger

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]

### voxy.speechtext.VERB_READING *= 'verb'*

The reading a word has before a pronoun of [`INVERSIONS`](#voxy.speechtext.INVERSIONS).

### voxy.speechtext.elided_words(line, clitics)

`(word, clitic)` of each word of `line`, as written (clitic `""` when none).

```pycon
>>> elided_words("Il est à l’Est", ("l'",))
[('Il', ''), ('est', ''), ('à', ''), ('Est', 'l’')]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.speechtext.flag_risks(text, `*`, heteronyms=(), extra=(), clitics=(), pronouns=('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en'))

Words of `text` a model may misread, in text order.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text that will be spoken (run it through [`prepare_speech_text()`](#voxy.speechtext.prepare_speech_text)
    first to see what is left).
  * **heteronyms** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Words with more than one reading, as a collection or as
    `{word: readings}` (e.g. from Lexique). Matched case-insensitively.
  * **extra** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Risk`](#voxy.speechtext.Risk)]]]) – More detectors, each `text -> risks` (a part-of-speech rule, an LLM
    proposer). Their risks are merged in by line.
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Clitics a heteronym may be elided onto and still be flagged
    (e.g. [`NOUN_CLITICS`](#voxy.speechtext.NOUN_CLITICS)): “l’Est” is then the risk `Est` with
    `clitic="l'"`.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – What follows a verb after a hyphen ([`INVERSIONS`](#voxy.speechtext.INVERSIONS)): “Est-ce” is
    then the risk `Est` with `pronouns="-ce"` and the `expected` reading
    “verb”. Not flagged when the readings are given and none is named “verb” (two
    verbs told apart by lemma, such as “convient”), nor split when
    `heteronyms` lists the hyphenated word. French by default: pass `()` for
    a text in another language.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](#voxy.speechtext.Risk)]

```pycon
>>> [r] = flag_risks("Est-ce vous ?", heteronyms={"est": ("verb", "noun")})
>>> r.word, r.pronouns, r.expected
('Est', '-ce', 'verb')
```

A heteronym that is capitalised at a line start where no sentence begins is flagged
with `line_initial_capital=True`: that is where the capital trigger bites.

### voxy.speechtext.llm_detector(`*`, chat=None, language='French', prompt='You help a text-to-speech system avoid misreadings. Below is a $language text, its lines numbered. List the words a speech model may misread: heteronyms (words with more than one pronunciation, such as French "est" as a verb or as a noun), names, abbreviations. For each, give the line, the word exactly as written, short names of its possible readings, and the reading this context needs.\\n\\nAnswer with a JSON list only, one object per word:\\n[{"line": 2, "word": "est", "readings": ["verb", "noun"], "expected": "verb", "why": "..."}]\\nUse "expected": null when the context does not decide. Answer [] if nothing is risky.\\n\\n$text\\n', clitics=("l'", "d'", "j'", "m'", "t'", "s'", "n'", "c'", "qu'", "jusqu'", "lorsqu'", "puisqu'", "quoiqu'"), pronouns=('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en'))

A [`flag_risks()`](#voxy.speechtext.flag_risks) `extra` detector that asks a language model for risky words.

The model’s proposals are kept only when the word (or the run of words, such as a
full name, or the number in digits) is really on the line it names,
and an `expected` reading only when it is one of the proposed `readings`; a
reply that is not a JSON list proposes nothing.

Use it beside a heteronym table and [`pos_detector()`](#voxy.speechtext.pos_detector), not instead of them: on one
chapter of French prose (35 heteronyms) those two flagged all 35 together, and this
one 20 and 5 with two models (thorwhalen/voxy#20). What it adds is mostly names.

* **Parameters:**
  * **chat** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `prompt -> reply text`; default `aix.chat` (`pip install 'voxy[aix]'`,
    keys and model from aix’s own config). Each call costs a model request.
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text’s language, named in the prompt.
  * **prompt** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – A `string.Template` with `$language` and `$text` (numbered lines).
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The clitics a word is elided onto in `language` (as `pos_detector`); a proposal for
    “l’Est” (or for “Est”, when the line only has it elided) carries the
    `clitic`, as [`flag_risks()`](#voxy.speechtext.flag_risks) gives it.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Likewise, the pronouns of `language` that follow a verb after a hyphen.
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](#voxy.speechtext.Risk)]]

```pycon
>>> fake = lambda prompt: '[{"line": 1, "word": "est", "readings": ["verb", "noun"], "expected": "verb"}]'
>>> [(r.line, r.word, r.expected) for r in llm_detector(chat=fake)("Il est parti")]
[(1, 'est', 'verb')]
```

### voxy.speechtext.pos_detector(rules={'affections': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'affluent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'as': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'content': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'convergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'couvent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'coïncident': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'divergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'est': {'ADJ': 'noun', 'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'excellent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'exceptions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'expédient': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'ferment': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'fier': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'influent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'insolent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'intentions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'inventions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'lis': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'mentions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'négligent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'options': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'parent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'portions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'président': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'relations': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'résident': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'sens': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'somnolent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'talent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'tous': {'DET': 'det', 'PRON': 'pronoun'}, 'urgent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'violent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'vis': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'éditions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'émergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'équivalent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'évident': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}}, `*`, tagger=None, clitics=("l'", "d'", "j'", "m'", "t'", "s'", "n'", "c'", "qu'", "jusqu'", "lorsqu'", "puisqu'", "quoiqu'"), pronouns=('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en'))

A [`flag_risks()`](#voxy.speechtext.flag_risks) `extra` detector: heteronyms whose part of speech picks the reading.

Run it on the *speech* text ([`prepare_speech_text()`](#voxy.speechtext.prepare_speech_text)): a stray verse-initial
capital fools the tagger the same way it fools the speech model.

* **Parameters:**
  * **rules** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – `{word: {UPOS tag: reading name}}`, words matched case-insensitively
    (default `FRENCH_POS_HETERONYMS`).
  * **tagger** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> (offset, token, UPOS)`; default [`spacy_tagger()`](#voxy.speechtext.spacy_tagger)
    (French), loaded on first use.
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Elision clitics (straight apostrophe, lowercase): a risk right after
    one of them (“l’” then “Est”) gets it as its `clitic`; an opening quote
    does not count.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – As for [`flag_risks()`](#voxy.speechtext.flag_risks): before one of them (“Est” of “Est-ce”) the
    verb reading is expected, whatever the tag (French by default, as `rules`).
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](#voxy.speechtext.Risk)]]

```pycon
>>> fake = lambda text: [(0, "Il", "PRON"), (3, "est", "AUX"), (7, "parti", "VERB")]
>>> [(r.word, r.expected) for r in pos_detector(tagger=fake)("Il est parti")]
[('est', 'verb')]
>>> fake = lambda text: [(0, "à", "ADP"), (2, "l'", "DET"), (4, "Est", "PROPN")]
>>> [(r.clitic, r.word, r.expected) for r in pos_detector(tagger=fake)("à l'Est")]
[("l'", 'Est', 'noun')]
>>> fake = lambda text: [(0, "'", "PUNCT"), (1, "est", "AUX")]  # a quote, not a clitic
>>> [(r.clitic, r.word) for r in pos_detector(tagger=fake)("'est")]
[('', 'est')]
```

### voxy.speechtext.prepare_speech_text(text, `*`, lowercase_verse_initial=True, keep=(), respellings=None, aliases=None, transforms=())

Display text in, speech text out, with a record of every change.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text as a reader sees it (lines may be verse lines).
  * **lowercase_verse_initial** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Lowercase a line-initial capital that does not start
    a sentence (the first line of a paragraph, or a line after one ending in
    `. ! ? …`, keeps its capital).
  * **keep** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Words whose capital is deliberate and stays (compared exactly). Words
    also capitalised elsewhere in a line are kept automatically.
  * **respellings** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Word -> same-sound spelling, whole words, case-insensitive (e.g.
    a language’s ambiguous forms written unambiguously).
  * **aliases** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Proper name -> pronounceable spelling, whole words, case-insensitive.
  * **transforms** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Extra `text -> text` steps applied last, over the whole text.
* **Return type:**
  [`SpeechText`](#voxy.speechtext.SpeechText)
* **Returns:**
  A [`SpeechText`](#voxy.speechtext.SpeechText).

### voxy.speechtext.spacy_tagger(model='fr_core_news_sm')

A [`Tagger`](#voxy.speechtext.Tagger) over a spaCy pipeline, loaded on first use.

Needs `pip install 'voxy[pos]'` and the model itself
(`python -m spacy download fr_core_news_sm`).

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]

### voxy.speechtext.split_clitic(word, clitics)

`(clitic, rest)` of `word` when it starts with one of `clitics` (written
with a straight apostrophe, lowercase), else `("", word)`.

```pycon
>>> split_clitic("L’Est", ("l'",)), split_clitic("c'est", ("l'",))
(('L’', 'Est'), ('', "c'est"))
>>> split_clitic("l'", ("l'",))  # a clitic alone is a word
('', "l'")
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.speechtext.split_pronouns(word, pronouns, `*`, whole=())

`(rest, tail)` of `word` when it ends with one or more of `pronouns`
(written with their hyphen, lowercase), else `(word, "")`. A word of `whole`
(casefolded: those a readings table lists as they are) is never split.

```pycon
>>> fr = INVERSIONS["fr"]
>>> [split_pronouns(w, fr) for w in ("Est-ce", "a-t-il", "dis-le-moi")]
[('Est', '-ce'), ('a', '-t-il'), ('dis', '-le-moi')]
>>> [split_pronouns(w, fr)[1] for w in ("là-bas", "Plus-que-parfait", "est")]
['', '', '']
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]
