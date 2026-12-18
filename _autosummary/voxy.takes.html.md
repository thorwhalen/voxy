# voxy.takes

Takes: spoken clips kept for good, so a text said once in a voice is never paid for twice.

A *segment* is one text in one voice: the text, the backend, the voice, the model and
the synthesis settings. Its key is a hash of those, so the same line (“Round 2 of 5”,
“Breathe out on the swing”) reached from any document resolves to the same segment
and reuses its audio. A segment holds one or more *takes* (renders of it), each with
its metadata: backend, voice, model, settings, when it was made, its duration and its
character count (what a paid backend bills). A segment can pin the take renders use;
otherwise a chooser picks one (default: the latest).

Unlike [`voxy.speech_cache`](voxy.speech_cache.html.md#module-voxy.speech_cache) (one take per request, a disposable cache under
`~/.cache`), takes are kept data: they live under the data root
(`$VOXY_DATA_DIR/takes`, default `~/.local/share/voxy/takes`), in any
`MutableMapping` from relative path to bytes. The layout is flat keys, so the same
keys work on S3 or any other byte store:

```default
{key}/segment.json             text, backend, voice, model, settings, take ids, pin
{key}/{take_id}.json           one take's metadata (written after its audio)
{key}/{take_id}.{format}       the take's audio
```

```pycon
>>> import tempfile
>>> from voxy.base import Speech
>>> takes = Takes(rootdir=tempfile.mkdtemp())
>>> calls = []
>>> def fake_tts(text, voice, **kw):
...     calls.append(text)
...     return Speech(text.encode(), format="mp3", backend="fake", voice=voice)
>>> a = takes.speak("Round one", backend="fake", voice="v", synthesize=fake_tts)
>>> b = takes.speak("Round one", backend="fake", voice="v", synthesize=fake_tts)
>>> a == b, len(calls), a.characters
(True, 1, 9)
>>> takes.audio(a)
b'Round one'
```

### Module Attributes

| [`KEY_VERSION`](#voxy.takes.KEY_VERSION)   | Bump when the meaning of a key changes, so old segments stop matching.   |
|----------------------------------------------------------------|--------------------------------------------------------------------------|
| [`KEY_HEX_CHARS`](#voxy.takes.KEY_HEX_CHARS) | no collision in any real library).                                       |

### Functions

| [`first`](#voxy.takes.first)(takes)                                 | The oldest take.                                                                   |
|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`latest`](#voxy.takes.latest)(takes)                                | The most recent take (the default chooser).                                        |
| [`segment_key`](#voxy.takes.segment_key)(text, \*, backend, voice[, ...]) | The segment's key: a hash of everything that reaches the audio.                    |
| [`takes_store`](#voxy.takes.takes_store)(\*[, rootdir])                   | The default byte store: `takes/` under the voxy data root (folders made on write). |

### Classes

| [`Take`](#voxy.takes.Take)(key, take_id, text, backend, voice, model)   | One render of a segment (metadata only; the audio is `Takes.audio(take)`).   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`Takes`](#voxy.takes.Takes)([store, rootdir, choose, clock, ...])       | Segments and their takes over a byte store.                                  |

### voxy.takes.KEY_HEX_CHARS *= 20*

no collision in any real library).

* **Type:**
  Hex characters kept of the segment hash (80 bits

### voxy.takes.KEY_VERSION *= 1*

Bump when the meaning of a key changes, so old segments stop matching.

### *class* voxy.takes.Take(key, take_id, text, backend, voice, model, settings=dict(), format='mp3', created='', duration=None, characters=0, sample_rate=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One render of a segment (metadata only; the audio is `Takes.audio(take)`).

### *class* voxy.takes.Takes(store=None, \*, rootdir=None, choose=<function latest>, clock=<function \_utc_now>, synthesize=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Segments and their takes over a byte store.

* **Parameters:**
  * **store** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `MutableMapping` from relative path to bytes (default
    [`takes_store()`](#voxy.takes.takes_store), a folder under the data root).
  * **rootdir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Data root for the default store (tests pass a temporary folder).
  * **choose** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Take`](#voxy.takes.Take)]], [`Take`](#voxy.takes.Take)]) – Picks the take to use among a segment’s takes when none is pinned
    (default [`latest()`](#voxy.takes.latest)).
  * **clock** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[], [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]) – `() -> datetime`, for the `created` stamp.
  * **synthesize** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Speech`](voxy.base.html.md#voxy.base.Speech)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, voice, **options) -> Speech` used by [`speak()`](#voxy.takes.Takes.speak)
    when the call gives none (default voxy’s `text_to_speech`).

#### add(speech, `*`, text, backend, voice, model=None, settings=None, duration=None)

Keep `speech` as a new take of its segment (made if new); return it.

* **Return type:**
  [`Take`](#voxy.takes.Take)

#### chosen(key)

The take renders use: the pinned one, else `choose(takes)`; None if none.

* **Return type:**
  [`Take`](#voxy.takes.Take) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *static* key(text, `*`, backend, voice, model=None, settings=None)

The segment’s key: a hash of everything that reaches the audio.

Whitespace runs in `text` count as one space, so reflowed text still matches.

```pycon
>>> k = segment_key("Go", backend="elevenlabs", voice="v1", model="m")
>>> k == segment_key(" Go ", backend="elevenlabs", voice="v1", model="m"), len(k)
(True, 20)
>>> k == segment_key("Go", backend="elevenlabs", voice="v2", model="m")
False
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### missing(texts, `*`, backend, voice, model=None, settings=None)

The texts with no take yet: what [`speak()`](#voxy.takes.Takes.speak) would render (and bill).

```pycon
>>> import tempfile
>>> Takes(rootdir=tempfile.mkdtemp()).missing(["a", "bb"], backend="x", voice="v")
['a', 'bb']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### pin(key, take_id)

Make renders use `take_id` for this segment (None: back to `choose`).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### segment(key)

The segment record: text, backend, voice, model, settings, takes, pinned.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### speak(text, `*`, backend, voice, model=None, settings=None, synthesize=None, new_take=False)

The segment’s chosen take, rendering (and keeping) one only if it has none.

`new_take=True` renders another take even if some exist. `synthesize`
is `(text, voice, **options) -> Speech`, default the store’s own
(voxy’s [`text_to_speech()`](voxy.facade.html.md#voxy.facade.text_to_speech)), called with `backend`,
`model` and `settings`; it is the only thing here that can spend money.

* **Return type:**
  [`Take`](#voxy.takes.Take)

#### speech(take)

The take as a [`Speech`](voxy.base.html.md#voxy.base.Speech) (`cached=True`: no spend).

* **Return type:**
  [`Speech`](voxy.base.html.md#voxy.base.Speech)

#### takes(key)

The segment’s takes, oldest first (empty if the segment is unknown).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Take`](#voxy.takes.Take)]

### voxy.takes.first(takes)

The oldest take.

* **Return type:**
  [`Take`](#voxy.takes.Take)

### voxy.takes.latest(takes)

The most recent take (the default chooser).

* **Return type:**
  [`Take`](#voxy.takes.Take)

### voxy.takes.segment_key(text, `*`, backend, voice, model=None, settings=None)

The segment’s key: a hash of everything that reaches the audio.

Whitespace runs in `text` count as one space, so reflowed text still matches.

```pycon
>>> k = segment_key("Go", backend="elevenlabs", voice="v1", model="m")
>>> k == segment_key(" Go ", backend="elevenlabs", voice="v1", model="m"), len(k)
(True, 20)
>>> k == segment_key("Go", backend="elevenlabs", voice="v2", model="m")
False
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.takes.takes_store(`*`, rootdir=None)

The default byte store: `takes/` under the voxy data root (folders made on write).

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)
