# voxy.library

A persistent voice library: clone a voice once, then use it by name.

A voice record (one per person, in `voxy.stores.voices_store`) holds what voxy
knows about a voice, plus one saved profile per backend:

> {“name”: “ada”, “aliases”: […], “consent”: “…”,
> : “profiles”: {“elevenlabs”: {“segment”: “<voice_id>”, “model_type”: “elevenlabs”, …}}}

Only profiles whose `segment` is plain data (an id, as for ElevenLabs) can be
saved; a local model’s in-memory segment (CSM) cannot.

```pycon
>>> import tempfile
>>> from voxy.base import VoiceProfile
>>> voices = voices_store(rootdir=tempfile.mkdtemp())
>>> _ = save_voice("ada", VoiceProfile("v1", 999, "elevenlabs", 24000), voices=voices,
...                aliases=["Ada"])
>>> load_voice("ada", voices=voices).segment
'v1'
>>> voices["ada"]["aliases"]
['Ada']
```

### Functions

| [`add_character`](#voxy.library.add_character)(name, \*, voice, backend[, ...])    | Save a character: a backend's stock `voice` plus the acting `direction` that makes it someone, so `text_to_speech(text, voice=name)` applies both.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`clone_from_samples`](#voxy.library.clone_from_samples)(name, \*[, model, ...])        | Clone the voice `name` from its stored samples and save the profile.                                                                                 |
| [`design_from_description`](#voxy.library.design_from_description)(name, description, \*)    | Design a new voice from a text `description` and save it as `name`.                                                                                  |
| [`find_voice`](#voxy.library.find_voice)(name, \*[, voices])                    | The library key of the voice called `name` (case-insensitive, aliases too).                                                                          |
| [`load_voice`](#voxy.library.load_voice)(name, \*[, model_type, voices])        | The saved `model_type` profile of the voice called `name` (or an alias).                                                                             |
| [`profile_from_record`](#voxy.library.profile_from_record)(record[, model_type, prefer]) | The record's saved `model_type` profile.                                                                                                             |
| [`profile_to_dict`](#voxy.library.profile_to_dict)(profile)                          | A JSON-ready dict of `profile`; refuses segments that aren't plain data.                                                                             |
| [`save_voice`](#voxy.library.save_voice)(name, profile, \*[, voices])           | Save `profile` under `name` (merged into any existing record) and return the record.                                                                 |

### voxy.library.add_character(name, `*`, voice, backend, direction=None, model=None, options=None, voices=None, \*\*record_fields)

Save a character: a backend’s stock `voice` plus the acting `direction` that
makes it someone, so `text_to_speech(text, voice=name)` applies both.

For an instruction model (OpenAI’s `gpt-4o-mini-tts`, Seed Speech) the direction
is most of the character: accent, era, temperament. It is the call’s standing
`instruction` (a call’s own `instruction=` replaces it); `model` is the
backend’s model id to speak with and `options` any other synthesis options, both
under the call’s own. Name a model that takes an instruction (on aix,
`gpt-4o-mini-tts`): on one that takes none the direction is dropped, with a
warning, and it is not sent at all with `directions="keep"` or `"strip"`. Saved
as the record’s `backend` profile, like any voice, so aliases and the other
record fields work as for [`save_voice()`](#voxy.library.save_voice); a name already used by a voice that
is not a character is refused.

```pycon
>>> import tempfile
>>> voices = voices_store(rootdir=tempfile.mkdtemp())
>>> _ = add_character("sarah-bernhardt", voice="shimmer", backend="aix",
...     direction="Light French accent, theatrical, Paris 1882.",
...     model="gpt-4o-mini-tts", voices=voices)
>>> p = load_voice("sarah-bernhardt", model_type="aix", voices=voices)
>>> p.segment, p.metadata["direction"][:19], p.metadata["options"]
('shimmer', 'Light French accent', {'model_id': 'gpt-4o-mini-tts'})
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.library.clone_from_samples(name, `*`, model=None, model_type='elevenlabs', samples=None, voices=None, record_fields=None, overwrite=False, display_name=None, \*\*clone_kwargs)

Clone the voice `name` from its stored samples and save the profile.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Voice name: the key in the samples and voices stores.
  * **model** ([`SpeechModel`](voxy.base.html.md#voxy.base.SpeechModel) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A speech model; defaults to `create_speech_model(model_type)`.
  * **model_type** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend used when `model` is not given.
  * **samples** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `filename -> bytes`; defaults to `samples_store(name)`. Only
    its top-level audio files are uploaded.
  * **voices** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice records store; defaults to `voices_store()`.
  * **record_fields** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Extra fields for the voice record (aliases, consent…).
  * **overwrite** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace an existing profile of this backend for `name`
    (otherwise refused before anything is uploaded).
  * **display_name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The voice’s name in the backend (default `name`).
  * **\*\*clone_kwargs** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Passed to `model.clone_voice` (e.g. `labels=`,
    `remove_background_noise=`).
* **Return type:**
  [`VoiceProfile`](voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.design_from_description(name, description, `*`, preview=None, model=None, model_type='elevenlabs', voices=None, record_fields=None, overwrite=False, \*\*design_kwargs)

Design a new voice from a text `description` and save it as `name`.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Library name for the voice.
  * **description** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What it sounds like (age, accent, tone, pace, character).
  * **preview** – The chosen preview (or its id) from the model’s
    `design_voice_previews`; if omitted, the first generated one.
  * **model** ([`SpeechModel`](voxy.base.html.md#voxy.base.SpeechModel) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A speech model that can design voices (default: `model_type`’s).
  * **record_fields** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Extra fields for the voice record (aliases…).
  * **overwrite** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace an existing profile of this backend for `name`
    (otherwise refused before any paid call).
  * **\*\*design_kwargs** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Passed to `model.design_voice` (`labels=`, `seed=`…).
* **Return type:**
  [`VoiceProfile`](voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.find_voice(name, `*`, voices=None)

The library key of the voice called `name` (case-insensitive, aliases too).

```pycon
>>> lib = {"ada": {"aliases": ["Ada", "Addie"]}, "grace": {"aliases": ["Gracie"]}}
>>> find_voice("addie", voices=lib), find_voice("Grace", voices=lib), find_voice("x", voices=lib)
('ada', 'grace', None)
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.library.load_voice(name, `*`, model_type='elevenlabs', voices=None)

The saved `model_type` profile of the voice called `name` (or an alias).

`model_type=None` takes the voice’s first saved profile.

* **Return type:**
  [`VoiceProfile`](voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.profile_from_record(record, model_type=None, `*`, prefer=None)

The record’s saved `model_type` profile.

With `model_type=None`: the `prefer` profile if the record has one, else
the record’s `default_backend`, else its first.

* **Return type:**
  [`VoiceProfile`](voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.profile_to_dict(profile)

A JSON-ready dict of `profile`; refuses segments that aren’t plain data.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.library.save_voice(name, profile, `*`, voices=None, \*\*record_fields)

Save `profile` under `name` (merged into any existing record) and return the record.

`record_fields` (e.g. `aliases=`, `description=`, `consent=`) are set on
the record itself. Aliases must not already name another voice.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
