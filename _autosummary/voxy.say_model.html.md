# voxy.say_model

Local speech with the macOS `say` command: free, offline, no API key, no deps.

Good for previews and drafts before spending credits on a cloud voice. Voices are
the system’s (`say -v '?'`): e.g. “Samantha”, “Daniel”, “Karen”.

```pycon
>>> SaySpeechModel(run=lambda *a, **k: None).dflt_voice
'Samantha'
```

### Functions

| [`parse_say_voices`](#voxy.say_model.parse_say_voices)(listing)   | Parse `say -v '?'` output.   |
|------------------------------------------------------------------------------|------------------------------|

### Classes

| [`SaySpeechModel`](#voxy.say_model.SaySpeechModel)(\*[, voice, sample_rate, run])   | macOS `say` as a voxy backend.   |
|--------------------------------------------------------------------------------------------------|----------------------------------|

### *class* voxy.say_model.SaySpeechModel(`*`, voice='Samantha', sample_rate=22050, run=None)

Bases: [`SpeechModel`](voxy.base.html.md#voxy.base.SpeechModel)

macOS `say` as a voxy backend.

* **Parameters:**
  * **voice** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Default system voice.
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Output WAV sample rate.
  * **run** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `subprocess.run`-like callable (tests inject a fake).

#### cache_settings(text, \*\*synth_kwargs)

The settings of this model that reach the audio of `text`, for the key of the
speech cache ([`voxy.speech_cache`](voxy.speech_cache.html.md#module-voxy.speech_cache)).

`model_id`, `model` and `quality` are in the key already, and so are
`synth_kwargs`: leave out a setting they override. Name a setting as the
`Speech` field that records it, where there is one (`format`,
`sample_rate`). A subclass with a setting of its own adds it here, and its usual
value to `default_cache_settings`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### default_cache_settings *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)* *= {'sample_rate': 22050}*

The `cache_settings` of a model made with no arguments. Speech made with them keeps
the key it had before the settings were part of it.

#### list_voices()

The voices this backend offers.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](voxy.base.html.md#voxy.base.VoiceInfo)]

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'say'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

WAV speech from `say` (`voice`: a system voice name or profile).

* **Return type:**
  [`Speech`](voxy.base.html.md#voxy.base.Speech)

### voxy.say_model.parse_say_voices(listing)

Parse `say -v '?'` output.

```pycon
>>> [v.name for v in parse_say_voices("Albert              en_US    # Hello!\n"
...                                     "Eddy (English (US)) en_US    # Hi!\n")]
['Albert', 'Eddy (English (US))']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](voxy.base.html.md#voxy.base.VoiceInfo)]
