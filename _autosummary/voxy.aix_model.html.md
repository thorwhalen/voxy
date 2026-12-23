# voxy.aix_model

Speech through aix (LiteLLM): OpenAI’s TTS voices and the other providers LiteLLM routes.

The provider is picked by the `model` string (e.g. `"gpt-4o-mini-tts"`,
`"tts-1-hd"`); keys and defaults come from aix’s own config. aix is imported
lazily (`pip install 'voxy[aix]'`).

```pycon
>>> AixSpeechModel(tts=lambda text, **kw: None).name
'aix'
```

### Module Attributes

| [`OPENAI_TTS_VOICES`](#voxy.aix_model.OPENAI_TTS_VOICES)   | OpenAI's built-in TTS voices (which ones a model accepts depends on the model).   |
|----------------------------------------------------------------------|-----------------------------------------------------------------------------------|

### Classes

| [`AixSpeechModel`](#voxy.aix_model.AixSpeechModel)(\*[, model, response_format, tts])   | aix/LiteLLM text-to-speech as a voxy backend.   |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------|

### *class* voxy.aix_model.AixSpeechModel(`*`, model=None, response_format='mp3', tts=None)

Bases: [`SpeechModel`](voxy.base.html.md#voxy.base.SpeechModel)

aix/LiteLLM text-to-speech as a voxy backend.

* **Parameters:**
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – TTS model (None: aix’s configured default).
  * **response_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ‘mp3’, ‘opus’, ‘aac’, ‘flac’, ‘wav’…
  * **tts** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, **kw) -> GeneratedAudio` (tests inject a fake).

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

#### default_cache_settings *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)* *= {'format': 'mp3'}*

The `cache_settings` of a model made with no arguments. Speech made with them keeps
the key it had before the settings were part of it.

#### list_voices()

OpenAI’s built-in voices (other LiteLLM providers have their own).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](voxy.base.html.md#voxy.base.VoiceInfo)]

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'aix'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

Speech from aix; extra kwargs (`speed=`, `api_key=`…) go to aix.

`model_id=` (or `model=`) picks the TTS model for this call, so the facade
can name it the way it does for every backend (`model="gpt-4o-mini-tts"`).

* **Return type:**
  [`Speech`](voxy.base.html.md#voxy.base.Speech)

### voxy.aix_model.OPENAI_TTS_VOICES *= ('alloy', 'ash', 'ballad', 'coral', 'echo', 'fable', 'nova', 'onyx', 'sage', 'shimmer', 'verse')*

OpenAI’s built-in TTS voices (which ones a model accepts depends on the model).
