> built 2026-12-28 09:48 UTC from 00267b8 (main) · voxy 0.0.107. Details: build_info.json

# index.html.md

# voxy

Facade for voice generation: speech synthesis in any voice, on any service, plus cloning and designing voices.

```bash
pip install voxy
```

Extras, added as `pip install 'voxy[extra]'`:

- `elevenlabs`, `aix`, `fal`: those services.
- `local`: the local CSM model and the tensor helpers (`cleanup_audio`, `generate_speech`). torch is not installed by default.
- `transcription`: Whisper transcription.
- `pos`: the part-of-speech heteronym detector (`voxy.speechtext.pos_detector`); also run `python -m spacy download fr_core_news_sm`.
- The LLM proposer (`voxy.speechtext.llm_detector`) uses `aix` unless you pass `chat=`.

The local backends that run in their own environments (kokoro, f5tts, …) need none of these.

```python
import voxy

voxy.text_to_speech("Hello!", voice="ada").save(
    "hi.mp3"
)  # a named voice from the library
voxy.text_to_speech(
    "A quick draft.", voice="Daniel", backend="say"
)  # free local voice (macOS)
voxy.list_voices()  # our named voices
voxy.list_voices("elevenlabs")  # a service's voices
```

Backends: `elevenlabs` (cloning, voice design, TTS), `say` (macOS, offline), `aix` (OpenAI voices and other LiteLLM providers), `fal` (fal.ai models via falaw), `kokoro` (local stock voices, CPU, no key; see below), `voicestudio` (local text-described voices, `voxy[voicestudio]`), `csm` (local Sesame CSM-1B). Register more with `voxy.register_speech_model(name, factory)`. Singing (`voxy.sing`, `voxy.convert_singing`): `soulx` (SoulX-Singer, local), see below.

Command line: `python -m voxy voices [--backend X]` and `python -m voxy speak "text" --voice ada -o out.mp3`.

## Designing a voice from a description

```python
model = voxy.get_speech_model("elevenlabs")
line = (
    "Once upon a time, in a village at the edge of a very old forest, there lived a "
    "baker who could hear the bread singing as it rose."
)  # 100-1000 characters
previews = model.design_voice_previews("a warm, slow, elderly storyteller", text=line)
for i, p in enumerate(previews):
    p.save(f"preview_{i}.mp3")  # listen, then pick one
voxy.design_from_description(
    "storyteller", "a warm, slow, elderly storyteller", preview=previews[1]
)
```

Change the voice of a recording (speech to speech, ElevenLabs): the words, timing and intonation stay the recording’s, the voice becomes the target’s. A correction can be spoken by anyone and come out in the narrator’s voice:

```python
voxy.speech_to_speech("my_take.wav", voice="ada").save("ada_take.mp3")
```

## Delivery directions: `[dryly]`, `[beat]`, on any backend

Mark delivery inline in eleven_v3’s bracket notation. voxy renders it for the engine that speaks: an inline-tags model (`eleven_v3`, `eleven_v4`) performs the tags; an instruction model (fal’s Seed Speech, OpenAI’s `gpt-4o-mini-tts`) gets the text cut where the direction changes, each part with a natural-language instruction; any other model gets the words only. Pause tags (`[beat]`, `[pause]`) become real silence wherever the model would not perform them.

```python
voxy.text_to_speech(
    "[dryly] We all believe in agility. [beat] [wryly] But we disagree on how.",
    "tim_en",
    backend="fal",
    model_id="fal-ai/bytedance/seed-speech/tts/v2",
    cache=True,  # repeats are free: content-addressed, `speech.cached` says so
    language="en",  # pinned in the engine's own option, so a take cannot flip language
    validate=voxy.speaking_rate_check,  # a take of noise or breath is re-asked, never cached
)
voxy.dialect_for(
    "fal", "fal-ai/bytedance/seed-speech/tts/v2"
)  # instruction:voice_instruction
```

Say the language once with `language=`: voxy sends it in each engine’s own option and spelling (Seed Speech `language`, ElevenLabs flash/turbo v2.5 and v3 `language_code`, Qwen3-TTS `"English"`; `voxy.language_option` says which, `voxy.register_language_option` adds a model), passes it through unchanged to a model nobody registered, drops it with a `LanguageIgnoredWarning` on a model known to take none (OpenAI, older ElevenLabs models), and gives a `LanguageUnsetWarning` when you leave it unset on a model that guesses the language per request.

## Takes: a paid line is rendered once, then reused

`cache=` keeps one result per request in `~/.cache`. When the audio is worth keeping (a paid voice, lines that recur across documents), keep it as *takes* instead: each segment (text, backend, voice, model, settings) is rendered once, can hold several takes with their metadata (created, duration, characters billed), and a render uses the pinned take or, by default, the latest. The store is any `MutableMapping` of bytes (default `~/.local/share/voxy/takes/`; the same keys work on S3).

```python
takes = voxy.Takes()
args = dict(
    backend="elevenlabs", voice="EXAVITQu4vr4xnSDxMaL", model="eleven_multilingual_v2"
)
takes.missing(["Round 1 of 5", "Swing"], **args)  # what would be billed
take = takes.speak("Round 1 of 5", **args)  # renders once; later calls reuse it
takes.speak("Round 1 of 5", new_take=True, **args)  # another take, now the default
takes.pin(take.key, take.take_id)  # or keep using the first one
```

## Characters: a stock voice plus an acting direction

On an instruction model the direction is most of a character (accent, era, temperament). Save it once with the voice and the model, then use the character by name like any library voice; a call’s own `instruction=` or options win:

```python
voxy.add_character(
    "sarah-bernhardt",
    voice="shimmer",
    backend="aix",
    model="gpt-4o-mini-tts",
    direction="Light French accent, theatrical, Paris 1882.",
)
voxy.text_to_speech("My dear, the stage is life.", "sarah-bernhardt", cache=True)
```

`model=` also takes a backend’s model id as a string (`text_to_speech(text, "nova", backend="aix", model="gpt-4o-mini-tts")`), sent as `model_id`.

## Pauses: SSML breaks, on any backend

Write silences as standard SSML breaks in the text. voxy keeps a break the backend renders itself (ElevenLabs’ v2 models, up to 3 s) and, for any other one, speaks the parts separately and joins them with exactly that much silence (as WAV; or, when you ask for a compressed `output_format` such as `mp3_44100_128`, in that format through ffmpeg, which is how to get 44.1 kHz on ElevenLabs tiers below Pro). `eleven_v3` and `eleven_v4` render no SSML, so every break is cut there:

```python
model = voxy.ElevenLabsSpeechModel(
    model_id="eleven_v4"
)  # joins at pcm_24000 (44.1 kHz PCM needs Pro)
voxy.text_to_speech(
    '[calmly] Breathe in.<break time="4s"/> And out, slowly.<break time="6s"/>',
    "my-voice-id",
    model=model,
).save("breath.wav")
```

`time` takes `s` or `ms`; `<break strength="strong"/>` works too. `voxy.parse_sections(text)` gives the text as `Section(text, pause_s, mark)`, cut at every break and at every `<mark name="..."/>`: what a player that waits at a mark for the listener would read. Why SSML and not a custom tag, and the limits per engine: `misc/docs/research/ssml-pauses-and-hold-points.md`.

## Weights from your own copy

The local backends download their weights from the Hugging Face Hub on first use. To serve them from a copy you keep in S3 instead (weights get withdrawn, unpinned models change), install `voxy[s3]` and add a `[voxy.models]` entry to `~/.config/appdata/stores.toml`: the `voxy.weights` docstring has the fields. What a backend needs is then downloaded from your bucket when it is missing, checked by sha256. If the copy can’t be read, voxy warns and the Hub serves as usual. [`docs/model-weights.md`](docs/model-weights.md) lists each backend’s weights, their source, size and licence.

## Features

- Voice cloning from audio samples
- High-quality speech synthesis
- Flexible input formats (file paths, bytes, streams, tensors)
- Audio cleanup utilities
- Automatic audio transcription (using Whisper)
- Plugin architecture for different speech models

## Installation

### Prerequisites

- Python 3.10+
- PyTorch and TorchAudio
- CUDA-compatible GPU (recommended)
- FFmpeg for audio processing

### Install at least one model

#### Example: the CSM Model

The intention is to make `voxy` into a plugin-enabled facade, where you can chose your own engine (for voice cloning, voice synthesis, etc.). But for now, we just support, what seems to be the best open-source model out there (at the time of writing this): [Sesame AI Lab’s](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice) CSM model. It’s just that, well, they did an amazing job at the model, but a terrible one (so far) for the python interface – which is what inspired me to develop `voxy` in the first place.

Follow the instructions in the [CSM repository](https://github.com/SesameAILabs/csm) to install the CSM model and its dependencies.

Try [the csm spaces](https://huggingface.co/spaces/sesame/csm-1b) where you can try various functionalities of csm.

## Quick Start

### Basic Usage

```python
from voxy import create_speech_model

# Create a speech model
model = create_speech_model(model_type="csm")

# Generate speech with default voice
audio = model.generate_speech(
    text="Hello, this is a test of the CSM speech model.", output_path="output.wav"
)
```

### Voice Cloning

```python
from voxy import create_speech_model

# Create a speech model
model = create_speech_model(model_type="csm")

# Clone a voice from an audio file
voice_profile = model.clone_voice(
    audio_input="sample_voice.wav",
    transcript="This is a sample of my voice for cloning purposes.",
)

# Generate speech with the cloned voice
audio = model.generate_speech(
    text="This is my cloned voice speaking. Isn't it amazing?",
    voice_profile=voice_profile,
    output_path="cloned_voice.wav",
)
```

### Automatic Transcription

```python
from voxy import create_speech_model

# Create a speech model
model = create_speech_model(model_type="csm")

# Clone a voice with automatic transcription
voice_profile = model.clone_voice(
    audio_input="sample_voice.wav",
    # No transcript provided, will use automatic transcription
)

# Generate speech with the cloned voice
audio = model.generate_speech(
    text="This voice was cloned using automatic transcription.",
    voice_profile=voice_profile,
    output_path="auto_transcribed_voice.wav",
)
```

### Flexible Input Formats

The module supports various input formats:

```python
# From file path
voice_profile1 = model.clone_voice(
    audio_input="sample_voice.wav", transcript="Text transcript."
)

# From bytes
with open("sample_voice.wav", "rb") as f:
    audio_bytes = f.read()
voice_profile2 = model.clone_voice(
    audio_input=audio_bytes, transcript="Text transcript."
)

# From file object
with open("sample_voice.wav", "rb") as f:
    voice_profile3 = model.clone_voice(audio_input=f, transcript="Text transcript.")

# From tensor
import torch
import torchaudio

audio_tensor, sample_rate = torchaudio.load("sample_voice.wav")
voice_profile4 = model.clone_voice(
    audio_input=audio_tensor, transcript="Text transcript."
)
```

### ElevenLabs backend

Install with `pip install 'voxy[elevenlabs]'` and set `ELEVEN_API_KEY` or `ELEVENLABS_API_KEY` (checked in that order), or pass `api_key=`.

```python
from voxy import create_speech_model

model = create_speech_model("elevenlabs")

# Instant voice clone: one sample or several (paths, bytes, file-likes, tensors), at most 25 files.
# ElevenLabs recommends 1-2 minutes of clean single-speaker audio in total (at most ~3).
profile = model.clone_voice(["clip1.wav", "clip2.m4a"], name="my-voice")
print(profile.segment)  # the ElevenLabs voice_id

audio = model.generate_speech(
    "Hello from my cloned voice.", profile, output_path="hello.wav"
)

# Later sessions: rebuild the profile from the id, no re-upload.
profile = model.voice_profile("<voice_id>")
```

`generate_speech` returns a tensor for `pcm_*`/`wav_*` output formats (default `pcm_24000`); `synthesize_bytes` returns the raw payload in any format (e.g. `mp3_44100_128`). `delete_voice` removes a clone from the account. ElevenLabs requires that you have the right, and the voice owner’s consent, to clone a voice.

Live tests are opt-in: `VOXY_LIVE_ELEVENLABS=1` runs a short synthesis; adding `VOXY_LIVE_ELEVENLABS_SAMPLE=<audio you may clone>` also clones, speaks and deletes.

### A local stock voice (no service, no clip, no torch)

`kokoro` speaks in one of 54 stock voices (`af_heart`, `am_michael`, `bf_emma`, …) with Kokoro-82M (Apache-2.0) through kokoro-onnx, faster than realtime on a CPU. It runs in its own small environment, which `python -m voxy setup kokoro` builds (or the first call does); the model files (about 354 MB) are fetched from the Hugging Face hub on first use into `$VOXY_DATA_DIR/models/hf`, like every other local backend’s weights. Listing its voices needs neither. A voice’s first letter is its language (`a` American, `b` British, `f` French, `e` Spanish, `i` Italian, `p` Portuguese, `h` Hindi, `j` Japanese, `z` Chinese). It runs on Linux and macOS (an environment built with the older kokoro-onnx pins failed on macOS, thorwhalen/voxy#61; delete `$VOXY_DATA_DIR/envs/kokoro` and run `python -m voxy setup kokoro` if you still see that), with no cloud key.

```python
voxy.text_to_speech("Hello.", "bf_emma", backend="kokoro", speed=1.1).save("hi.wav")
voxy.list_voices("kokoro")
```

### Separating the voice from music

`voxy.separate.separate("song.mp3")` returns `{"vocals": wav_bytes, "rest": wav_bytes}`: Demucs (`htdemucs_ft` by default, MIT) in its own environment, built on first use (or `python -m voxy setup demucs`), weights under `$VOXY_DATA_DIR/models/demucs`. Use it before cloning, transcribing or editing a voice recorded over music. `rest` is the input minus the voice, so the two add back up to it. Both are 16-bit stereo WAV at 44.1 kHz whatever the input (`sample_rate=` to change the rate); loud input is scaled down, both stems by the same factor, rather than clipped. The whole file is held in memory, and it takes about 24 s per minute of audio on CPU.

### Correcting words in a recording

`voxy.replace_words` replaces a spoken phrase with a new one in the speaker’s voice: it finds the phrase in the recording’s ASR words, renders the new phrase (TTS in `voice=` by default, or any `render=`), cuts at the quietest moment near each end, matches the loudness of the speech it replaces (pauses excluded), crossfades, and checks that the new words are heard there and the old ones are gone. Pass `voice=` (the speaker’s voice) or `render=`.

```python
fixed = voxy.replace_words("narration.wav", "Anna Jones", "Anna Smith", voice="ada")
fixed.passed, fixed.checks  # True, [{'check': 'heard', 'passed': True, ...}]
fixed.save("narration-fixed.wav")
```

Replace the whole phrase around a word (first name and surname), not the word alone: the neighbouring sounds anticipate it. `old` is the phrase as ASR heard it.

### Word times for a known text, in a recording of any length

`voxy.align.force_align` places each word of a known text in a stretch of audio under 30 s. `voxy.align.align_long` does it for a whole recording (an episode, an audiobook chapter): a rough speech-recognition pass finds anchor words, the recording is cut between them in real pauses, and each stretch is aligned exactly. Every word comes back with `start`, `end`, `score` and `reliable` (False for a stretch that scored low or could not be cut short enough, rather than a guess). On a synthetic 60-minute reading, 9,437 of 9,438 words started within 0.3 s of the reference.

```python
from voxy.align import align_long

words = align_long("episode.wav", open("transcript.txt").read(), language="en")
[(w["word"], w["start"]) for w in words if w["reliable"]][:3]
```

### Local voice cloning (no service, CPU works)

Five local models clone a voice from one clean clip and its transcript: `voxcpm` (VoxCPM2), `qwen3tts` (Qwen3-TTS), `chatterbox`, `f5tts` (F5-TTS) and `xtts` (XTTS-v2). Each runs in its own Python environment, built on first use with [uv](https://docs.astral.sh/uv/) under `$VOXY_DATA_DIR/envs/` (weights under `$VOXY_DATA_DIR/models/`), so their clashing torch/transformers pins never touch yours. Requirements: `uv` and `ffmpeg` on the PATH.

```python
import voxy
from voxy.local_clone import reference_profile

model = voxy.create_speech_model("voxcpm")  # or qwen3tts, chatterbox, f5tts, xtts
voice = reference_profile("ref.wav", "Exactly what the clip says.")
model.synthesize(chapter_text, voice, cfg_value=2.0).save("chapter1.wav")
model.close()  # free the model's memory
```

Long text is split into paragraphs and sentence-packed chunks, each spoken separately and joined with controlled pauses (`gap_ms=`, `paragraph_gap_ms=`). Model parameters are keyword arguments of `synthesize` (see `voxy.local_clone.local_backends()[name].params`); model options (a variant, a fine-tuned checkpoint) are keyword arguments of `create_speech_model`. Threads are capped at `$VOXY_NUM_THREADS` (default 8). Licences differ: F5-TTS and XTTS-v2 weights are non-commercial (XTTS needs `accept_licence=True`); VoxCPM2, Qwen3-TTS and Chatterbox are Apache-2.0/MIT.

Languages: VoxCPM2 (30 languages), Qwen3-TTS (10, pass `language="French"` etc.), XTTS-v2 (17, `language="fr"`) and Chatterbox with `variant="multilingual"` (23, `language="fr"`) speak beyond English; Chatterbox’s `original` and `turbo` variants and the F5-TTS base model are English (F5 also Chinese).

**Which backend?** [docs/benchmarks.md](docs/benchmarks.md) compares the cloning backends on published benchmarks (French and English accuracy, voice likeness rated by people, arenas, licence, price, watermark), with tables, charts and a link to every source. The data is `voxy/data/benchmarks.json`; `python -m voxy benchmarks docs/benchmarks.md` regenerates the tables and charts after you edit it.

```python
model = voxy.create_speech_model("chatterbox", variant="multilingual")
speech = model.synthesize("Bonjour à tous.", voice, language="fr")
```

```bash
python -m voxy setup voxcpm qwen3tts      # build environments ahead of time
python -m voxy prep ada tape1.m4a tape2.mp3 --language en
python -m voxy prep ada interview.m4a --speaker dominant   # drop the interviewer's voice
python -m voxy diagnose spec.json --out renders/first-listen --publish
```

**Reference preparation** (`voxy.refprep.prepare_reference`): converts any recording to mono WAV, denoises (`denoise=` `afftdn`, `anlmdn`, or `deepfilternet`, which lowers real room noise far more but builds its own torch environment on first use) and normalises loudness (ffmpeg), transcribes locally with Whisper (scribed’s faster-whisper backend) with word timings, cuts clips of 3-12 s at sentence boundaries, and scores each clip (signal-to-noise, clipping, level, ASR confidence, speaking rate). With `speaker=voxy.speakers.speaker_filter()` (`--speaker`) it keeps one voice: ECAPA speaker embeddings (SpeechBrain, in its own environment) decide each transcribed turn as a whole against the target’s voice print (the recording’s dominant voice by default, or `speakers.voice_print(clean_recordings)`), and interviewer questions, interjections such as “Yes.” and untranscribed “uh-huh”s never end up inside a clip. Clips and `manifest.jsonl` go to the voice’s samples store, which a run only ever adds to: running again (more recordings, or the same file re-cut) writes under fresh keys and keeps every earlier clip, its bytes and its manifest entry, so saved reference profiles stay valid; the manifest records each source as soon as it is done, so a run that fails part-way loses only the failing source’s work, whose keys (a conditioned file, maybe some clips) no entry names. `refprep.forget(samples, source, run=None, dry_run=False)` removes a source’s clips (`dry_run=True` lists what it would delete), and `refprep.orphans(samples)` lists clip and conditioned keys no manifest entry claims (a crashed run’s, a zero-clip source’s), which `refprep.forget_orphans(samples, dry_run=False)` deletes (it is a dry run by default); those two are the only functions that delete samples. A source is identified by its real path in the case the filesystem stores it, so `Talk.wav` and `talk.wav` typed for one file on macOS or Windows are one source. `best_references(manifest)` picks reference clips and `voxy.finetune.export_dataset` writes training sets (LJSpeech or F5-TTS layout), both from each source’s latest run (`refprep.latest_runs`; `latest_only=False` for every run).

**Diagnosis pages** (`voxy.diagnosis`): render one text through a grid of models and parameters, then build one page with a player per variant, its parameters, generation time and real-time factor. Each variant has a stable ID (e.g. `VX-7KQ2`) derived from its configuration, not the text, so listeners can say “use VX-7KQ2” across pages and chapters; each listener can rate and annotate variants and copy their notes. A spec:

```json
{"title": "First listen", "text_file": "excerpt.txt", "voice": "ada", "n_references": 1,
 "grid": [{"backend": "voxcpm", "params": {"cfg_value": [1.5, 2.0, 2.5]}},
          {"backend": "chatterbox", "params": {"exaggeration": [0.3, 0.6]}}]}
```

Cards are titled with readable names (the backend, then the settings that vary, e.g. “Chatterbox 0.3”). For a page you share with other listeners, optional spec keys help: `references` (named clips, e.g. a raw and a denoised one, each with a `label`), `appendix` (reference name → a note: those variants go in a collapsed section at the end), `imported` (clips rendered elsewhere, such as a cloud service, with their `backend`, `label` and `audio_file`), `backend_notes`, `noindex`, and `notes_sink` + `page_url`, which save every rating, note, name and clip play as they happen to an [annoquest](https://github.com/i2mint/annoquest) server (`{"kind": "annoquest", "url": "/api/annoquest", "request": "<id>"}`). The page says so, and `annoquest-request.json` is written next to it for registering on that server; add `?reader=<name>` to the link you send each listener to tell them apart.

### Singing: a score with lyrics, or a sung take re-voiced

`voxy.sing` sings a melody (MIDI, MusicXML, a music21 stream, or `voxy.score.Note`s) with lyrics in a voice; `voxy.convert_singing` re-voices a sung take, keeping its melody, words and timing. The backend is `soulx` ([SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer), Soul AI Lab, code and weights Apache-2.0), in its own environment like the local cloners: `python -m voxy setup soulx`, or built on first use (Python 3.11, torch 2.2; needs `uv` and `git`). SoulX-Singer is not pip-installable, so voxy fetches its repository at a pinned commit into `$VOXY_DATA_DIR/models/soulx/source/`; the weights (two 2.8 GB checkpoints plus RMVPE) come from the Hugging Face Hub at pinned revisions; `openai/whisper-base` (loaded by upstream for conversion) and g2p_en’s NLTK data are fetched unpinned, at their latest versions, on first use. Reading scores needs `'voxy[singing]'` ([audiate](https://github.com/thorwhalen/audiate), with music21 for MusicXML).

```python
import voxy

# lyrics: one token per note; "can-dle" spreads a word over two notes, "-" holds it one more
voxy.sing("melody.mid", "Light a can-dle in the win-dow").save("sung.wav")
voxy.sing("song.musicxml", transpose=-2).save(
    "song.wav"
)  # the score's own lyrics, 2 semitones down
voxy.sing(
    "arrangement.mid", track=2
)  # a MIDI file with several lines: say which one sings

# a voice: a sung clip and the score it sings, timed as in the clip
voice = voxy.singing_voice("phrase-take.wav", "phrase.mid", "la la la la la la la la")
voxy.sing("melody.mid", "Light a can-dle in the win-dow", voice=voice, seed=0)
voxy.convert_singing("take.wav", voice=voice).save("take-revoiced.wav")
```

**Making a voice.** Synthesis copies the timbre of a sung clip and aligns that clip with its notes and phonemes, so a voice is a clip plus its score. The simplest way to get both: record the voice singing a short phrase written beforehand (a MIDI or MusicXML file with its lyrics, sung in time, 5 to 30 s, no accompaniment), and pass the recording with that score. Conversion needs only the clip. Without `voice=`, a synthetic voice is used (`voxy.synthetic_singing_voice("high" | "low")`: a formant synthesiser singing “la”, which belongs to no one); words sung in it are less clear than with a real voice. A voice is plain data, so `voxy.save_voice(name, voice, consent="...")` keeps it in the library and `voice=name` finds it again.

**Scores.** voxy reads a score’s sung line with [audiate](https://github.com/thorwhalen/audiate)’s `sung_line` (MIDI, karaoke `.kar`, MusicXML and anything music21 parses), whose module docstring states the rules: which line of a MIDI file is sung (drums aside), which part, voice and verse of a MusicXML score, repeats, melismas, how lyric syllables join into words. When a score leaves a choice open (several candidate lines, a chord, a lyric on no note), reading it raises and names the choices: `track=` and `channel=` (1 to 16) pick a MIDI line, `part=`, `score_voice=` (audiate’s `voice=`; in voxy `voice=` is the singer) and `verse=` a MusicXML part, voice and verse, and `chords="top"` or `"bottom"` sings one note of a chord; `voxy.sing`, `voxy.singing_voice` and `voxy.score.read_score` all take them. For audiate’s other options, read the line yourself and sing the notes: `voxy.sing(audiate.sung_line(path, on_stray_lyric="skip"))`. Lyrics given to `sing` replace the score’s own, which are then not read. Each sung note gets a word; an elision (two words on one note, `me‿and`) sings both on it; a sung note the score gives no word, after a rest, sings “la”.

**Options.** `transpose=` is semitones (0, the default for `sing`: as written) or `"fit_voice"` (into the voice’s register, the default for `convert_singing`). Model parameters are keyword arguments: `n_steps=32` (16 is twice as fast but blurs words), `cfg=3.0`, `seed=`, `peak=0.95` (output above it is scaled down), `fade_s=0.02` (fade-out and fade-in where segments meet, not an overlap: a song is sung in segments of at most 30 s, cut at rests where possible). `"fit_voice"` is computed once for the whole song (median note of the voice’s clip minus median note of the score). English lyrics only for now (upstream also sings Mandarin and Cantonese). On Apple Silicon it runs on MPS with the vocoder on the CPU (torch 2.2’s MPS backend fails on its complex multiply): about 1.4x real time on an M1 Max once loaded (a first call, which loads the model, took 48 s for 6 s of singing, and conversion 35 s) and up to 6 GB of memory per model; on the CPU alone about 8x real time. A model stays loaded (about 6 GB) until `voxy.close_singing_models()` or the end of the process; switching between `sing` and `convert_singing` swaps one model for the other rather than holding both.

**Consent.** SoulX-Singer’s usage disclaimer (not a licence term) forbids impersonating anyone without authorisation and making deceptive audio, and asks to respect intellectual property, privacy and consent. Clone only your own voice, a consenting singer’s, or a synthetic one. Each singing backend records its restrictions in `voxy.singing_backends()[name].consent`.

### Heteronyms: what to send, and checking what was said

Speech models misread words with two pronunciations (French *est* as the verb /ɛ/ or the noun /ɛst/, *plus*, *tous*, *fils*, the  *-ent* verbs), and a verse line’s capital makes it worse. An ASR check never sees it: Whisper writes “est” either way. Prepare the text, then audit the audio:

```python
from voxy.speechtext import prepare_speech_text
from voxy.pronounce import audit

text = prepare_speech_text(
    verse, keep={"Vous"}
).speech  # verse capitals lowercased, deliberate ones kept
# ... render `text` to take.wav with any backend ...
findings = audit(
    text, "take.wav", expected={"est": "verb"}
)  # voxy's French heteronym table by default
misread = [f for f in findings if f.ok is False]  # re-render these
```

voxy ships a short hand-made French table (`heteronym_readings("fr")`). For more, derive one from your copy of [Lexique](http://www.lexique.org) (voxy ships no Lexique data): `voxy.lexique.cached_lexique_heteronyms("Lexique383.tsv", min_frequency=1)` (derived once, then kept in voxy’s cache) returns the spellings Lexique gives more than one pronunciation, in the same `{word: {reading: IPA}}` shape, readings named by part of speech (or by lemma when two share one) and pronunciations that differ only by Lexique’s open/closed vowels or schwa folded into `name~variant`. Merge it under the hand-made table, `{**derived, **heteronym_readings("fr")}`: Lexique keeps one pronunciation per spelling, part of speech and lemma, and no liaison or variant readings, so *tous*, *os*, *six*, *dix*, *christ*, *lacs* and *fait* are not in it.

`audit` finds each flagged word in the render and scores its readings, written in IPA, as the whole phrase around it (neighbours written out by a bundled espeak-ng) with a wav2vec2 phoneme recogniser; both run in their own environment, built on first use. Expected readings come from `expected` (a mapping, or a function of each risk) or from a detector such as `voxy.speechtext.pos_detector()`. A heteronym elided onto a clitic that can precede its noun reading (French *l’Est*, *vent d’est*) is flagged and checked too; name it in the mapping by its clitic (`{"est": "verb", "l'est": "noun"}`), since `"est"` alone does not cover it. A heteronym before a pronoun it is hyphenated to (French *Est-ce*, *as-tu*) is flagged with the verb as its expected reading, with no detector needed; the mapping key `"est-ce"` overrides it. A mapping is checked whole up front: a key that is not a word of the readings table (a typo), or a reading that word does not have, raises a `ValueError` before any ASR, and `audit_verifier` raises it when built, before the first render; a detector’s proposal naming no reading is dropped with a warning. While rendering, `render_verified` scores the same way and re-renders a line whose word came out wrong; its one `verify=` seam, `(text, audio, line) -> findings`, defaults to `audit` on the line, occurrence by occurrence, elided forms included; pass `verify=audit_verifier(lines, readings=..., expected=..., detectors=...)` for `audit`’s own options. The older `checks=` (`checks_by_line`, `verify_words`) is a legacy adapter that matches words by spelling. `audit` takes `scoring=` (`"phrase"`, `"spot"` or `"crop"`), and all three take a `scorer=` (a name or a scorer from `phrase_scorer`/`spot_scorer`/`crop_scorer`, each carrying the margin it is calibrated for); cropping the word at its ASR times credits a neighbour’s /s/ or /t/ to the longer reading, so keep the default.

### Who said what: recognising enrolled voices in a meeting

```bash
python -m voxy who-said-what meeting.m4a --transcript meeting.json -o meeting.speakers.json
python -m voxy enrol <acquaint-id> meeting.m4a --turns meeting.speakers.json --cluster "Speaker A"
```

Needs `pip install 'voxy[who]'` (scribed’s local diarization and acquaint). scribed diarizes the recording (locally, pyannote); voxy makes one ECAPA voice print per diarized cluster and names the clusters that match an enrolled print (cosine similarity, `--threshold`, default 0.5); the others stay `Speaker A`, `Speaker B`… In Python: `voxy.voiceprints.who_said_what(audio, transcript=...)`, or `scribed.who_said_what(audio, identify=voxy.voiceprints.identifier())`. `enrol --cluster` takes a cluster id or a label of the who-said-what JSON (all the clusters with that label).

Voice prints live in `voiceprints/{person}.json` under the data root, keyed by the person’s [acquaint](https://github.com/addaix/acquaint) id, and each new meeting refines a print (a seconds-weighted mean over its sources, one per recording and cluster; enrolling the same recording again replaces its contribution, even renamed or diarized anew). Person ids are acquaint’s lower-case slugs. Only a print with a consent record, or the current owner’s own, is used to identify. A voice print that identifies someone is biometric data (GDPR Art. 4(14), Art. 9), so `enrol` is free only for the owner (acquaint’s operator, checked again at every enrolment) and refused for anyone else without `--consent "<who agreed, to what, when, how>"`. `python -m voxy forget <id>` erases a print. Identifying is processing too: `who-said-what` makes a print of every voice in the recording (in memory, never stored) to compare with the enrolled ones, so running it on other people’s recordings needs a lawful basis and notice to them, outside purely personal use. It writes nothing about a voice that matches no one beyond its letter (`--keep-best` adds the nearest enrolled person, for debugging). Naming a speaker in one transcript (`--labels "Speaker B=Ada"`) stores nothing.

### The voice library: clone once, reuse by name

voxy keeps voice data in stores (`MutableMapping`s) under `$VOXY_DATA_DIR` (default `~/.local/share/voxy`): `voices/{name}.json` records (with each backend’s saved profile, e.g. the ElevenLabs `voice_id`), `samples/{name}/` (audio a clone is made from), `sources/{name}/` (raw media). Every library function takes its stores as arguments (`voices=`, `samples=`), so any `MutableMapping` (another folder, S3) can stand in.

```python
from voxy import samples_store, clone_from_samples, load_voice, create_speech_model

samples = samples_store("ada")
samples["clip1.wav"] = open("clip1.wav", "rb").read()
clone_from_samples("ada")  # uploads the samples, saves the profile

model = create_speech_model("elevenlabs")
model.generate_speech("Hi!", load_voice("ada"), output_path="hi.wav")
```

## Configuration

You can configure the default device by setting the `DFLT_VOXY_DEVICE` environment variable:

```bash
# Use CUDA
export DFLT_VOXY_DEVICE=cuda

# Use CPU
export DFLT_VOXY_DEVICE=cpu

# Use MPS (Apple Silicon)
export DFLT_VOXY_DEVICE=mps
```

## Advanced Usage

### Audio Cleanup

The module includes an audio cleanup function that normalizes volume and removes silence:

```python
from voxy import cleanup_audio
import torchaudio

# Load audio
audio, sample_rate = torchaudio.load("noisy_audio.wav")

# Clean up audio
cleaned_audio = cleanup_audio(
    audio=audio,
    sample_rate=sample_rate,
    normalize=True,
    remove_silence=True,
    silence_threshold=0.02,
    min_silence_duration=0.2,
)

# Save cleaned audio
torchaudio.save("cleaned_audio.wav", cleaned_audio, sample_rate)
```

### Disabling Audio Cleanup

You can disable audio cleanup when cloning a voice:

```python
voice_profile = model.clone_voice(
    audio_input="sample_voice.wav",
    transcript="This is a sample of my voice.",
    cleanup_audio_fn=None,  # Disable audio cleanup
)
```

### Custom Audio Cleanup

You can also provide your own audio cleanup function:

```python
def my_custom_cleanup(audio, sample_rate, **kwargs):
    # Custom cleanup logic
    return processed_audio

voice_profile = model.
```


# api.html.md

# API reference

| [`voxy`](_autosummary/voxy.html.md#module-voxy)   | Facade for voice generation: speech synthesis in any voice, cloning and designing voices, and singing (`sing`, `convert_singing`).   |
|---------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|


# _autosummary/voxy.html.md

# voxy

Facade for voice generation: speech synthesis in any voice, cloning and designing voices,
and singing (`sing`, `convert_singing`).

```pycon
>>> import voxy
>>> {'elevenlabs', 'say', 'aix', 'fal', 'voicestudio', 'csm'} <= set(voxy.speech_model_factories)
True
```

### Modules

| [`aix_model`](_autosummary/voxy.aix_model.html.md#module-voxy.aix_model)                 | Speech through aix (LiteLLM): OpenAI's TTS voices and the other providers LiteLLM routes.                                                          |
|--------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| [`align`](_autosummary/voxy.align.html.md#module-voxy.align)                         | Where each word of a known text is in a recording, to the character: forced alignment.                                                             |
| [`base`](_autosummary/voxy.base.html.md#module-voxy.base)                           | Voxy: A flexible speech synthesis and voice cloning module.                                                                                        |
| [`benchmarks`](_autosummary/voxy.benchmarks.html.md#module-voxy.benchmarks)               | Published benchmarks of the cloning backends, kept as data, rendered as tables and charts.                                                         |
| [`diagnosis`](_autosummary/voxy.diagnosis.html.md#module-voxy.diagnosis)                 | Diagnosis pages: render one text through a grid of (model x parameters), listen side by side.                                                      |
| [`direction`](_autosummary/voxy.direction.html.md#module-voxy.direction)                 | Delivery directions: one way to write *how* a line is said, rendered for whatever voice says it.                                                   |
| [`elevenlabs_model`](_autosummary/voxy.elevenlabs_model.html.md#module-voxy.elevenlabs_model)   | ElevenLabs backend for voxy: instant voice cloning and synthesis through the API.                                                                  |
| [`envs`](_autosummary/voxy.envs.html.md#module-voxy.envs)                           | Isolated Python environments for backends whose dependencies clash with yours.                                                                     |
| [`facade`](_autosummary/voxy.facade.html.md#module-voxy.facade)                       | Voice generation in one call, whatever the service behind it.                                                                                      |
| [`fal_model`](_autosummary/voxy.fal_model.html.md#module-voxy.fal_model)                 | Speech through fal.ai, via falaw: many hosted TTS models, chosen by quality tier.                                                                  |
| [`finetune`](_autosummary/voxy.finetune.html.md#module-voxy.finetune)                   | Fine-tuning datasets from prepared clips: one export per training recipe.                                                                          |
| [`formant_singer`](_autosummary/voxy.formant_singer.html.md#module-voxy.formant_singer)       | A formant synthesiser that sings "la" on a list of notes: voices that belong to no one.                                                            |
| [`kokoro_model`](_autosummary/voxy.kokoro_model.html.md#module-voxy.kokoro_model)           | Kokoro: a neutral local voice that needs no reference clip, no key and no GPU.                                                                     |
| [`language`](_autosummary/voxy.language.html.md#module-voxy.language)                   | Say the language once, and have each engine get it in its own option.                                                                              |
| [`lexique`](_autosummary/voxy.lexique.html.md#module-voxy.lexique)                     | French heteronyms derived from Lexique, to merge under voxy's hand-made table.                                                                     |
| [`library`](_autosummary/voxy.library.html.md#module-voxy.library)                     | A persistent voice library: clone a voice once, then use it by name.                                                                               |
| [`local_clone`](_autosummary/voxy.local_clone.html.md#module-voxy.local_clone)             | Local voice cloning: speak any text in a voice learned from a short reference clip.                                                                |
| [`pauses`](_autosummary/voxy.pauses.html.md#module-voxy.pauses)                       | Pauses in text to speak: SSML breaks, honoured on every backend.                                                                                   |
| [`plan`](_autosummary/voxy.plan.html.md#module-voxy.plan)                           | The requests one model needs for a directed text: the text and options of each, and the silence to splice after it, without synthesizing anything. |
| [`pronounce`](_autosummary/voxy.pronounce.html.md#module-voxy.pronounce)                 | Checking, in the audio, which reading of a flagged word a render used.                                                                             |
| [`refprep`](_autosummary/voxy.refprep.html.md#module-voxy.refprep)                     | Prepare a speaker's recordings for cloning and fine-tuning: clean, cut, transcribe, score.                                                         |
| [`say_model`](_autosummary/voxy.say_model.html.md#module-voxy.say_model)                 | Local speech with the macOS `say` command: free, offline, no API key, no deps.                                                                     |
| [`score`](_autosummary/voxy.score.html.md#module-voxy.score)                         | Scores for singing: the notes of a melody (pitch, timing, word) in the form voxy's singing backends take, read from MIDI, MusicXML or plain code.  |
| [`script`](_autosummary/voxy.script.html.md#module-voxy.script)                       | Render a cast script: text segments, each read by its own voice, one audio file per section.                                                       |
| [`separate`](_autosummary/voxy.separate.html.md#module-voxy.separate)                   | Split a recording into the voice and the rest (music, noise) before using the voice.                                                               |
| [`singing`](_autosummary/voxy.singing.html.md#module-voxy.singing)                     | Singing: sing a score with lyrics in a voice (SVS), or re-voice a sung take (SVC).                                                                 |
| [`soulx`](_autosummary/voxy.soulx.html.md#module-voxy.soulx)                         | SoulX-Singer (Soul AI Lab, 2026; code and weights Apache-2.0): zero-shot singing voice synthesis and conversion, as the `soulx` singing backend.   |
| [`speakers`](_autosummary/voxy.speakers.html.md#module-voxy.speakers)                   | Keep one speaker: find their voice in a recording and mark everyone else's words.                                                                  |
| [`speech_cache`](_autosummary/voxy.speech_cache.html.md#module-voxy.speech_cache)           | A content-addressed cache of synthesized speech, so re-rendering unchanged text is free.                                                           |
| [`speechtext`](_autosummary/voxy.speechtext.html.md#module-voxy.speechtext)               | Display text vs speech text, and spotting words a model may misread.                                                                               |
| [`splice`](_autosummary/voxy.splice.html.md#module-voxy.splice)                       | Correct words in a recording, in the speaker's voice: find, render, splice, check.                                                                 |
| [`stores`](_autosummary/voxy.stores.html.md#module-voxy.stores)                       | Where voxy keeps its data: voice records and audio, as `MutableMapping` stores.                                                                    |
| [`takes`](_autosummary/voxy.takes.html.md#module-voxy.takes)                         | Takes: spoken clips kept for good, so a text said once in a voice is never paid for twice.                                                         |
| [`textsplit`](_autosummary/voxy.textsplit.html.md#module-voxy.textsplit)                 | Split long text (a chapter) into chunks a speech model can say in one breath.                                                                      |
| [`voiceprints`](_autosummary/voxy.voiceprints.html.md#module-voxy.voiceprints)             | Voice prints of known people, keyed by their acquaint id, behind a consent gate.                                                                   |
| [`voicestudio_model`](_autosummary/voxy.voicestudio_model.html.md#module-voxy.voicestudio_model) | Local description-prompted speech through VoiceStudio (Parler-TTS and friends).                                                                    |
| [`wavutil`](_autosummary/voxy.wavutil.html.md#module-voxy.wavutil)                     | Mono PCM WAV in and out as float arrays, plus the few edits narration needs.                                                                       |
| [`weights`](_autosummary/voxy.weights.html.md#module-voxy.weights)                     | Where the local backends' model weights come from: the Hugging Face Hub, or your own copy.                                                         |
| [`worker`](_autosummary/voxy.worker.html.md#module-voxy.worker)                       | Talk to a model running in another Python environment, as if it were local.                                                                        |
| [`workers`](_autosummary/voxy.workers.html.md#module-voxy.workers)                     | Backend adapters run by `voxy.worker` inside each backend's own environment.                                                                       |


# _autosummary/voxy.aix_model.html.md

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

| [`OPENAI_TTS_VOICES`](_autosummary/voxy.aix_model.html.md#voxy.aix_model.OPENAI_TTS_VOICES)   | OpenAI's built-in TTS voices (which ones a model accepts depends on the model).   |
|----------------------------------------------------------------------|-----------------------------------------------------------------------------------|

### Classes

| [`AixSpeechModel`](_autosummary/voxy.aix_model.html.md#voxy.aix_model.AixSpeechModel)(\*[, model, response_format, tts])   | aix/LiteLLM text-to-speech as a voxy backend.   |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------|

### *class* voxy.aix_model.AixSpeechModel(`*`, model=None, response_format='mp3', tts=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

aix/LiteLLM text-to-speech as a voxy backend.

* **Parameters:**
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – TTS model (None: aix’s configured default).
  * **response_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ‘mp3’, ‘opus’, ‘aac’, ‘flac’, ‘wav’…
  * **tts** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, **kw) -> GeneratedAudio` (tests inject a fake).

#### cache_settings(text, \*\*synth_kwargs)

The settings of this model that reach the audio of `text`, for the key of the
speech cache ([`voxy.speech_cache`](_autosummary/voxy.speech_cache.html.md#module-voxy.speech_cache)).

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
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'aix'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

Speech from aix; extra kwargs (`speed=`, `api_key=`…) go to aix.

`model_id=` (or `model=`) picks the TTS model for this call, so the facade
can name it the way it does for every backend (`model="gpt-4o-mini-tts"`).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.aix_model.OPENAI_TTS_VOICES *= ('alloy', 'ash', 'ballad', 'coral', 'echo', 'fable', 'nova', 'onyx', 'sage', 'shimmer', 'verse')*

OpenAI’s built-in TTS voices (which ones a model accepts depends on the model).


# _autosummary/voxy.align.html.md

# voxy.align

Where each word of a known text is in a recording, to the character: forced alignment.

ASR gives word times for what it heard; when the text is known (a script, lyrics, the
words around a spot to edit), forced alignment places exactly those words, with each
character’s span. That is what a splice needs at a word’s onset, and what a check
needs when ASR heard a different word than the one spoken.

```pycon
>>> from voxy.align import force_align
>>> spans = force_align("line.wav", "Mon frère est parti")
>>> spans[2]["word"], spans[2]["start"], spans[2]["chars"][0]
```

The default aligner is torchaudio’s `MMS_FA` (multilingual, Latin letters; accents are
dropped for matching) in its own environment, built on first use (or `python -m voxy
setup align`). Its weights are non-commercial (see `workers/align_adapter.py`).
Align short stretches (a line, a word and its neighbours, under about 30 s): one pass
over a long recording drifts, sung audio most. For a whole recording (an episode),
`align_long` finds the stretches itself: a rough speech-recognition pass gives anchor
words, and each stretch between anchors is aligned exactly.

`run` is the seam: `(audio_path, words, *, start, end) -> [span or None, ...]`.

```pycon
>>> fake = lambda audio, words, **crop: [{"start": i, "end": i + 0.5, "score": 0.9, "chars": []}
...                                      for i, _ in enumerate(words)]
>>> [s["word"] for s in force_align(b"RIFF....", "Bonjour  le monde", run=fake)]
['Bonjour', 'le', 'monde']
```

### Module Attributes

| [`ALIGN_ENV`](_autosummary/voxy.align.html.md#voxy.align.ALIGN_ENV)              | torch and torchaudio bounded to releases that still ship `forced_align`.                                                                                                |
|-------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`Run`](_autosummary/voxy.align.html.md#voxy.align.Run)                    | `(audio_path, words, *, start, end) -> [span or None, ...]`                                                                                                             |
| [`DFLT_DECISIVE_MARGIN`](_autosummary/voxy.align.html.md#voxy.align.DFLT_DECISIVE_MARGIN)   | tight crops can favour a slightly shorter text by fractions of a point.                                                                                                 |
| [`DFLT_MAX_STRETCH_S`](_autosummary/voxy.align.html.md#voxy.align.DFLT_MAX_STRETCH_S)     | under its 30 s limit, with margin.                                                                                                                                      |
| [`DFLT_MIN_STRETCH_SCORE`](_autosummary/voxy.align.html.md#voxy.align.DFLT_MIN_STRETCH_SCORE) | A stretch whose mean word score is under this is reported as unreliable.                                                                                                |
| [`DFLT_MIN_CUT_GAP_S`](_autosummary/voxy.align.html.md#voxy.align.DFLT_MIN_CUT_GAP_S)     | A cut prefers a pause at least this long (s) between two anchored words, so a rough pass's timing error (Whisper's is a few tenths) cannot put the cut inside a word.   |
| [`DFLT_EDGE_S`](_autosummary/voxy.align.html.md#voxy.align.DFLT_EDGE_S)            | How far past its outer anchored words (s) a stretch reaches into a long pause, the recording's lead-in or its tail: a long music break or intro is not aligned against. |
| [`DFLT_CROP_PAD_S`](_autosummary/voxy.align.html.md#voxy.align.DFLT_CROP_PAD_S)        | Each stretch's crop reaches this far (s) past its bounds, for the same reason.                                                                                          |
| [`ALIGNER_MAX_S`](_autosummary/voxy.align.html.md#voxy.align.ALIGNER_MAX_S)          | a crop must stay under it.                                                                                                                                              |
| [`ALIGN_RATE`](_autosummary/voxy.align.html.md#voxy.align.ALIGN_RATE)             | The rate the recording is converted to once, before it is cut (the aligner's own).                                                                                      |
| [`Heard`](_autosummary/voxy.align.html.md#voxy.align.Heard)                  | timed words heard.                                                                                                                                                      |

### Functions

| [`align_long`](_autosummary/voxy.align.html.md#voxy.align.align_long)(audio, text, \*[, heard, run, ...])    | [`force_align()`](_autosummary/voxy.align.html.md#voxy.align.force_align) for a recording of any length (a whole episode).                                                                                                                                                                                                                          |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`close_alignment`](_autosummary/voxy.align.html.md#voxy.align.close_alignment)()                                 | Stop the aligner workers (free their memory).                                                                                                                                                                                                                                                                                            |
| [`force_align`](_autosummary/voxy.align.html.md#voxy.align.force_align)(audio, text, \*[, start, end, run])   | Each word of `text`, in order, with its `start`, `end` (s), `score` (mean character confidence) and `chars` (`char`, `start`, `end`, `score`).                                                                                                                                                                                           |
| [`plan_stretches`](_autosummary/voxy.align.html.md#voxy.align.plan_stretches)(n_words, anchor_times, ...[, ...]) | Cut `n_words` text words, `[0, duration)` s of audio, into stretches.                                                                                                                                                                                                                                                                    |
| [`which_said`](_autosummary/voxy.align.html.md#voxy.align.which_said)(audio, candidates, \*[, start, ...])   | The `candidates` (texts) ranked by how well the audio supports each, best first: `[{"text", "score", "margin", "decisive"}]`: `score` the aligner's log-likelihood (minus its CTC loss; `-inf` for a text too long for the crop), `margin` the lead over the next candidate, `decisive` whether that lead is at least `decisive_margin`. |
| [`worker_run`](_autosummary/voxy.align.html.md#voxy.align.worker_run)(\*[, model, threads, rootdir])         | The default `run`: the aligner adapter in its own environment.                                                                                                                                                                                                                                                                           |
| [`worker_score`](_autosummary/voxy.align.html.md#voxy.align.worker_score)(\*[, model, threads, rootdir])       | The default scorer for `which_said`: the aligner adapter's `score`.                                                                                                                                                                                                                                                                      |

### voxy.align.ALIGNER_MAX_S *= 30.0*

a crop must stay under it.

* **Type:**
  What the aligner refuses (s)

### voxy.align.ALIGN_ENV *= EnvSpec(name='align', requirements=('torch>=2.6,<2.12', 'torchaudio>=2.6,<2.12', 'soundfile', 'numpy'), python='3.11', torch_backend='cpu', env_vars={'TORCH_HOME': '{models}'})*

torch and torchaudio bounded to releases that still ship `forced_align`.

### voxy.align.ALIGN_RATE *= 16000*

The rate the recording is converted to once, before it is cut (the aligner’s own).

### voxy.align.DFLT_CROP_PAD_S *= 0.3*

Each stretch’s crop reaches this far (s) past its bounds, for the same reason.

### voxy.align.DFLT_DECISIVE_MARGIN *= 1.0*

tight crops can favour a slightly
shorter text by fractions of a point.

* **Type:**
  A lead (in log-likelihood) under this is a tie

### voxy.align.DFLT_EDGE_S *= 1.0*

How far past its outer anchored words (s) a stretch reaches into a long pause, the
recording’s lead-in or its tail: a long music break or intro is not aligned against.

### voxy.align.DFLT_MAX_STRETCH_S *= 25.0*

under its 30 s limit, with margin.

* **Type:**
  The longest stretch handed to the aligner (s)

### voxy.align.DFLT_MIN_CUT_GAP_S *= 0.25*

A cut prefers a pause at least this long (s) between two anchored words, so a rough
pass’s timing error (Whisper’s is a few tenths) cannot put the cut inside a word.

### voxy.align.DFLT_MIN_STRETCH_SCORE *= 0.5*

A stretch whose mean word score is under this is reported as unreliable.

### voxy.align.Heard

timed words heard.

* **Type:**
  `audio_path -> [{"text" (or "word"), "start", "end"}, ...]`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### voxy.align.Run

`(audio_path, words, *, start, end) -> [span or None, ...]`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[…], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[dict | None]]

### voxy.align.align_long(audio, text, `*`, heard=None, run=None, language=None, max_stretch_s=25.0, min_score=0.5, pad_s=0.3)

[`force_align()`](_autosummary/voxy.align.html.md#voxy.align.force_align) for a recording of any length (a whole episode).

1. A rough pass of speech recognition (`heard`: default voxy’s ASR) gives
   approximate times for the words it heard.
2. The known text is matched to those words as two sequences
   (`mixing.transcript.align_words`, as `voxy.pronounce` does); matched words
   are anchors, and the text between two anchors belongs to the audio between them.
3. The recording is cut between anchored words into stretches of at most
   `max_stretch_s` ([`plan_stretches()`](_autosummary/voxy.align.html.md#voxy.align.plan_stretches)), and each is aligned exactly with
   [`force_align()`](_autosummary/voxy.align.html.md#voxy.align.force_align), on a crop reaching `pad_s` past its bounds so a rough time
   > a few tenths off cannot clip a word. The recording is converted once to a 16 kHz
   > mono WAV (ffmpeg) and each crop is cut from it, so an hour is not decoded once
   > per stretch.

Each word comes back as [`force_align()`](_autosummary/voxy.align.html.md#voxy.align.force_align) gives it (`word`, `start`, `end`,
`score`, `chars`), on the recording’s clock, plus `stretch` (its index) and
`reliable`: False when its stretch’s mean score is under `min_score`, or when no
cut could keep the stretch short enough (its times are then None: reported, not
guessed).

```pycon
>>> heard = lambda path: [{"text": w, "start": 2.0 * i, "end": 2.0 * i + 1}
...                       for i, w in enumerate("one two three four".split())]
>>> fake = lambda audio, words, *, start, end: [
...     {"start": i, "end": i + 0.5, "score": 0.9, "chars": []}
...     for i, _ in enumerate(words)]
>>> import io, wave
>>> buf = io.BytesIO()
>>> with wave.open(buf, "wb") as w:
...     w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(bytes(2 * 16000 * 8))
>>> out = align_long(buf.getvalue(), "One two, three four.", heard=heard, run=fake, max_stretch_s=4)
>>> [(w["word"], w["stretch"], w["reliable"]) for w in out]
[('One', 0, True), ('two,', 0, True), ('three', 1, True), ('four.', 2, True)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.align.close_alignment()

Stop the aligner workers (free their memory).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.align.force_align(audio, text, `*`, start=None, end=None, run=None)

Each word of `text`, in order, with its `start`, `end` (s), `score` (mean
character confidence) and `chars` (`char`, `start`, `end`, `score`).

* **Parameters:**
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – A WAV (or any format soundfile reads) path, or WAV bytes.
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The words spoken, as a string (split on whitespace) or a list.
  * **start** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The stretch of `audio` (s) the words are in (default: all of
    it); times stay on the recording’s clock.
  * **end** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The stretch of `audio` (s) the words are in (default: all of
    it); times stay on the recording’s clock.
  * **run** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(audio_path, words, *, start, end) -> [span or None, ...]`; default
    `worker_run()`.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

A word with no letter the aligner knows (a number, a symbol) is placed as one
“any sound” token. Low scores (under about 0.5) mean the text is not what is said
there. Audio over 30 s is refused by the default aligner: align in stretches. A
run that returns None for a word gives `start`/`end` None.

### voxy.align.plan_stretches(n_words, anchor_times, duration, `*`, max_stretch_s=25.0, min_gap_s=0.25, edge_s=1.0, transparent=frozenset({}))

Cut `n_words` text words, `[0, duration)` s of audio, into stretches.

`anchor_times` maps a text word’s index to the `(start, end)` heard for it. A
cut falls only between two anchored text words with nothing between them but
`transparent` words (punctuation no recogniser hears), so every word between two
cuts is known to be in that stretch of audio. A stretch ends `edge_s` after its
last anchored word and the next starts `edge_s` before its first, or both meet
in the middle of a short pause; likewise the first stretch starts `edge_s` before
an anchored first word and the last ends `edge_s` after an anchored last word, so
an intro, an outro or a long break is not part of any stretch. Greedy: each stretch
reaches the farthest cut within `max_stretch_s` in a pause of at least
`min_gap_s` (else the widest pause in reach). A stretch no cut can keep that short
is marked `too_long` (the default aligner refuses it), never cut on a guess.

```pycon
>>> times = {0: (0.0, 0.4), 1: (0.5, 0.9), 2: (10.0, 10.4), 3: (10.5, 10.9), 4: (20.0, 20.4)}
>>> [(s["words"], s["start"], s["end"]) for s in plan_stretches(5, times, 21.0, max_stretch_s=12)]
[((0, 4), 0.0, 11.9), ((4, 5), 19.0, 21.0)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.align.which_said(audio, candidates, `*`, start=None, end=None, run=None, decisive_margin=1.0)

The `candidates` (texts) ranked by how well the audio supports each, best first:
`[{"text", "score", "margin", "decisive"}]`: `score` the aligner’s
log-likelihood (minus its CTC loss; `-inf` for a text too long for the crop),
`margin` the lead over the next candidate, `decisive` whether that lead is at
least `decisive_margin`.

A forced choice, so it cannot hallucinate as transcribing a short crop can: use it
to check an edit (“witch” or the old word?) on a crop around it (`start`/`end`,
s). Cut the crop at silences and include the neighbouring words: a crop that ends
inside a word, or holds one word alone, favours shorter texts by small margins,
which `decisive` flags. Candidates are spelled in letters (numbers spelled out).

```pycon
>>> fake = lambda audio, texts, start=None, end=None: [-5.0, -2.0]
>>> [(c["text"], c["margin"], c["decisive"])
...  for c in which_said(b"RIFF", ["bitch", "witch"], run=fake)]
[('witch', 3.0, True), ('bitch', None, None)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.align.worker_run(`*`, model='MMS_FA', threads=None, rootdir=None)

The default `run`: the aligner adapter in its own environment.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]]

### voxy.align.worker_score(`*`, model='MMS_FA', threads=None, rootdir=None)

The default scorer for `which_said`: the aligner adapter’s `score`.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]


# _autosummary/voxy.base.html.md

# voxy.base

Voxy: A flexible speech synthesis and voice cloning module.

This module provides a plugin architecture for working with different speech synthesis
models, with initial support for the CSM-1B model.

torch, torchaudio and whisper are imported only where a local model needs them
(`voxy[local]`, `voxy[transcription]`), so a cloud backend runs without them.
Annotations are postponed and torch is imported only for type checking, so
`typing.get_type_hints` on these functions needs torch importable and in scope
(an accepted trade-off).

### Module Attributes

| [`OPTIONAL_MODULE_EXTRAS`](_autosummary/voxy.base.html.md#voxy.base.OPTIONAL_MODULE_EXTRAS)                             | The extra that installs each optional module (for the error raised without it).   |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`optional_import`](_autosummary/voxy.base.html.md#voxy.base.optional_import)(module, \*[, package, extra, ...]) | Import `module`, or raise a `ModuleNotFoundError` saying how to install it.       |
| [`speech_model_factories`](_autosummary/voxy.base.html.md#voxy.base.speech_model_factories)                             | Backend name -> factory (keys lowercase).                                         |
| [`backend_aliases`](_autosummary/voxy.base.html.md#voxy.base.backend_aliases)                                    | Other names for a backend -> its registry name (one model, one profile type).     |

### Functions

| [`audio_to_text`](_autosummary/voxy.base.html.md#voxy.base.audio_to_text)(audio_input[, model_size, ...])   | Transcribe audio to text using Whisper.                                                  |
|--------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| [`canonical_backend`](_autosummary/voxy.base.html.md#voxy.base.canonical_backend)(name)                         | The registry name of backend `name` (lowercased, aliases resolved).                      |
| [`cleanup_audio`](_autosummary/voxy.base.html.md#voxy.base.cleanup_audio)(audio, sample_rate[, ...])        | Clean up audio by normalizing volume and removing silence.                               |
| [`create_speech_model`](_autosummary/voxy.base.html.md#voxy.base.create_speech_model)([model_type])               | Create a speech model of the specified type.                                             |
| [`dflt_voxy_device`](_autosummary/voxy.base.html.md#voxy.base.dflt_voxy_device)()                              | `$DFLT_VOXY_DEVICE`, else 'cuda' if torch is installed and sees one, else 'cpu'.         |
| [`is_tensor`](_autosummary/voxy.base.html.md#voxy.base.is_tensor)(obj)                                  | True if `obj` is a torch tensor (without importing torch to find out).                   |
| [`register_speech_model`](_autosummary/voxy.base.html.md#voxy.base.register_speech_model)(name, factory, \*[, ...]) | Register a backend (a class or `**kwargs -> SpeechModel` callable).                      |
| [`tensor_to_wav_bytes`](_autosummary/voxy.base.html.md#voxy.base.tensor_to_wav_bytes)(audio, sample_rate)         | Encode audio ([samples], [channels, samples] or [samples, channels]) as mono 16-bit WAV. |

### Classes

| [`CSMSpeechModel`](_autosummary/voxy.base.html.md#voxy.base.CSMSpeechModel)([model_path, device])          | Speech model implementation using Sesame's CSM-1B model.   |
|------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)(audio, format[, backend, voice, ...])  | Synthesized speech: encoded audio plus what produced it.   |
| [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)([device])                         | Base class for speech backends (local models or services). |
| [`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)(voice_id, name, backend[, ...])     | A voice a backend offers (stock, designed, or cloned).     |
| [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)(segment, speaker_id, ...[, ...]) | Data class to store voice cloning information.             |

### *class* voxy.base.CSMSpeechModel(model_path=None, device=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

Speech model implementation using Sesame’s CSM-1B model.

#### clone_voice(audio_input, transcript=None, speaker_id=999, \*, cleanup_audio_fn=<function cleanup_audio>)

Create a voice profile from an audio sample and its transcript.

* **Parameters:**
  * **audio_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`]) – Audio in various formats
  * **transcript** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Text transcription of the audio (if None, auto-transcribed)
  * **speaker_id** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Unique ID for this voice
  * **cleanup_audio_fn** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Function to clean up audio (None to skip)
* **Returns:**
  A packaged voice profile
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### generate_speech(text, voice_profile=None, output_path=None, max_length_ms=10000, temperature=0.7, topk=30)

Generate speech using a voice profile.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`TextIOBase`](https://docs.python.org/3/library/io.html#io.TextIOBase)) – Text to synthesize
  * **voice_profile** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice profile from clone_voice()
  * **output_path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Path to save the audio (optional)
  * **max_length_ms** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum audio length in milliseconds
  * **temperature** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Sampling temperature (lower = more deterministic)
  * **topk** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Top-k sampling parameter
* **Return type:**
  `Tensor`
* **Returns:**
  Generated audio tensor

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'csm'*

Registry name of the backend (also each profile’s `model_type`).

#### *property* sample_rate *: [int](https://docs.python.org/3/builtins/functions.html#int)*

Sample rate of the generated audio (loads the model).

### voxy.base.OPTIONAL_MODULE_EXTRAS *= {'audiate': 'singing', 'huggingface_hub': 'local', 'torch': 'local', 'torchaudio': 'local', 'whisper': 'transcription'}*

The extra that installs each optional module (for the error raised without it).

### *class* voxy.base.Speech(audio, format, backend='', voice=None, sample_rate=None, text=None, cached=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Synthesized speech: encoded audio plus what produced it.

```pycon
>>> import tempfile, os
>>> speech = Speech(b"RIFF...", format="wav", backend="say", voice="Daniel")
>>> path = speech.save(os.path.join(tempfile.mkdtemp(), "hi.wav"))
>>> open(path, "rb").read()[:4]
b'RIFF'
```

#### cached *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= False*

served from a speech cache (no synthesis, no spend) rather than rendered

#### save(path)

Write the audio to `path` (folders created) and return the path.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* voxy.base.SpeechModel(device=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Base class for speech backends (local models or services).

A backend implements whichever capabilities it has; the rest raise
`NotImplementedError` naming the backend:

- `synthesize(text, voice) -> Speech`: the facade’s one required method
  (the default renders `generate_speech` to WAV);
- `list_voices() -> list[VoiceInfo]`;
- `clone_voice(samples, ...) -> VoiceProfile`;
- `design_voice(description, ...) -> VoiceProfile`;
- `generate_speech(text, profile) -> torch.Tensor`.

#### cache_settings(text, \*\*synth_kwargs)

The settings of this model that reach the audio of `text`, for the key of the
speech cache ([`voxy.speech_cache`](_autosummary/voxy.speech_cache.html.md#module-voxy.speech_cache)).

`model_id`, `model` and `quality` are in the key already, and so are
`synth_kwargs`: leave out a setting they override. Name a setting as the
[`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech) field that records it, where there is one (`format`,
`sample_rate`). A subclass with a setting of its own adds it here, and its usual
value to `default_cache_settings`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### clone_voice(audio_input, transcript=None, speaker_id=999, \*, cleanup_audio_fn=<function cleanup_audio>)

Create a voice profile from an audio sample and its transcript.

* **Parameters:**
  * **audio_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`]) – Audio in various formats
  * **transcript** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Text transcription of the audio (if None, auto-transcribed)
  * **speaker_id** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Unique ID for this voice
  * **cleanup_audio_fn** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Function to clean up audio (None to skip)
* **Returns:**
  A packaged voice profile
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### default_cache_settings *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)* *= {}*

The `cache_settings` of a model made with no arguments. Speech made with them keeps
the key it had before the settings were part of it.

#### design_voice(description, \*\*kwargs)

Create a new voice from a text description.

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### *property* device *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The inference device (resolved on first use).

#### dflt_voice *: [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)* *= None*

the caller must).

* **Type:**
  Voice used when the caller names none (`None`

#### generate_speech(text, voice_profile=None, output_path=None, max_length_ms=10000, \*\*kwargs)

Generate speech using a voice profile.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`TextIOBase`](https://docs.python.org/3/library/io.html#io.TextIOBase)) – Text to synthesize
  * **voice_profile** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice profile from clone_voice()
  * **output_path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Path to save the audio (optional)
  * **max_length_ms** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum audio length in milliseconds
  * **\*\*kwargs** – Additional model-specific parameters
* **Return type:**
  `Tensor`
* **Returns:**
  Generated audio tensor

#### language_option(\*\*synth_kwargs)

How this backend’s model takes a language (`voxy.language`): the option
that pins it, if any, and whether the model guesses it per request otherwise.
Looked up by backend name and model id, like [`markup_dialect()`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel.markup_dialect).

#### list_voices()

The voices this backend offers.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

#### markup_dialect(\*\*synth_kwargs)

How this backend takes delivery directions (`[dryly]`, `[beat]`…).

Looked up in `voxy.direction`’s registry by backend name and model id
(`model_id` in `synth_kwargs`, else this model’s own), so a new model
only needs `voxy.register_dialect`. See `voxy.direction`.

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

Registry name of the backend (also each profile’s `model_type`).

#### native_break_s(\*\*synth_kwargs)

The longest SSML `<break>` this backend renders itself, in seconds.

`0.0` (the default): it renders none, so `voxy.text_to_speech` cuts
the text at every break and joins the parts with real silence
(`voxy.pauses`). `synth_kwargs` are the call’s options, for a
backend whose answer depends on them (ElevenLabs: the `model_id`).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### synthesize(text, voice=None, \*\*kwargs)

Render `text` in `voice` and return encoded audio.

This default (for tensor-producing models such as CSM) needs a
`VoiceProfile` or `None`; services override it.

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### *class* voxy.base.VoiceInfo(voice_id, name, backend, description='', labels=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A voice a backend offers (stock, designed, or cloned).

### *class* voxy.base.VoiceProfile(segment, speaker_id, model_type, sample_rate, metadata=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Data class to store voice cloning information.

### voxy.base.audio_to_text(audio_input, model_size='base', `*`, sample_rate=None)

Transcribe audio to text using Whisper.

* **Parameters:**
  * **audio_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`]) – Audio in various formats
  * **model_size** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Whisper model size (‘tiny’, ‘base’, ‘small’, ‘medium’, ‘large’)
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Sample rate of `audio_input` when it is a raw tensor or
    numpy array. Required for correct transcription of raw audio that
    is not at `DFLT_ASSUMED_SAMPLE_RATE`; ignored when the input is a
    path, bytes or file-like object (those carry their own rate).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Transcribed text
* **Raises:**
  [**ImportError**](https://docs.python.org/3/builtins/exceptions.html#ImportError) – If whisper is not installed

### voxy.base.backend_aliases *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)]* *= {'csm-1b': 'csm', 'f5-tts': 'f5tts', 'qwen3-tts': 'qwen3tts', 'voxcpm2': 'voxcpm', 'xtts-v2': 'xtts', 'xtts_v2': 'xtts'}*

Other names for a backend -> its registry name (one model, one profile type).

### voxy.base.canonical_backend(name)

The registry name of backend `name` (lowercased, aliases resolved).

```pycon
>>> canonical_backend("ElevenLabs"), canonical_backend("CSM-1B")
('elevenlabs', 'csm')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.base.cleanup_audio(audio, sample_rate, normalize=True, remove_silence=True, silence_threshold=0.02, min_silence_duration=0.2)

Clean up audio by normalizing volume and removing silence.

* **Parameters:**
  * **audio** (`Tensor`) – Audio tensor [channels, samples] or [samples]
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate of the audio
  * **normalize** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to normalize the audio volume
  * **remove_silence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to remove silence
  * **silence_threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Threshold for silence detection (0.0-1.0)
  * **min_silence_duration** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum silence duration in seconds
* **Return type:**
  `Tensor`
* **Returns:**
  Processed audio tensor

A 1-D input is given a channel dimension, and the loudest sample is
normalized to 1.0:

```pycon
>>> import torch
>>> audio = torch.tensor([0.0, 0.5, 0.0, 0.0])
>>> processed = cleanup_audio(audio, sample_rate=8000)
>>> tuple(processed.shape)
(1, 4)
>>> round(float(processed.max()), 3)
1.0
```

Stereo input is mixed down to mono:

```pycon
>>> stereo = torch.tensor([[0.0, 0.5, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]])
>>> tuple(cleanup_audio(stereo, sample_rate=8000).shape)
(1, 4)
```

### voxy.base.create_speech_model(model_type='csm', \*\*kwargs)

Create a speech model of the specified type.

* **Parameters:**
  * **model_type** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – A key of `speech_model_factories` (‘csm’, ‘csm-1b’,
    ‘elevenlabs’, ‘aix’, ‘fal’, ‘say’, ‘voicestudio’, or any registered); case-insensitive,
    aliases in `backend_aliases` accepted.
  * **\*\*kwargs** – Additional model-specific parameters
* **Return type:**
  [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)
* **Returns:**
  SpeechModel instance
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If the model type is not supported

The returned model loads its (large) weights lazily, on first use:

```pycon
>>> model = create_speech_model("csm")
>>> type(model).__name__
'CSMSpeechModel'
>>> type(create_speech_model("elevenlabs", api_key="unused")).__name__
'ElevenLabsSpeechModel'
>>> create_speech_model("no-such-model")
Traceback (most recent call last):
  ...
ValueError: Unsupported model type: no-such-model (supported: csm, elevenlabs, ...)
```

### voxy.base.dflt_voxy_device()

`$DFLT_VOXY_DEVICE`, else ‘cuda’ if torch is installed and sees one, else ‘cpu’.

MPS is skipped even when available: CSM fails on it (“Output channels > 65536
not supported at the MPS device”).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.base.is_tensor(obj)

True if `obj` is a torch tensor (without importing torch to find out).

```pycon
>>> is_tensor([0.0])
False
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.base.optional_import(module, `*`, package='voxy', extra=None, extras={'audiate': 'singing', 'huggingface_hub': 'local', 'torch': 'local', 'torchaudio': 'local', 'whisper': 'transcription'})

`optional_import(module)`: the module, or an ImportError naming the voxy extra.

* **Return type:**
  [`ModuleType`](https://docs.python.org/3/library/types.html#types.ModuleType)

### voxy.base.register_speech_model(name, factory, `*`, overwrite=False)

Register a backend (a class or `**kwargs -> SpeechModel` callable).

Returns `factory`, so it also works as a class decorator via `functools.partial`.

```pycon
>>> class Echo(SpeechModel):
...     name = "echo"
>>> _ = register_speech_model("echo", Echo)
>>> type(create_speech_model("echo")).__name__
'Echo'
>>> register_speech_model("echo", Echo)
Traceback (most recent call last):
  ...
ValueError: A speech backend named 'echo' is already registered (pass overwrite=True)
>>> del speech_model_factories["echo"]
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)]

### voxy.base.speech_model_factories *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[..., [SpeechModel](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)]]* *= {'aix': <function \_lazy_factory.<locals>.factory>, 'chatterbox': <function \_lazy_factory.<locals>.factory>, 'csm': <class 'voxy.base.CSMSpeechModel'>, 'elevenlabs': <function \_lazy_factory.<locals>.factory>, 'f5tts': <function \_lazy_factory.<locals>.factory>, 'fal': <function \_lazy_factory.<locals>.factory>, 'kokoro': <function \_lazy_factory.<locals>.factory>, 'qwen3tts': <function \_lazy_factory.<locals>.factory>, 'say': <function \_lazy_factory.<locals>.factory>, 'voicestudio': <function \_lazy_factory.<locals>.factory>, 'voxcpm': <function \_lazy_factory.<locals>.factory>, 'xtts': <function \_lazy_factory.<locals>.factory>}*

Backend name -> factory (keys lowercase). Add one with `register_speech_model`.

### voxy.base.tensor_to_wav_bytes(audio, sample_rate)

Encode audio ([samples], [channels, samples] or [samples, channels]) as mono
16-bit WAV.

`audio` is a numpy array or a torch tensor (torch is not needed for arrays).
Integer audio is taken as PCM and scaled to [-1, 1] first (8-bit PCM is
unsigned). A 2-D input is `[channels, samples]` unless it has more rows than
columns, which only `[samples, channels]` (soundfile’s layout) can have (a
square input is read channels-first); channels are averaged, and
`voxy.wavutil.write_wav` does the encoding.

```pycon
>>> data = tensor_to_wav_bytes(np.zeros(160), 16000)
>>> data[:4], len(data)
(b'RIFF', 364)
>>> tensor_to_wav_bytes(np.array([[0, 32767]], dtype=np.int16), 8000)[-2:]
b'\xff\x7f'
>>> tensor_to_wav_bytes(np.full((5, 2), 128, dtype=np.uint8), 8000)[-4:]  # silence
b'\x00\x00\x00\x00'
>>> tensor_to_wav_bytes(np.zeros((1, 2, 3)), 8000)
Traceback (most recent call last):
  ...
ValueError: Audio must be 1-D or 2-D (channels and samples), not 3-D
```

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)


# _autosummary/voxy.benchmarks.html.md

# voxy.benchmarks

Published benchmarks of the cloning backends, kept as data, rendered as tables and charts.

The data (`voxy/data/benchmarks.json`) has two parts: `models` (licence, size, languages,
price, watermark per backend id such as `"qwen3tts"` or `"elevenlabs/eleven_v3"`) and
`results`, one row per published number:

```default
{model, benchmark, metric, value, higher_is_better, source_url, self_reported, retrieved, note?}
```

`docs/benchmarks.md` holds the prose; its tables and charts are generated between markers
(`<!-- voxy-benchmarks:NAME -->` … `<!-- /voxy-benchmarks -->`) by `render_docs`, from the
`TABLES` and `CHARTS` specs below. To update: edit the JSON (add rows, keep every source URL),
then `python -m voxy benchmarks docs/benchmarks.md`.

```pycon
>>> rows = [{"model": "a", "benchmark": "B", "metric": "WER %", "value": 2.0, "self_reported": True,
...          "source_url": "https://x.org/p"}]
>>> print(results_table(rows, [("B", "WER %")], models={"a": {"name": "Model A"}}))
| Model | B (WER %) |
|---|---|
| Model A | [2.0](https://x.org/p) (S) |
```

### Functions

| [`chart`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.chart)(rows, spec, path, \*[, models])             | Draw one `CHARTS` spec to an image file (SVG or PNG by extension; needs matplotlib).    |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`facts_table`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.facts_table)(models, \*[, columns])                | A Markdown table of each backend's practical facts (licence, French, price, ...).       |
| [`load_benchmarks`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.load_benchmarks)([path])                           | The benchmark data: `{"retrieved", "models", "results"}` (default: the shipped file).   |
| [`render_docs`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.render_docs)(doc_path, \*[, data, tables, ...])    | Regenerate the generated blocks of a benchmarks doc; return the names updated.          |
| [`results_table`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.results_table)(rows, columns, \*[, models])        | A Markdown table: one row per model with any value, one column per (benchmark, metric). |
| [`select`](_autosummary/voxy.benchmarks.html.md#voxy.benchmarks.select)(rows, \*[, benchmark, metric, model, ...]) | The rows matching every filter given (`source`: a substring of `source_url`).           |

### voxy.benchmarks.chart(rows, spec, path, `*`, models=None)

Draw one `CHARTS` spec to an image file (SVG or PNG by extension; needs matplotlib).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.benchmarks.facts_table(models, `*`, columns=[('licence', 'Licence'), ('french', 'French'), ('languages', 'Languages'), ('params', 'Size'), ('runs', 'Runs'), ('price', 'Price'), ('watermark', 'Watermark')])

A Markdown table of each backend’s practical facts (licence, French, price, …).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.benchmarks.load_benchmarks(path=None)

The benchmark data: `{"retrieved", "models", "results"}` (default: the shipped file).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.benchmarks.render_docs(doc_path, `*`, data=None, tables={'french': [('CV3-eval: French', 'WER %'), ('CV3-eval: French', 'SIM (cosine, 0-1)'), ('MiniMax multilingual test: French', 'WER %'), ('MiniMax multilingual test: French', 'SIM (cosine, 0-1)')], 'human': [('Hume Voice Replication Leaderboard (overall, 13 models)', 'same-speaker rating (1-5)'), ('Hume Voice Replication Leaderboard (overall, 13 models)', 'different-person %'), ('Artificial Analysis Controlled Voice arena (8 cloned EN voices, 44 models)', 'Elo'), ('TTS Arena V2 (TTS-AGI, 39 listed)', 'Elo')], 'seed': [('Seed-TTS-eval test-en', 'WER %'), ('Seed-TTS-eval test-en', 'SIM (cosine, 0-1)'), ('Seed-TTS-eval test-zh', 'CER %'), ('Seed-TTS-eval test-zh', 'SIM (cosine, 0-1)')]}, charts={'cloned-voice-arena': {'kind': 'bar', 'title': 'Blind preference votes on cloned voices (Artificial Analysis, Elo)', 'y': ('Artificial Analysis Controlled Voice arena (8 cloned EN voices, 44 models)', 'Elo')}, 'french-tradeoff': {'kind': 'scatter', 'source': 'open_tts_leaderboard', 'title': 'French cloning: intelligibility vs likeness (CV3-eval, HF Open TTS Leaderboard)', 'x': ('CV3-eval: French', 'WER %'), 'y': ('CV3-eval: French', 'SIM (cosine, 0-1)')}, 'human-likeness': {'kind': 'bar', 'title': 'Human raters: does it sound like the reference person? (Hume, 1-5)', 'y': ('Hume Voice Replication Leaderboard (overall, 13 models)', 'same-speaker rating (1-5)')}}, charts_dir='benchmarks', draw=True)

Regenerate the generated blocks of a benchmarks doc; return the names updated.

A block `<!-- voxy-benchmarks:NAME -->...<!-- /voxy-benchmarks -->` gets the table `NAME`
(`facts` is the practical-facts table), or the chart `NAME` drawn to
`<charts_dir>/NAME.svg` next to the doc and embedded as an image.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.benchmarks.results_table(rows, columns, `*`, models=None)

A Markdown table: one row per model with any value, one column per (benchmark, metric).

A cell lists every source’s number, linked, with `(S)` when the developer measured its own model.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.benchmarks.select(rows, `*`, benchmark=None, metric=None, model=None, source=None, independent=None)

The rows matching every filter given (`source`: a substring of `source_url`).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]


# _autosummary/voxy.diagnosis.html.md

# voxy.diagnosis

Diagnosis pages: render one text through a grid of (model x parameters), listen side by side.

```pycon
>>> from voxy import diagnosis
>>> variants = diagnosis.expand_grid([
...     {"backend": "f5tts", "params": {"nfe_step": [16, 32], "cfg_strength": 2}},
...     {"backend": "chatterbox", "params": {"exaggeration": [0.3, 0.6]}},
... ])
>>> results = diagnosis.render_grid(text, references, variants, "out/")
>>> diagnosis.build_page(results, "out/", title="First listen")
```

Or from a spec file: `python -m voxy diagnose spec.json --out DIR --publish`.

Every variant has a stable ID (`F5-7KQ2`) computed from its backend, model
options, parameters and reference clip, never from the text, so “use F5-7KQ2”
means the same configuration on every page and every chapter. The page shows,
per variant, the ID, an audio player, the parameters (those that differ from the
model’s defaults in bold), generation time and real-time factor, and lets each
listener rate it (1-5) and write a note. Ratings stay in the listener’s browser;
“Copy my notes” turns them into a text block to paste into a message.

For a page shared with other listeners: `notes_sink` saves every rating and
note as it is made (to an annoquest server, whose owner page then lists them per
listener), `appendix` folds the variants of some references into a collapsed
section, and `imported` adds clips rendered elsewhere (a cloud service).

### Module Attributes

| [`BACKEND_PREFIXES`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.BACKEND_PREFIXES)   | Short, readable ID prefixes (other backends use their first two letters).   |
|---------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`BACKEND_NAMES`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.BACKEND_NAMES)      | Display names for page sections and default variant labels.                 |

### Functions

| [`annoquest_request`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.annoquest_request)(results, \*, request_id, ...)   | The annoquest request a `notes_sink` page reports to: one item per variant (a 1-5 rating and a note), so the owner page reads the saved notes per listener.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`backend_name`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.backend_name)(backend)                             | The display name of a backend (its key when it has none).                                                                                                     |
| [`build_page`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.build_page)(results, out_dir, \*[, title, ...])    | Write `out_dir/index.html`: one card per variant, grouped by backend.                                                                                         |
| [`expand_grid`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.expand_grid)(grid, \*[, references])               | Variants from grid rows: list values are swept (cartesian product), scalars fixed.                                                                            |
| [`import_results`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.import_results)(entries, out_dir)                  | Results for clips rendered elsewhere (a cloud service, another machine).                                                                                      |
| [`page_id`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.page_id)(results, title)                           | A short ID for the page (its notes are stored under it).                                                                                                      |
| [`references_from_spec`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.references_from_spec)(spec, out_dir, \*[, log])    | `(voices, shown)`: reference voices for rendering, and their page entries.                                                                                    |
| [`render_grid`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.render_grid)(text, references, variants, ...)      | Render every variant to `out_dir/audio/<id>.<format>`; return (and save) the results.                                                                         |
| [`run_spec`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.run_spec)(spec, out_dir, \*[, log])                | Render a spec's grid and build its page; return the page path.                                                                                                |
| [`variant_labels`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.variant_labels)(results)                           | Readable names: the backend's name, then the values of the settings that vary between that backend's variants.                                                |

### Classes

| [`Variant`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.Variant)(backend[, params, init, reference, ...])   | One configuration to render: a backend, its model options and parameters.   |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|

### voxy.diagnosis.BACKEND_NAMES *= {'chatterbox': 'Chatterbox', 'elevenlabs': 'ElevenLabs', 'f5tts': 'F5-TTS', 'qwen3tts': 'Qwen3-TTS', 'voxcpm': 'VoxCPM2', 'xtts': 'XTTS-v2'}*

Display names for page sections and default variant labels.

### voxy.diagnosis.BACKEND_PREFIXES *= {'chatterbox': 'CB', 'elevenlabs': 'EL', 'f5tts': 'F5', 'qwen3tts': 'QW', 'voxcpm': 'VX', 'xtts': 'XT'}*

Short, readable ID prefixes (other backends use their first two letters).

### *class* voxy.diagnosis.Variant(backend, params=dict(), init=dict(), reference='', label='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One configuration to render: a backend, its model options and parameters.

#### *property* id *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

Stable ID from backend, init, params and reference (not the text).

```pycon
>>> Variant("f5tts", {"nfe_step": 32}, reference="r1").id
'F5-...'
>>> Variant("f5tts", {"nfe_step": 32}).id == Variant("f5tts", {"nfe_step": 32}).id
True
```

### voxy.diagnosis.annoquest_request(results, `*`, request_id, page_url, title, intro='', api_url='/api/annoquest', appendix=None, prompt='How much does this sound like the real voice, and how natural is it?')

The annoquest request a `notes_sink` page reports to: one item per variant
(a 1-5 rating and a note), so the owner page reads the saved notes per listener.
Register it on the server with `python -m annoquest_server put-request <file>`.

```pycon
>>> r = annoquest_request([{"id": "CB-AAAA", "backend": "chatterbox"}],
...     request_id="abcdefgh12", page_url="https://example.org/p/", title="T")
>>> [(i["id"], i["title"], i["response"]) for i in r["items"]]
[('CB-AAAA', 'Chatterbox', 'stars')]
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.diagnosis.backend_name(backend)

The display name of a backend (its key when it has none).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.diagnosis.build_page(results, out_dir, `*`, title='Voice diagnosis', text='', references=None, intro='', appendix=None, backend_notes=None, notes_sink=None, noindex=False)

Write `out_dir/index.html`: one card per variant, grouped by backend.

* **Parameters:**
  * **references** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – name -> `{"audio": relative path, "text": ..., "label"?, "processing"?, ...}`
    shown so listeners can compare with the real voice.
  * **appendix** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – reference name -> a note: the variants made from those references
    (and the references themselves) go in a collapsed section at the end,
    under the note.
  * **backend_notes** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – backend -> a note shown under its section heading (default:
    the local backend’s notes and licence).
  * **notes_sink** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `{"kind": "annoquest", "url": "/api/annoquest", "request": id}`
    saves ratings, notes, the listener’s name and clip plays as they happen
    (the page says so). Without it they stay in the listener’s browser.
  * **noindex** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Ask search engines not to index the page (for a page shared by link).
* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.diagnosis.expand_grid(grid, `*`, references=('',))

Variants from grid rows: list values are swept (cartesian product), scalars fixed.

A row: `{"backend": ..., "params": {...}, "init": {...}, "label": ...}`.
`init` values may be lists too (e.g. `{"variant": ["original", "turbo"]}`).
Every variant is rendered once per reference name, except a stock-voice backend’s
(kokoro): its rows are not crossed with references; sweep its voices with
`params={"voice": [...]}`.

```pycon
>>> vs = expand_grid([{"backend": "f5tts", "params": {"nfe_step": [16, 32], "speed": 1}}])
>>> [(v.backend, v.params) for v in vs]
[('f5tts', {'nfe_step': 16, 'speed': 1}), ('f5tts', {'nfe_step': 32, 'speed': 1})]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Variant`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.Variant)]

### voxy.diagnosis.import_results(entries, out_dir)

Results for clips rendered elsewhere (a cloud service, another machine).

Each entry: `backend`, `audio_file`, and optionally `params`, `init`,
`reference`, `label`, `generation_seconds`. The audio is copied next to the
page and the entry gets the same ID scheme as rendered variants.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.diagnosis.page_id(results, title)

A short ID for the page (its notes are stored under it).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.diagnosis.references_from_spec(spec, out_dir, \*, log=<built-in function print>)

`(voices, shown)`: reference voices for rendering, and their page entries.

The spec names references directly (`"references": {name: {ref_audio, ref_text}}`)
or picks the best clips of a prepared voice (`"voice": name, "n_references": k`).
Reference audio is copied next to the page so listeners can play it.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.diagnosis.render_grid(text, references, variants, out_dir, \*, model_factory=None, audio_format='mp3', resume=True, log=<built-in function print>)

Render every variant to `out_dir/audio/<id>.<format>`; return (and save) the results.

Models are built one backend configuration at a time and closed before the
next, so only one model is in memory. With `resume`, variants already in
`results.json` (without error) are not rendered again.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What every variant says.
  * **references** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Reference name -> voice (a `VoiceProfile` or `{"ref_audio", "ref_text"}`).
  * **variants** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Variant`](_autosummary/voxy.diagnosis.html.md#voxy.diagnosis.Variant)]) – From `expand_grid` (their `reference` names key `references`).
  * **model_factory** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(backend, **init) -> SpeechModel` (default `create_speech_model`).
  * **audio_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ‘mp3’ (default, small) or ‘wav’.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.diagnosis.run_spec(spec, out_dir, \*, log=<built-in function print>)

Render a spec’s grid and build its page; return the page path.

Spec keys: `title`, `text` (or `text_file`), `references` or `voice`
(+ `n_references`), `grid` (rows for `expand_grid`), optional `intro`,
`audio_format`, `imported` (see `import_results`), `appendix`,
`backend_notes`, `noindex` and `notes_sink` (see `build_page`). With an
annoquest `notes_sink` and a `page_url` (where the page will be served), the
request to register on that server is written next to the page.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.diagnosis.variant_labels(results)

Readable names: the backend’s name, then the values of the settings that vary
between that backend’s variants. A result’s own `label` wins.

```pycon
>>> rs = [
...     {"id": "a", "backend": "chatterbox", "params": {"language": "fr", "exaggeration": 0.3}},
...     {"id": "b", "backend": "chatterbox", "params": {"language": "fr", "exaggeration": 0.5}},
...     {"id": "c", "backend": "voxcpm", "params": {"cfg_value": 2.0}},
...     {"id": "d", "backend": "elevenlabs", "label": "ElevenLabs v3"},
... ]
>>> variant_labels(rs)
{'a': 'Chatterbox 0.3', 'b': 'Chatterbox 0.5', 'c': 'VoxCPM2', 'd': 'ElevenLabs v3'}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]


# _autosummary/voxy.direction.html.md

# voxy.direction

Delivery directions: one way to write *how* a line is said, rendered for whatever voice says it.

A script marks delivery inline, in the bracket notation ElevenLabs’ v3 models read:
`[dryly] We all believe in agility. [beat] But then...`. That notation is voxy’s
authoring form for any backend. Each backend has a **dialect**, the way it takes
direction, and [`plan_directions()`](_autosummary/voxy.direction.html.md#voxy.direction.plan_directions) turns a directed text into what that dialect
accepts:

| dialect       | what happens to `[dryly]`, `[beat]`, `[laughs]`                                                                                                                                                                                 |
|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `inline-tags` | sent as written: the model performs them (eleven_v3, eleven_v4)                                                                                                                                                                 |
| `instruction` | the text is cut where the direction changes; each part is sent<br/>with a natural-language instruction (Seed Speech’s<br/>`voice_instruction`, OpenAI’s `instructions`) built from its<br/>tags; pause tags become real silence |
| `plain`       | tags removed, pause tags become real silence (every other model)                                                                                                                                                                |

Which dialect a backend speaks is [`dialect_for()`](_autosummary/voxy.direction.html.md#voxy.direction.dialect_for) (`backend`, `model_id`), a
registry you can extend with [`register_dialect()`](_autosummary/voxy.direction.html.md#voxy.direction.register_dialect); `SpeechModel.markup_dialect`
asks it. The vocabulary (what each tag means as an instruction, and how long a pause
tag is) is [`DIRECTIONS`](_autosummary/voxy.direction.html.md#voxy.direction.DIRECTIONS); an unknown tag still becomes an instruction
(“Deliver this <tag>.”), so writers are not limited to the table.

```pycon
>>> t = "[dryly] We all agree. [beat] Then we disagree."
>>> [(d.text, d.options) for d in plan_directions(t, PLAIN)]
[('We all agree. <break time="0.45s" /> Then we disagree.', {})]
>>> [(d.text, d.options) for d in plan_directions(t, INLINE)]
[('[dryly] We all agree. [beat] Then we disagree.', {})]
>>> for d in plan_directions(t, instruction_dialect("voice_instruction")):
...     print(repr(d.text), d.options)
'We all agree. <break time="0.45s" /> Then we disagree.' {'voice_instruction': 'Delivery: dry, understated, a little ironic.'}
```

### Module Attributes

| [`DIRECTION_RE`](_autosummary/voxy.direction.html.md#voxy.direction.DIRECTION_RE)   | `[word]` or `[a few words]`, lowercase, as eleven_v3 reads them.   |
|-----------------------------------------------------------------|--------------------------------------------------------------------|
| [`DIRECTIONS`](_autosummary/voxy.direction.html.md#voxy.direction.DIRECTIONS)     | tag -> meaning.                                                    |

### Functions

| [`compose_instruction`](_autosummary/voxy.direction.html.md#voxy.direction.compose_instruction)(instruction, tags)            | The instruction for a part: the voice's standing `instruction`, then its tags.                                      |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| [`dialect_for`](_autosummary/voxy.direction.html.md#voxy.direction.dialect_for)(backend[, model_id])                  | The dialect of `backend`'s model `model_id` (`PLAIN` when unknown).                                                 |
| [`direction`](_autosummary/voxy.direction.html.md#voxy.direction.direction)(tag)                                    | The meaning of `tag` (unknown tags read as a delivery instruction).                                                 |
| [`directions`](_autosummary/voxy.direction.html.md#voxy.direction.directions)(text)                                  | The inline direction tags in `text`, in order.                                                                      |
| [`instruction_dialect`](_autosummary/voxy.direction.html.md#voxy.direction.instruction_dialect)(param)                        | A dialect taking a natural-language instruction in the option `param`.                                              |
| [`plan_directions`](_autosummary/voxy.direction.html.md#voxy.direction.plan_directions)(text, dialect, \*[, instruction]) | The requests that say `text` in `dialect` (see the module docstring).                                               |
| [`register_dialect`](_autosummary/voxy.direction.html.md#voxy.direction.register_dialect)(backend, model_glob, dialect)    | Declare that `backend`'s models matching `model_glob` speak `dialect` (checked before the ones already registered). |
| [`strip_directions`](_autosummary/voxy.direction.html.md#voxy.direction.strip_directions)(text)                            | `text` with its direction tags removed and spacing tidied.                                                          |

### Classes

| [`Dialect`](_autosummary/voxy.direction.html.md#voxy.direction.Dialect)(name[, inline_tags, instruction_param])   | How a backend takes direction.                                                                                                   |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| [`Directed`](_autosummary/voxy.direction.html.md#voxy.direction.Directed)(text[, options])                         | One request's worth of a directed text: its text (SSML breaks allowed) and the extra synthesis `options` carrying its direction. |
| [`Direction`](_autosummary/voxy.direction.html.md#voxy.direction.Direction)(kind[, instruction, pause_s])           | What one tag asks for: a `pause_s` of silence, or an `instruction` phrase.                                                       |

### voxy.direction.DIRECTIONS *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Direction](_autosummary/voxy.direction.html.md#voxy.direction.Direction)]* *= mappingproxy({'pause': Direction(kind='pause', instruction='', pause_s=0.7), 'short pause': Direction(kind='pause', instruction='', pause_s=0.3), 'long pause': Direction(kind='pause', instruction='', pause_s=1.4), 'beat': Direction(kind='pause', instruction='', pause_s=0.45), 'dryly': Direction(kind='delivery', instruction='dry, understated, a little ironic', pause_s=0.0), 'wryly': Direction(kind='delivery', instruction='wry, with a knowing half-smile', pause_s=0.0), 'deadpan': Direction(kind='delivery', instruction='deadpan: flat, letting the line land by itself', pause_s=0.0), 'mock-solemn': Direction(kind='delivery', instruction='mock-solemn, pretending to be grave', pause_s=0.0), 'emphatic': Direction(kind='delivery', instruction='emphatic, leaning on the key words', pause_s=0.0), 'earnest': Direction(kind='delivery', instruction='earnest and sincere', pause_s=0.0), 'thoughtful': Direction(kind='delivery', instruction='thoughtful and unhurried, thinking it through', pause_s=0.0), 'curious': Direction(kind='delivery', instruction='curious, genuinely asking', pause_s=0.0), 'amused': Direction(kind='delivery', instruction='amused, smiling', pause_s=0.0), 'sarcastic': Direction(kind='delivery', instruction='lightly sarcastic', pause_s=0.0), 'excited': Direction(kind='delivery', instruction='excited, with energy', pause_s=0.0), 'incredulous': Direction(kind='delivery', instruction='incredulous', pause_s=0.0), 'serious': Direction(kind='delivery', instruction='serious and grounded', pause_s=0.0), 'warmly': Direction(kind='delivery', instruction='warm', pause_s=0.0), 'firmly': Direction(kind='delivery', instruction='firm', pause_s=0.0), 'quietly': Direction(kind='delivery', instruction='quieter, softer', pause_s=0.0), 'softly': Direction(kind='delivery', instruction='soft', pause_s=0.0), 'slowly': Direction(kind='delivery', instruction='slow and deliberate', pause_s=0.0), 'rushed': Direction(kind='delivery', instruction='quick, a little rushed', pause_s=0.0), 'whispers': Direction(kind='delivery', instruction='whispered', pause_s=0.0), 'laughs': Direction(kind='nonverbal', instruction='with a laugh in the voice', pause_s=0.0), 'laughs softly': Direction(kind='nonverbal', instruction='with a soft laugh in the voice', pause_s=0.0), 'chuckles': Direction(kind='nonverbal', instruction='with a chuckle in the voice', pause_s=0.0), 'sighs': Direction(kind='nonverbal', instruction='with a sigh', pause_s=0.0)})*

tag -> meaning. Pause tags are silence everywhere but on an
inline-tags model (which performs them itself); the rest become instructions.

* **Type:**
  The vocabulary

### voxy.direction.DIRECTION_RE *= re.compile('\\\\[([a-z][a-z \\\\-]{1,24})\\\\]')*

`[word]` or `[a few words]`, lowercase, as eleven_v3 reads them.

* **Type:**
  An inline direction

### *class* voxy.direction.Dialect(name, inline_tags=False, instruction_param=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

How a backend takes direction.

`inline_tags`: the model performs `[tags]` itself, so the text is sent as written.
`instruction_param`: the synthesis option that takes a natural-language delivery
instruction (`None`: the model takes none).

### *class* voxy.direction.Directed(text, options=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One request’s worth of a directed text: its text (SSML breaks allowed) and the
extra synthesis `options` carrying its direction.

### *class* voxy.direction.Direction(kind, instruction='', pause_s=0.0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What one tag asks for: a `pause_s` of silence, or an `instruction` phrase.

### voxy.direction.compose_instruction(instruction, tags)

The instruction for a part: the voice’s standing `instruction`, then its tags.

```pycon
>>> compose_instruction("A wry essayist.", ["dryly", "laughs softly"])
'A wry essayist. Delivery: dry, understated, a little ironic; with a soft laugh in the voice.'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.direction.dialect_for(backend, model_id=None)

The dialect of `backend`’s model `model_id` (`PLAIN` when unknown).

```pycon
>>> dialect_for("elevenlabs", "eleven_v3").name, dialect_for("elevenlabs", "eleven_multilingual_v2").name
('inline-tags', 'plain')
>>> dialect_for("fal", "fal-ai/bytedance/seed-speech/tts/v2").instruction_param
'voice_instruction'
```

* **Return type:**
  [`Dialect`](_autosummary/voxy.direction.html.md#voxy.direction.Dialect)

### voxy.direction.direction(tag)

The meaning of `tag` (unknown tags read as a delivery instruction).

```pycon
>>> direction("beat").pause_s, direction("tenderly").instruction
(0.45, 'tenderly')
```

* **Return type:**
  [`Direction`](_autosummary/voxy.direction.html.md#voxy.direction.Direction)

### voxy.direction.directions(text)

The inline direction tags in `text`, in order.

```pycon
>>> directions("[dryly] Fine. [beat] Really.")
['dryly', 'beat']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.direction.instruction_dialect(param)

A dialect taking a natural-language instruction in the option `param`.

* **Return type:**
  [`Dialect`](_autosummary/voxy.direction.html.md#voxy.direction.Dialect)

### voxy.direction.plan_directions(text, dialect, `*`, instruction=None)

The requests that say `text` in `dialect` (see the module docstring).

`instruction` is a standing delivery instruction (a character, a register) sent
with every part on an instruction dialect, and ignored by the others.

```pycon
>>> d = instruction_dialect("instructions")
>>> [(p.text, p.options["instructions"]) for p in plan_directions(
...     "[curious] What gives? [emphatic] Never.", d, instruction="An essayist.")]
[('What gives?', 'An essayist. Delivery: curious, genuinely asking.'), ('Never.', 'An essayist. Delivery: emphatic, leaning on the key words.')]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Directed`](_autosummary/voxy.direction.html.md#voxy.direction.Directed)]

### voxy.direction.register_dialect(backend, model_glob, dialect)

Declare that `backend`’s models matching `model_glob` speak `dialect`
(checked before the ones already registered).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.direction.strip_directions(text)

`text` with its direction tags removed and spacing tidied.

```pycon
>>> strip_directions("[wryly] I have met , [beat] some.")
'I have met, some.'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/voxy.elevenlabs_model.html.md

# voxy.elevenlabs_model

ElevenLabs backend for voxy: instant voice cloning and synthesis through the API.

Select it with `create_speech_model("elevenlabs")`. Cloning uploads one or more
audio samples to ElevenLabs’ Instant Voice Cloning (IVC) endpoint and returns a
`VoiceProfile` whose `segment` is the new `voice_id`; synthesis renders text
in that voice. ElevenLabs keeps the voice, so a later session can rebuild the
profile from the id alone with `ElevenLabsSpeechModel.voice_profile(voice_id)`.

The key is read from `api_key=` or, failing that, the `ELEVEN_API_KEY` /
`ELEVENLABS_API_KEY` environment variables (the same order the fleet’s other
ElevenLabs clients use). The `elevenlabs` SDK is imported lazily, so it is only
needed when a request is actually made (`pip install voxy[elevenlabs]`).

ElevenLabs requires that whoever clones a voice has the right and the consent of
the voice’s owner (or their guardian) to do so.

```pycon
>>> model = ElevenLabsSpeechModel(api_key="unused", client_factory=lambda key: None)
>>> model.sample_rate
24000
```

### Functions

| [`default_elevenlabs_client_factory`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.default_elevenlabs_client_factory)(api_key)     | Build the official SDK client (imported lazily).                        |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`resolve_elevenlabs_api_key`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.resolve_elevenlabs_api_key)([api_key, envvars]) | The explicit `api_key` if given, else the first set env var, else None. |

### Classes

| [`ElevenLabsSpeechModel`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.ElevenLabsSpeechModel)(\*[, api_key, ...])     | Speech model backed by the ElevenLabs API (Instant Voice Cloning + TTS).   |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`VoiceDesignPreview`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.VoiceDesignPreview)(generated_voice_id, audio) | One candidate voice from `design_voice_previews`: listen, then pick.       |

### *class* voxy.elevenlabs_model.ElevenLabsSpeechModel(`*`, api_key=None, model_id='eleven_multilingual_v2', output_format='pcm_24000', client_factory=None, device=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

Speech model backed by the ElevenLabs API (Instant Voice Cloning + TTS).

* **Parameters:**
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ElevenLabs key; defaults to `ELEVEN_API_KEY` / `ELEVENLABS_API_KEY`.
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – TTS model used by `generate_speech`.
  * **output_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs output format. `pcm_*` and `wav_*` formats
    decode to a tensor with no extra dependency.
  * **client_factory** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `api_key -> client`. Defaults to the official SDK; tests
    inject a fake so nothing reaches the API.
  * **device** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Device the returned tensors are placed on.

#### *property* client

The ElevenLabs client, built on first use.

#### clone_voice(audio_input, transcript=None, speaker_id=999, `*`, cleanup_audio_fn=None, name=None, description=None, labels=None, remove_background_noise=None, assumed_sample_rate=16000, max_files=25)

Create an ElevenLabs instant voice clone from one or more audio samples.

ElevenLabs recommends about 1-2 minutes of clean, single-speaker audio in
total (at least 1, at most about 3); how it is split across files does
not matter.

* **Parameters:**
  * **audio_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`, [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`]], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`BinaryIO`](https://docs.python.org/3/library/typing.html#typing.BinaryIO), `Tensor`, `ndarray`], [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]) – One audio input, or an iterable of them (paths, bytes,
    file-likes, tensors, arrays).
  * **transcript** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ignored: IVC needs no transcript. Kept so every voxy
    backend shares one `clone_voice` signature.
  * **speaker_id** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Carried on the profile, and used in the default name.
  * **cleanup_audio_fn** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional `(audio, sample_rate) -> audio` applied
    before upload. Off by default: ElevenLabs does its own processing,
    and voxy’s silence trimmer can chop soft speech.
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice name shown in ElevenLabs (default `voxy-<speaker_id>`).
  * **description** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice description.
  * **labels** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice labels (keys such as language, accent, gender, age).
  * **remove_background_noise** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ask ElevenLabs to isolate the voice. Can
    make clean samples worse.
  * **assumed_sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate of raw tensor/array inputs.
  * **max_files** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Refuse, before uploading anything, more samples than
    ElevenLabs accepts per voice (`None` to skip the check).
    Concatenate short clips to stay under it.
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)
* **Returns:**
  A `VoiceProfile` whose `segment` (and `metadata['voice_id']`)
  is the new ElevenLabs voice id.

#### delete_voice(voice)

Delete a voice from the ElevenLabs account.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### design_voice(description, `*`, preview=None, name=None, labels=None, speaker_id=999, \*\*preview_kwargs)

Create a voice from a text `description` and return its profile.

* **Parameters:**
  * **description** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What the voice sounds like (age, accent, tone, pace…).
  * **preview** ([`VoiceDesignPreview`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.VoiceDesignPreview) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The chosen preview (or its `generated_voice_id`) from
    `design_voice_previews`. If omitted, previews are generated
    and the first is used.
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice name in ElevenLabs (default `voxy-<speaker_id>`).
  * **labels** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice labels (language, accent, gender, age…).
  * **\*\*preview_kwargs** – Passed to `design_voice_previews` when
    `preview` is omitted.
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### design_voice_previews(description, `*`, text=None, model_id='eleven_multilingual_ttv_v2', seed=None, guidance_scale=None, loudness=None, \*\*design_kwargs)

Candidate voices for a text `description` (ElevenLabs Voice Design).

`text` (100-1000 characters) is what the previews say; without it
ElevenLabs writes a fitting line. Nothing is added to the account until
one preview is passed to `design_voice`.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceDesignPreview`](_autosummary/voxy.elevenlabs_model.html.md#voxy.elevenlabs_model.VoiceDesignPreview)]

#### generate_speech(text, voice_profile=None, output_path=None, max_length_ms=10000, \*\*kwargs)

Synthesize `text` in a cloned (or stock) ElevenLabs voice.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`TextIOBase`](https://docs.python.org/3/library/io.html#io.TextIOBase)) – Text to synthesize.
  * **voice_profile** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – From `clone_voice` or `voice_profile`, or a bare
    voice id. Required: ElevenLabs has no voiceless default.
  * **output_path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If given, save the audio there (WAV for pcm/wav formats,
    the raw payload otherwise).
  * **max_length_ms** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Ignored; ElevenLabs sizes the audio to the text.
  * **\*\*kwargs** – Passed to `synthesize_bytes`.
* **Return type:**
  `Tensor`
* **Returns:**
  A mono float tensor at the output format’s sample rate (that is
  `self.sample_rate` unless `output_format=` is passed here).

#### list_voices(`*`, search=None, voice_type=None, page_size=100)

Voices in the account and its library (`voice_type`: e.g. ‘default’,
‘personal’, ‘cloned’, ‘generated’).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'elevenlabs'*

Registry name of the backend (also each profile’s `model_type`).

#### native_break_s(`*`, model_id=None, \*\*\_)

The longest `<break>` the call’s model renders (see
`ELEVENLABS_NATIVE_BREAK_S`).

```pycon
>>> m = ElevenLabsSpeechModel(model_id="eleven_v4")
>>> m.native_break_s(), m.native_break_s(model_id="eleven_multilingual_v2")
(0.0, 3.0)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### *property* sample_rate *: [int](https://docs.python.org/3/builtins/functions.html#int)*

Sample rate of the audio `generate_speech` returns.

#### speech_to_speech(audio, voice=None, `*`, model_id='eleven_multilingual_sts_v2', output_format='mp3_44100_128', \*\*kwargs)

Voice changer: `audio` (anyone’s speech) re-spoken in `voice`, timing and intonation kept.

`audio` is anything voxy takes as audio (path, bytes, file-like, tensor).
Extra keyword arguments (`voice_settings`, `seed`,
`remove_background_noise`…) go to `client.speech_to_speech.convert`.

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

#### synthesize(text, voice=None, `*`, output_format='mp3_44100_128', \*\*kwargs)

Encoded speech (mp3 by default) in `voice` (a profile or voice id).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

#### synthesize_bytes(text, voice_profile, `*`, model_id=None, output_format=None, \*\*convert_kwargs)

The raw audio ElevenLabs returns, in `output_format` (any format).

Extra keyword arguments (`voice_settings`, `seed`, `language_code`…)
go straight to `client.text_to_speech.convert`.

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

#### voice_profile(voice_id, `*`, speaker_id=999, metadata=None)

A profile for an existing ElevenLabs voice (a past clone, or a stock voice).

```pycon
>>> model = ElevenLabsSpeechModel(api_key="unused")
>>> model.voice_profile("abc123").segment
'abc123'
```

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### *property* wav_synth_kwargs *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)*

PCM at the model’s `output_format` rate (PCM is on every tier;
build the model with `output_format="pcm_44100"` for 44.1 kHz).

### *class* voxy.elevenlabs_model.VoiceDesignPreview(generated_voice_id, audio, text='', duration_s=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One candidate voice from `design_voice_previews`: listen, then pick.

### voxy.elevenlabs_model.default_elevenlabs_client_factory(api_key)

Build the official SDK client (imported lazily).

### voxy.elevenlabs_model.resolve_elevenlabs_api_key(api_key=None, `*`, envvars=('ELEVEN_API_KEY', 'ELEVENLABS_API_KEY'))

The explicit `api_key` if given, else the first set env var, else None.

```pycon
>>> resolve_elevenlabs_api_key("explicit")
'explicit'
>>> resolve_elevenlabs_api_key(envvars=["VOXY_SURELY_UNSET_VAR"]) is None
True
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/voxy.envs.html.md

# voxy.envs

Isolated Python environments for backends whose dependencies clash with yours.

Local voice-cloning models each pin their own torch, transformers and numpy, so
they can’t share one environment (or yours). A backend declares an `EnvSpec`;
`ensure_env` builds it once with `uv` under the data root and returns its
interpreter, which `voxy.worker` then runs the model in:

> envs/{name}/            one virtual environment per backend
> models/hf/              model weights (`HF_HOME` of every worker)
> models/{name}/          a backend’s other weights (e.g. Coqui’s `TTS_HOME`)
> models/{name}/source/{commit}/   a backend’s code that pip can’t install (`GitSource`)

Building and checking an environment is `ps.isolated`’s (`ensure_env`,
`is_env_ready`); this module adds voxy’s layout (where an environment and its
weights live), the `cpu` torch default, a backend’s own environment variables,
and the thread cap. Nothing here is downloaded at import time; building an
environment is explicit (`ensure_env`, or `python -m voxy setup <backend>`).

```pycon
>>> spec = EnvSpec("demo", ("numpy",))
>>> spec.digest() == EnvSpec("demo", ("numpy",)).digest()
True
>>> env_dir(spec, rootdir="/data").as_posix()
'/data/envs/demo'
```

### Module Attributes

| [`ENV_MARKER`](_autosummary/voxy.envs.html.md#voxy.envs.ENV_MARKER)                 | voxy's marker file (environments built before ps.isolated carry it).                                                                                                                                                              |
|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`VOXY_NUM_THREADS_ENVVAR`](_autosummary/voxy.envs.html.md#voxy.envs.VOXY_NUM_THREADS_ENVVAR)    | spelled once, in the helper the adapters share.                                                                                                                                                                                   |
| [`DFLT_NUM_THREADS`](_autosummary/voxy.envs.html.md#voxy.envs.DFLT_NUM_THREADS)           | a shared machine keeps headroom for others.                                                                                                                                                                                       |
| [`DFLT_SOURCE_LOCK_TIMEOUT_S`](_autosummary/voxy.envs.html.md#voxy.envs.DFLT_SOURCE_LOCK_TIMEOUT_S) | How long to wait for another process fetching the same source.                                                                                                                                                                    |
| [`GitSource`](_autosummary/voxy.envs.html.md#voxy.envs.GitSource)(url, commit)     | Code a backend runs that is not pip-installable, at a pinned commit (a full commit SHA): [`ensure_git_source()`](_autosummary/voxy.envs.html.md#voxy.envs.ensure_git_source) fetches it once, and the adapter puts the folder on its `sys.path`. |

### Functions

| [`ensure_env`](_autosummary/voxy.envs.html.md#voxy.envs.ensure_env)(spec, \*[, rootdir, run, log])          | Build `spec`'s environment if missing or stale, and return its interpreter.                                                                                                                                                                           |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ensure_git_source`](_autosummary/voxy.envs.html.md#voxy.envs.ensure_git_source)(source, name, \*[, ...])         | Check out `source` for backend `name` once and return its folder, checked (at that commit, no edits to tracked files): `ps.isolated.ensure_git_source()` in voxy's models folder ([`git_source_dir()`](_autosummary/voxy.envs.html.md#voxy.envs.git_source_dir)). |
| [`env_dir`](_autosummary/voxy.envs.html.md#voxy.envs.env_dir)(spec, \*[, rootdir])                       | The folder of `spec`'s environment (not created here).                                                                                                                                                                                                |
| [`env_python`](_autosummary/voxy.envs.html.md#voxy.envs.env_python)(spec, \*[, rootdir])                    | The interpreter of `spec`'s environment (it may not exist yet).                                                                                                                                                                                       |
| [`git_source_dir`](_autosummary/voxy.envs.html.md#voxy.envs.git_source_dir)(source, name, \*[, rootdir])        | Where `source` is checked out for backend `name` (not created here).                                                                                                                                                                                  |
| [`is_env_ready`](_autosummary/voxy.envs.html.md#voxy.envs.is_env_ready)(spec, \*[, rootdir])                  | True if the environment exists and was built from this exact spec.                                                                                                                                                                                    |
| [`models_dir`](_autosummary/voxy.envs.html.md#voxy.envs.models_dir)(\*parts[, rootdir])                     | Where weights live (`models/`, or a subfolder of it).                                                                                                                                                                                                 |
| [`num_threads`](_autosummary/voxy.envs.html.md#voxy.envs.num_threads)([threads])                             | `threads`, else `$VOXY_NUM_THREADS`, else `DFLT_NUM_THREADS`.                                                                                                                                                                                         |
| [`remove_env`](_autosummary/voxy.envs.html.md#voxy.envs.remove_env)(spec, \*[, rootdir])                    | Delete `spec`'s environment (weights are kept).                                                                                                                                                                                                       |
| [`worker_environ`](_autosummary/voxy.envs.html.md#voxy.envs.worker_environ)(spec, \*[, threads, rootdir, base]) | Environment variables for a worker: weights under the data root, threads capped.                                                                                                                                                                      |

### Classes

| [`EnvSpec`](_autosummary/voxy.envs.html.md#voxy.envs.EnvSpec)(name, requirements[, python, ...])   | What a backend's environment holds (`ps.isolated.EnvSpec` with voxy's defaults).   |
|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|

### voxy.envs.DFLT_NUM_THREADS *= 8*

a shared machine keeps headroom for others.

* **Type:**
  Torch/ONNX threads per worker

### voxy.envs.DFLT_SOURCE_LOCK_TIMEOUT_S *= 900*

How long to wait for another process fetching the same source.

### voxy.envs.ENV_MARKER *= '.voxy-env.json'*

voxy’s marker file (environments built before ps.isolated carry it).

### *class* voxy.envs.EnvSpec(name, requirements, python='3.11', torch_backend='cpu', env_vars=dict())

Bases: `EnvSpec`

What a backend’s environment holds (`ps.isolated.EnvSpec` with voxy’s defaults).

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Folder name under `envs/` (usually the backend name).
  * **requirements** (Tuple[str, …]) – `uv pip install` arguments (packages, pins, extras).
  * **python** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Python version for `uv venv`.
  * **torch_backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `uv`’s `--torch-backend` (‘cpu’ keeps CUDA wheels out;
    None leaves the index alone).
  * **env_vars** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Extra environment variables for the worker process (values may
    use `{models}`, the backend’s own weights folder). Not part of the
    digest: changing them needs no rebuild.

### *class* voxy.envs.GitSource(url, commit)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Code a backend runs that is not pip-installable, at a pinned commit (a full commit
SHA): [`ensure_git_source()`](_autosummary/voxy.envs.html.md#voxy.envs.ensure_git_source) fetches it once, and the adapter puts
the folder on its `sys.path`. The mechanism is [`ps.isolated.GitSource`](_autosummary/voxy.envs.html.md#voxy.envs.GitSource).

#### fetch_commands(path)

The git commands that check this commit out (only it, no history) into `path`.

```pycon
>>> src = GitSource("https://example.org/r.git", "0" * 40)
>>> [c[:4] for c in src.fetch_commands("/x")]
[('git', 'init', '--quiet', '/x'), ('git', '-C', '/x', 'fetch'), ('git', '-C', '/x', 'checkout')]
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)], [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

### voxy.envs.VOXY_NUM_THREADS_ENVVAR *= 'VOXY_NUM_THREADS'*

spelled once, in the helper the adapters share.

* **Type:**
  `$VOXY_NUM_THREADS`

### voxy.envs.ensure_env(spec, \*, rootdir=None, run=<function run>, log=<built-in function print>)

Build `spec`’s environment if missing or stale, and return its interpreter.

A stale one (built from another spec) is rebuilt from scratch; the host’s uv
pins (`UV_CONSTRAINT` and co.) are cleared for the build: they are for the
host, and an isolated environment exists precisely to differ.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.ensure_git_source(source, name, \*, rootdir=None, run=<function run>, log=None, lock_timeout_s=900)

Check out `source` for backend `name` once and return its folder, checked
(at that commit, no edits to tracked files): `ps.isolated.ensure_git_source()`
in voxy’s models folder ([`git_source_dir()`](_autosummary/voxy.envs.html.md#voxy.envs.git_source_dir)).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.env_dir(spec, `*`, rootdir=None)

The folder of `spec`’s environment (not created here).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.env_python(spec, `*`, rootdir=None)

The interpreter of `spec`’s environment (it may not exist yet).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.git_source_dir(source, name, `*`, rootdir=None)

Where `source` is checked out for backend `name` (not created here).

```pycon
>>> git_source_dir(GitSource("https://x/y", "0123456789ab" + "0" * 28), "b", rootdir="/d").as_posix()
'/d/models/b/source/0123456789ab'
```

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.is_env_ready(spec, `*`, rootdir=None)

True if the environment exists and was built from this exact spec.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.envs.models_dir(\*parts, rootdir=None)

Where weights live (`models/`, or a subfolder of it).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.envs.num_threads(threads=None)

`threads`, else `$VOXY_NUM_THREADS`, else `DFLT_NUM_THREADS`.

```pycon
>>> num_threads(4)
4
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### voxy.envs.remove_env(spec, `*`, rootdir=None)

Delete `spec`’s environment (weights are kept).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.envs.worker_environ(spec, `*`, threads=None, rootdir=None, base=None)

Environment variables for a worker: weights under the data root, threads capped.

The whole environment (`base`, default `os.environ`, minus the variables that
leak the host’s packages), so a one-shot command (`subprocess.run`) can use it too.

```pycon
>>> env = worker_environ(EnvSpec("x", (), env_vars={"TTS_HOME": "{models}"}),
...                      threads=2, rootdir="/d", base={})
>>> from pathlib import Path
>>> env["OMP_NUM_THREADS"], Path(env["HF_HOME"]).as_posix(), Path(env["TTS_HOME"]).as_posix()
('2', '/d/models/hf', '/d/models/x')
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]


# _autosummary/voxy.facade.html.md

# voxy.facade

Voice generation in one call, whatever the service behind it.

```pycon
>>> import voxy
>>> voxy.text_to_speech("Hello!", voice="ada").save("hi.mp3")
>>> voxy.text_to_speech("Hello!", voice="Daniel", backend="say")
>>> voxy.list_voices()               # the library: our named voices
>>> voxy.list_voices("elevenlabs")   # a backend's own voices
>>> voxy.voice_id("addie")            # 'xY12...' (aliases work)
```

How `voice` is understood, first match wins:

1. a `VoiceProfile`: used as is, on its own backend;
2. a name or alias in the voice library (`voxy.voices_store()`): that voice’s
   saved profile for `backend` (or, if `backend` is not given, its first one);
3. anything else: the backend’s own voice id or name (e.g. ‘nova’, ‘Daniel’);
4. `None`: the backend’s default voice, if it has one.

Pass `use_library=False` to reach a backend voice whose name is also a library
name or alias. With no `backend`, a library voice uses its profile for the
default backend if it has one, else its `default_backend`, else its first.

Backends are entries of `voxy.speech_model_factories`; add one with
`voxy.register_speech_model`. The default backend is `$VOXY_TTS_BACKEND`
(read at call time), else ‘elevenlabs’.

### Functions

| [`clear_speech_models`](_autosummary/voxy.facade.html.md#voxy.facade.clear_speech_models)([models])                    | Forget cached models (e.g. after changing keys or settings).                    |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`dflt_tts_backend`](_autosummary/voxy.facade.html.md#voxy.facade.dflt_tts_backend)()                               | `$VOXY_TTS_BACKEND`, else 'elevenlabs' (read on every call).                    |
| [`get_speech_model`](_autosummary/voxy.facade.html.md#voxy.facade.get_speech_model)([backend, models])              | The (cached) model for `backend`; `models` replaces the shared cache.           |
| [`has_directions`](_autosummary/voxy.facade.html.md#voxy.facade.has_directions)(text)                             | Whether `text` carries inline delivery directions (`[dryly]`, `[beat]`).        |
| [`list_voices`](_autosummary/voxy.facade.html.md#voxy.facade.list_voices)([backend, voices, model, models])    | Our named voices (`backend=None`), or the voices a backend offers.              |
| [`resolve_voice`](_autosummary/voxy.facade.html.md#voxy.facade.resolve_voice)(voice, \*[, backend, voices, ...]) | `(backend, voice)` to synthesize with (see the module docstring for the rules). |
| [`speech_to_speech`](_autosummary/voxy.facade.html.md#voxy.facade.speech_to_speech)(audio[, voice, backend, ...])   | Voice changer: re-speak `audio` in `voice`, keeping its timing and intonation.  |
| [`text_to_speech`](_autosummary/voxy.facade.html.md#voxy.facade.text_to_speech)(text[, voice, backend, ...])      | Speak `text` in `voice` and return the encoded audio (`.save(path)`).           |
| [`voice_id`](_autosummary/voxy.facade.html.md#voxy.facade.voice_id)(name, \*[, backend, voices])            | The provider's id for library voice `name` (for code that calls a provider).    |

### voxy.facade.clear_speech_models(models=None)

Forget cached models (e.g. after changing keys or settings).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.facade.dflt_tts_backend()

`$VOXY_TTS_BACKEND`, else ‘elevenlabs’ (read on every call).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.facade.get_speech_model(backend=None, `*`, models=None)

The (cached) model for `backend`; `models` replaces the shared cache.

* **Return type:**
  [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

### voxy.facade.has_directions(text)

Whether `text` carries inline delivery directions (`[dryly]`, `[beat]`).

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.facade.list_voices(backend=None, `*`, voices=None, model=None, models=None, \*\*kwargs)

Our named voices (`backend=None`), or the voices a backend offers.

```pycon
>>> lib = {"ada": {"name": "ada", "aliases": ["Addie"], "description": "d",
...                 "profiles": {"elevenlabs": {"segment": "v1"}}}}
>>> [(v.name, v.labels["backends"]) for v in list_voices(voices=lib)]
[('ada', ['elevenlabs'])]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

### voxy.facade.resolve_voice(voice, `*`, backend=None, voices=None, use_library=True)

`(backend, voice)` to synthesize with (see the module docstring for the rules).

```pycon
>>> lib = {"ada": {"name": "ada", "aliases": ["Addie"], "profiles": {
...     "elevenlabs": {"segment": "v1", "speaker_id": 1, "model_type": "elevenlabs",
...                    "sample_rate": 24000}}}}
>>> b, v = resolve_voice("addie", voices=lib)
>>> b, v.segment
('elevenlabs', 'v1')
>>> resolve_voice("Daniel", backend="say", voices=lib)
('say', 'Daniel')
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]

### voxy.facade.speech_to_speech(audio, voice=None, `*`, backend='elevenlabs', output_path=None, voices=None, model=None, models=None, use_library=True, directions='auto', instruction=None, cache=None, validate=None, \*\*kwargs)

Voice changer: re-speak `audio` in `voice`, keeping its timing and intonation.

Same voice resolution as `text_to_speech`. Needs a backend with a
`speech_to_speech` method (ElevenLabs). `audio` is a path, bytes, file-like
or tensor. Use it to correct a word: say the fix yourself, convert it to the
narrator’s voice, splice.

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.facade.text_to_speech(text, voice=None, `*`, backend=None, output_path=None, voices=None, model=None, models=None, use_library=True, directions='auto', instruction=None, cache=None, validate=None, language=None, \*\*kwargs)

Speak `text` in `voice` and return the encoded audio (`.save(path)`).

Pauses are SSML breaks in `text` (`<break time="5s"/>`), honoured on every
backend: one the backend renders stays in the text; at any other the text is
cut, the parts spoken separately and joined with that much silence (WAV, or the
compressed format asked for, e.g. mp3, through ffmpeg)
(`voxy.pauses`). Text without breaks or marks is sent as is.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What to say.
  * **voice** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A library name or alias (‘ada’, ‘Addie’), a backend’s own voice
    (‘nova’, ‘Daniel’, an ElevenLabs id), a `VoiceProfile`, or None.
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Service to use (‘elevenlabs’, ‘say’, ‘aix’, ‘fal’, ‘csm’, or
    any registered). Inferred from library voices.
  * **output_path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Also save the audio there.
  * **voices** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice library store (default `voxy.voices_store()`).
  * **model** ([`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A ready model to use (its backend is then the backend), or the
    name of the backend’s model to use (‘gpt-4o-mini-tts’, ‘eleven_v3’),
    sent as the `model_id` option.
  * **models** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Model cache to use instead of the shared one.
  * **use_library** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Look `voice` up in the library first (False: always
    the backend’s own voice of that name).
  * **directions** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Inline delivery directions (`[dryly]`, `[beat]`):
    `'auto'` (default) renders them in the model’s dialect (performed
    by an inline-tags model, turned into a natural-language instruction
    per part on an instruction model, removed elsewhere, pause tags
    becoming silence; `voxy.direction`); `'keep'` sends the text as
    written; `'strip'` removes them.
  * **instruction** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A standing delivery instruction (a character, a register)
    for models that take one (Seed Speech, gpt-4o-mini-tts); ignored by
    the rest.
  * **cache** – `True`, a folder, or a `MutableMapping` to serve repeated
    requests from (`voxy.speech_cache`; a served result has
    `cached=True`); `None` (default) always synthesizes.
  * **validate** – `(speech, text) -> problem | None` run on each new take
    (e.g. `voxy.speaking_rate_check`): a failing take is re-asked
    twice, never cached, then `TakeRejected` is raised.
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The language of `text` (‘en’, ‘fr’), said once for every
    engine: sent in the model’s own option (Seed Speech `language`,
    ElevenLabs flash/turbo v2.5 and v3 `language_code`, Qwen3-TTS
    ‘English’…; `voxy.language`), passed through as `language` on a
    model nobody registered, warned about and dropped on a model known to
    take none (OpenAI, older ElevenLabs models). Unset on a model
    that guesses the language per request, a warning says so: such a model
    has read an English sentence with numbers in it as Tagalog.
  * **\*\*kwargs** – Backend-specific options (e.g. `output_format=` for
    ElevenLabs, `speed=` for aix, `quality=` for fal). An explicit
    option wins over the one `language` maps to.
* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.facade.voice_id(name, `*`, backend='elevenlabs', voices=None)

The provider’s id for library voice `name` (for code that calls a provider).

```pycon
>>> lib = {"ada": {"name": "ada", "aliases": ["Addie"], "profiles": {
...     "elevenlabs": {"segment": "v1", "speaker_id": 1, "model_type": "elevenlabs",
...                    "sample_rate": 24000}}}}
>>> voice_id("Addie", voices=lib)
'v1'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/voxy.fal_model.html.md

# voxy.fal_model

Speech through fal.ai, via falaw: many hosted TTS models, chosen by quality tier.

falaw picks a model for `quality` (‘fast’, ‘balanced’, ‘best’…) unless
`model_id` is given; `voice` means whatever that model calls a voice. falaw is
imported lazily (`pip install 'voxy[fal]'`).

```pycon
>>> FalSpeechModel(tts=lambda text, **kw: None, fetch=lambda url: b"").name
'fal'
```

### Classes

| [`FalSpeechModel`](_autosummary/voxy.fal_model.html.md#voxy.fal_model.FalSpeechModel)(\*[, quality, model_id, tts, ...])   | fal.ai text-to-speech (through falaw) as a voxy backend.   |
|------------------------------------------------------------------------------------------------------|------------------------------------------------------------|

### *class* voxy.fal_model.FalSpeechModel(`*`, quality='balanced', model_id=None, tts=None, fetch=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

fal.ai text-to-speech (through falaw) as a voxy backend.

* **Parameters:**
  * **quality** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – falaw quality tier used to pick a model.
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A specific fal model (overrides `quality`).
  * **tts** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, **kw) -> falaw.Result` (tests inject a fake).
  * **fetch** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `url -> bytes` to download the result.

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'fal'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

Speech from fal; other keyword arguments go to the model (falaw’s `extra`).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)


# _autosummary/voxy.finetune.html.md

# voxy.finetune

Fine-tuning datasets from prepared clips: one export per training recipe.

`voxy.refprep.prepare_reference` leaves scored, transcribed clips and a
manifest; `export_dataset` writes the subset worth training on in the layout a
recipe expects:

- `ljspeech`: `wavs/{id}.wav` + `metadata.csv` (`id|text|text`, no header).
  Read by Coqui’s XTTS-v2 GPT fine-tuning (formatter `ljspeech`), StyleTTS2 and
  most community recipes (Chatterbox fine-tuning included).
- `f5tts`: `wavs/` + `metadata.csv` with an `audio_file|text` header and
  absolute paths, the input of `f5-tts_prepare_csv_wavs` then `f5-tts_finetune-cli`.

Plus `train.txt` / `eval.txt` (a deterministic split) for recipes that want one.
Commands to run each recipe on a rented GPU are in `finetune_commands`.

```pycon
>>> rows = [{"key": "clips/a.wav", "text": "Hi there.", "score": 0.9, "duration": 4.0},
...         {"key": "clips/b.wav", "text": "Noisy.", "score": 0.2, "duration": 3.0}]
>>> [r["key"] for r in select_clips(rows, min_score=0.5)]
['clips/a.wav']
```

### Functions

| [`export_dataset`](_autosummary/voxy.finetune.html.md#voxy.finetune.export_dataset)(manifest, samples, out_dir, \*)     | Write the training set to `out_dir` and return a summary.                        |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`finetune_commands`](_autosummary/voxy.finetune.html.md#voxy.finetune.finetune_commands)(backend, dataset_dir, \*[, ...]) | Shell commands to fine-tune `backend` on an exported dataset (run on a GPU box). |
| [`select_clips`](_autosummary/voxy.finetune.html.md#voxy.finetune.select_clips)(manifest, \*[, min_score, ...])       | Clips good enough to train on (score and length within bounds, some text).       |

### voxy.finetune.export_dataset(manifest, samples, out_dir, `*`, format='ljspeech', min_score=0.5, min_seconds=1.5, max_seconds=15.0, eval_fraction=0.05, latest_only=True)

Write the training set to `out_dir` and return a summary.

* **Parameters:**
  * **manifest** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]) – From `prepare_reference` (or `refprep.load_manifest`).
  * **samples** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – The store the clips are in (`key -> wav bytes`).
  * **format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – One of `FORMATS`.
  * **latest_only** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Train on each source’s latest run only (see `select_clips`).
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.finetune.finetune_commands(backend, dataset_dir, `*`, name='voice')

Shell commands to fine-tune `backend` on an exported dataset (run on a GPU box).

```pycon
>>> "f5-tts_finetune-cli" in finetune_commands("f5tts", "/data/ds")
True
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.finetune.select_clips(manifest, `*`, min_score=0.5, min_seconds=1.5, max_seconds=15.0, latest_only=True)

Clips good enough to train on (score and length within bounds, some text).

Entries without a numeric `score` or `duration`, a string `key` or `text`
(hand-added, or from an older voxy) are skipped. With `latest_only` (the default)
it picks from `refprep.latest_runs(manifest)`, so a source processed twice is
trained on once.

```pycon
>>> select_clips([{"key": "tape1.wav", "text": "x"}, {"score": 0.9}])
[]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]


# _autosummary/voxy.formant_singer.html.md

# voxy.formant_singer

A formant synthesiser that sings “la” on a list of notes: voices that belong to no one.

A zero-shot singing model learns a timbre from a sung prompt clip. When no consenting
singer is at hand (a default voice, a test, a demo), this makes one: glottal-like
harmonics shaped by /l/ then /a/ formants, a portamento between notes, a delayed
vibrato and a little breath noise. Because the clip is rendered from known notes,
its notes and words are exact by construction, which is what an SVS prompt needs.
It is buzzy, and words sung in it come out less clearly than with a real voice.

```pycon
>>> from voxy.score import notes_from_pitches
>>> samples = sing_la(notes_from_pitches([(60, 1)], bpm=120, start=0.1), sample_rate=8000)
>>> len(samples), float(abs(samples).max()) <= 1.0
(8000, True)
```

### Module Attributes

| [`SYNTH_VERSION`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.SYNTH_VERSION)     | Bump when the synthesis changes, so cached renders are made again.         |
|--------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`FORMANT_PRESETS`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.FORMANT_PRESETS)   | `(centre Hz, bandwidth Hz)` per formant, for /a/ and /l/, per preset.      |
| [`PORTAMENTO_S`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.PORTAMENTO_S)      | Glide between notes (time constant of a one-pole smoother, run both ways). |
| [`CONSONANT_S`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.CONSONANT_S)       | /l/ turns into /a/ over this long at each onset.                           |
| [`NYQUIST_MARGIN_HZ`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.NYQUIST_MARGIN_HZ) | Harmonics stop this far below Nyquist.                                     |

### Functions

| [`sing_la`](_autosummary/voxy.formant_singer.html.md#voxy.formant_singer.sing_la)(notes, \*[, sample_rate, preset, ...])   | Mono float32 samples of "la" sung on `notes` (silence before the first note, `tail_s` after the last), peaking at 0.8.   |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|

### voxy.formant_singer.CONSONANT_S *= 0.08*

/l/ turns into /a/ over this long at each onset.

### voxy.formant_singer.FORMANT_PRESETS *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Sequence](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[float](https://docs.python.org/3/builtins/functions.html#float), [float](https://docs.python.org/3/builtins/functions.html#float)]]]]* *= {'high': {'a': ((850, 80), (1220, 90), (2810, 120), (3800, 150), (4950, 200)), 'l': ((380, 60), (1100, 100), (2700, 150), (3700, 180), (4900, 220))}, 'low': {'a': ((730, 80), (1090, 90), (2440, 120), (3400, 150), (4500, 200)), 'l': ((360, 60), (1000, 100), (2500, 150), (3300, 180), (4400, 220))}}*

`(centre Hz, bandwidth Hz)` per formant, for /a/ and /l/, per preset.

### voxy.formant_singer.NYQUIST_MARGIN_HZ *= 200*

Harmonics stop this far below Nyquist.

### voxy.formant_singer.PORTAMENTO_S *= 0.035*

Glide between notes (time constant of a one-pole smoother, run both ways).

### voxy.formant_singer.SYNTH_VERSION *= 1*

Bump when the synthesis changes, so cached renders are made again.

### voxy.formant_singer.sing_la(notes, `*`, sample_rate=24000, preset='high', tail_s=0.4, seed=0)

Mono float32 samples of “la” sung on `notes` (silence before the first note,
`tail_s` after the last), peaking at 0.8.

* **Return type:**
  `ndarray`


# _autosummary/voxy.kokoro_model.html.md

# voxy.kokoro_model

Kokoro: a neutral local voice that needs no reference clip, no key and no GPU.

Kokoro-82M (weights Apache-2.0) through `kokoro-onnx` (MIT) speaks in 54 stock
voices (`af_heart`, `am_michael`, `bf_emma`, …) and runs faster than
realtime on a CPU. It runs in its own small environment, like the local cloners
(`voxy.local_clone`): `python -m voxy setup kokoro` builds it, and the model
files (about 354 MB) are fetched from the Hugging Face hub on first use into
`$VOXY_DATA_DIR/models/hf`, like every other local backend’s weights.

```pycon
>>> import voxy
>>> voxy.text_to_speech("Hello.", "bf_emma", backend="kokoro").save("hi.wav")
```

A voice’s first letter is its language (`a` American English, `b` British,
`f` French, …) and its second its gender; `lang` follows the voice unless
you pass one. The voice list is static (`KOKORO_VOICES`), so listing voices
needs no model.

On macOS it works from a fresh environment (kokoro-onnx 0.6.1 with phonemizer 3.6
and espeakng-loader 0.2.4, checked on arm64; the older pins, thorwhalen/voxy#61,
could not find espeak-ng’s data). If an environment built earlier still fails
there, delete `$VOXY_DATA_DIR/envs/kokoro` and run `python -m voxy setup kokoro`.

```pycon
>>> import numpy as np
>>> fake = lambda text, **kw: (np.full(800, 0.1, dtype=np.float32), 24000)
>>> speech = KokoroSpeechModel(generate=fake).synthesize("One. Two.", "bm_george")
>>> speech.backend, speech.voice, speech.sample_rate
('kokoro', 'bm_george', 24000)
```

### Module Attributes

| [`KOKORO_VOICES`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.KOKORO_VOICES)    | The voices in `voices-v1.0.bin`.                                       |
|-------------------------------------------------------------------|------------------------------------------------------------------------|
| [`KOKORO_LANGUAGES`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.KOKORO_LANGUAGES) | A voice name's first letter -> the language kokoro-onnx phonemizes in. |
| [`KOKORO_GENDERS`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.KOKORO_GENDERS)   | A voice name's second letter -> the voice's gender.                    |

### Functions

| [`parse_voice`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.parse_voice)(voice)   | `(language, gender)` of a stock voice, from its name's first two letters.   |
|-----------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`voice_info`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.voice_info)(voice)    | What a stock voice's name says about it.                                    |

### Classes

| [`KokoroSpeechModel`](_autosummary/voxy.kokoro_model.html.md#voxy.kokoro_model.KokoroSpeechModel)(\*[, voice, voices, ...])   | Kokoro-82M as a voxy backend (`params`: speed; lang, else the voice's).   |
|------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|

### voxy.kokoro_model.KOKORO_GENDERS *= {'f': 'female', 'm': 'male'}*

A voice name’s second letter -> the voice’s gender.

### voxy.kokoro_model.KOKORO_LANGUAGES *= {'a': 'en-us', 'b': 'en-gb', 'e': 'es', 'f': 'fr-fr', 'h': 'hi', 'i': 'it', 'j': 'ja', 'p': 'pt-br', 'z': 'cmn'}*

A voice name’s first letter -> the language kokoro-onnx phonemizes in.

### voxy.kokoro_model.KOKORO_VOICES *= ('af_alloy', 'af_aoede', 'af_bella', 'af_heart', 'af_jessica', 'af_kore', 'af_nicole', 'af_nova', 'af_river', 'af_sarah', 'af_sky', 'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'am_santa', 'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily', 'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis', 'ef_dora', 'em_alex', 'em_santa', 'ff_siwis', 'hf_alpha', 'hf_beta', 'hm_omega', 'hm_psi', 'if_sara', 'im_nicola', 'jf_alpha', 'jf_gongitsune', 'jf_nezumi', 'jf_tebukuro', 'jm_kumo', 'pf_dora', 'pm_alex', 'pm_santa', 'zf_xiaobei', 'zf_xiaoni', 'zf_xiaoxiao', 'zf_xiaoyi', 'zm_yunjian', 'zm_yunxi', 'zm_yunxia', 'zm_yunyang')*

The voices in `voices-v1.0.bin`.

### *class* voxy.kokoro_model.KokoroSpeechModel(`*`, voice=None, voices=('af_alloy', 'af_aoede', 'af_bella', 'af_heart', 'af_jessica', 'af_kore', 'af_nicole', 'af_nova', 'af_river', 'af_sarah', 'af_sky', 'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'am_santa', 'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily', 'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis', 'ef_dora', 'em_alex', 'em_santa', 'ff_siwis', 'hf_alpha', 'hf_beta', 'hm_omega', 'hm_psi', 'if_sara', 'im_nicola', 'jf_alpha', 'jf_gongitsune', 'jf_nezumi', 'jf_tebukuro', 'jm_kumo', 'pf_dora', 'pm_alex', 'pm_santa', 'zf_xiaobei', 'zf_xiaoni', 'zf_xiaoxiao', 'zf_xiaoyi', 'zm_yunjian', 'zm_yunxi', 'zm_yunxia', 'zm_yunyang'), generate=None, device='cpu', \*\*kwargs)

Bases: [`LocalSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalSpeechModel)

Kokoro-82M as a voxy backend (`params`: speed; lang, else the voice’s).

* **Parameters:**
  * **voice** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Default stock voice (else `$VOXY_KOKORO_VOICE`, else ‘af_heart’).
  * **voices** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The voices the model accepts (default `KOKORO_VOICES`). For a
    newer voices file, also pass `init={'voices_file': ..., 'revision': ...}`;
    names must start with a known language letter (`KOKORO_LANGUAGES`).
  * **generate** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The model call (default: the worker, see `LocalSpeechModel`).
  * **device** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Only ‘cpu’ (kokoro-onnx runs on onnxruntime’s CPU provider).
  * **\*\*kwargs** – The other `LocalSpeechModel` options (threads, rootdir, …).

#### list_voices()

The stock voices (no model needed).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

#### synthesize(text, voice=None, `*`, lang=None, \*\*params)

Speak `text` in a stock `voice`, in `lang` (default: the voice’s).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.kokoro_model.parse_voice(voice)

`(language, gender)` of a stock voice, from its name’s first two letters.

```pycon
>>> parse_voice("bf_emma")
('en-gb', 'female')
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.kokoro_model.voice_info(voice)

What a stock voice’s name says about it.

```pycon
>>> voice_info("am_michael").labels
{'language': 'en-us', 'gender': 'male'}
```

* **Return type:**
  [`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)


# _autosummary/voxy.language.html.md

# voxy.language

Say the language once, and have each engine get it in its own option.

Engines disagree on how a caller pins the language of a take: Seed Speech on fal takes
`language`, ElevenLabs’ newer models take `language_code`, Qwen3-TTS takes
`language` spelled out (“English”), OpenAI’s voices take none. Left unset, an engine
that detects the language per request can flip: an English sentence carrying a year and
two percentages came back read in Tagalog. So the caller says `language="en"` once
(`voxy.text_to_speech(..., language="en")`) and this module maps it, by backend and
model id, the way `voxy.direction` maps delivery directions. A model nobody registered
gets `language` passed through unchanged, as before this seam existed. A new model only
needs [`register_language_option()`](_autosummary/voxy.language.html.md#voxy.language.register_language_option).

```pycon
>>> language_option("fal", "fal-ai/bytedance/seed-speech/tts/v2")
LanguageOption(param='language', detects=True, to_value=None)
>>> language_options("elevenlabs", "eleven_flash_v2_5", "en")
{'language_code': 'en'}
>>> language_options("elevenlabs", "eleven_multilingual_v2", "en")  # takes none: nothing sent
{}
>>> language_options("qwen3tts", None, "fr")
{'language': 'French'}
>>> language_options("someone-new", None, "de")  # unregistered: passed through
{'language': 'de'}
```

### Module Attributes

| [`PASSTHROUGH`](_autosummary/voxy.language.html.md#voxy.language.PASSTHROUGH)    | `language` passed through as given.                                        |
|-----------------------------------------------------------------|----------------------------------------------------------------------------|
| [`LANGUAGE_NAMES`](_autosummary/voxy.language.html.md#voxy.language.LANGUAGE_NAMES) | ISO 639-1 codes to the English names some models want ("en" -> "English"). |

### Functions

| [`language_name`](_autosummary/voxy.language.html.md#voxy.language.language_name)(code)                           | 'English' for 'en' (and 'en-US'); anything else unchanged.                                                                                                                                          |
|------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`language_option`](_autosummary/voxy.language.html.md#voxy.language.language_option)(backend[, model_id])          | The language option of `backend`'s model `model_id`: the registered one, else [`PASSTHROUGH`](_autosummary/voxy.language.html.md#voxy.language.PASSTHROUGH) (`language` sent as given, as before this seam existed). |
| [`language_options`](_autosummary/voxy.language.html.md#voxy.language.language_options)(backend, model_id, language) | The synthesis options that pin `language` on this model: `{}` when no language is asked or the model takes none.                                                                                    |
| [`options_for`](_autosummary/voxy.language.html.md#voxy.language.options_for)(option, language)                 | The synthesis options `option` sends for `language` (`{}` for none).                                                                                                                                |
| [`register_language_option`](_autosummary/voxy.language.html.md#voxy.language.register_language_option)(backend, ...)        | Declare how `backend`'s models matching `model_glob` take a language (checked before the ones already registered).                                                                                  |

### Classes

| [`LanguageOption`](_autosummary/voxy.language.html.md#voxy.language.LanguageOption)([param, detects, to_value])   | How a model takes a language.   |
|-----------------------------------------------------------------------------------------------|---------------------------------|

### Exceptions

| [`LanguageIgnoredWarning`](_autosummary/voxy.language.html.md#voxy.language.LanguageIgnoredWarning)   | `language=` asked of a model that takes no language option (dropped).   |
|---------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`LanguageUnsetWarning`](_autosummary/voxy.language.html.md#voxy.language.LanguageUnsetWarning)     | No `language=` on a model that guesses the language of each request.    |

### voxy.language.LANGUAGE_NAMES *= {'de': 'German', 'en': 'English', 'es': 'Spanish', 'fr': 'French', 'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'pt': 'Portuguese', 'ru': 'Russian', 'zh': 'Chinese'}*

ISO 639-1 codes to the English names some models want (“en” -> “English”).

### *exception* voxy.language.LanguageIgnoredWarning

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

`language=` asked of a model that takes no language option (dropped).

### *class* voxy.language.LanguageOption(param=None, detects=False, to_value=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

How a model takes a language.

`param`: the synthesis option that pins the language (`None`: the model takes
none, so a requested language is dropped, with a warning). `detects`: the model
guesses the language per request when it is not pinned, so an unpinned call can
come back in the wrong language. `to_value`: turns the caller’s code (‘en’) into
what the model wants (‘English’); `None` sends it as given.

### *exception* voxy.language.LanguageUnsetWarning

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

No `language=` on a model that guesses the language of each request.

### voxy.language.PASSTHROUGH *= LanguageOption(param='language', detects=False, to_value=None)*

`language` passed through as given.

* **Type:**
  What a model nobody registered gets

### voxy.language.language_name(code)

‘English’ for ‘en’ (and ‘en-US’); anything else unchanged.

```pycon
>>> language_name("en-US"), language_name("English")
('English', 'English')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.language.language_option(backend, model_id=None)

The language option of `backend`’s model `model_id`: the registered one, else
[`PASSTHROUGH`](_autosummary/voxy.language.html.md#voxy.language.PASSTHROUGH) (`language` sent as given, as before this seam existed).

```pycon
>>> language_option("elevenlabs", "eleven_multilingual_v2").param is None
True
```

* **Return type:**
  [`LanguageOption`](_autosummary/voxy.language.html.md#voxy.language.LanguageOption)

### voxy.language.language_options(backend, model_id, language)

The synthesis options that pin `language` on this model: `{}` when no
language is asked or the model takes none.

```pycon
>>> language_options("fal", "fal-ai/bytedance/seed-speech/tts/v2", "en")
{'language': 'en'}
>>> language_options("fal", "fal-ai/bytedance/seed-speech/tts/v2", None)
{}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.language.options_for(option, language)

The synthesis options `option` sends for `language` (`{}` for none).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.language.register_language_option(backend, model_glob, option)

Declare how `backend`’s models matching `model_glob` take a language
(checked before the ones already registered).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/voxy.lexique.html.md

# voxy.lexique

French heteronyms derived from Lexique, to merge under voxy’s hand-made table.

Lexique (New, Pallier et al., [http://www.lexique.org](http://www.lexique.org)) lists about 140 000 French
word forms with their pronunciation, lemma, part of speech and frequency. Its
homographs that are not homophones (*est* /ɛ/ or /ɛst/, *couvent* /kuv/ or /kuvɑ̃/,
*président*…) are words a speech model can misread. voxy ships a short hand-made
table (`voxy.pronounce.heteronym_readings`) and no Lexique data, so derive more
from your own copy and let the hand-made readings win:

```pycon
>>> from voxy.lexique import lexique_heteronyms
>>> from voxy.pronounce import heteronym_readings
>>> derived = lexique_heteronyms("Lexique383.tsv", min_frequency=1)
>>> table = {**derived, **heteronym_readings("fr")}
>>> derived["couvent"]
{'noun': 'kuvɑ̃', 'verb': 'kuv'}
```

The derived table is not complete. Lexique stores one pronunciation per spelling,
part of speech and lemma, and no liaison or variant readings, so heteronyms that
differ only there are missing from it: *tous*, *os*, *six*, *dix*, *christ*,
*lacs*, *fait*. It extends the hand-made table; it does not replace it.

The result has the shape `voxy.pronounce` takes (`{word: {reading name: IPA}}`,
IPA in the symbols of its phoneme model). Pronunciations that differ only by
Lexique’s transcription noise are one reading and its variants (`verb~e`); a
reading is named by its part of speech, with the names of
`voxy.speechtext.FRENCH_READING_NAMES`, or by its lemma when two readings share a
part of speech:

```pycon
>>> rows = [
...     {"ortho": "est", "phon": "E", "lemme": "être", "cgram": "AUX", "freqfilms2": "100", "freqlivres": "90"},
...     {"ortho": "est", "phon": "e", "lemme": "être", "cgram": "VER", "freqfilms2": "9", "freqlivres": "9"},
...     {"ortho": "est", "phon": "Est", "lemme": "est", "cgram": "NOM", "freqfilms2": "20", "freqlivres": "30"},
...     {"ortho": "chat", "phon": "Sa", "lemme": "chat", "cgram": "NOM", "freqfilms2": "40", "freqlivres": "30"},
... ]
>>> heteronyms_from_rows(rows)
{'est': {'verb': 'ɛ', 'verb~e': 'e', 'noun': 'ɛst'}}
```

### Module Attributes

| [`LEXIQUE_TO_IPA`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEXIQUE_TO_IPA)             | Lexique's phonetic code -> IPA in the vocabulary of voxy's phoneme model (`facebook/wav2vec2-lv-60-espeak-cv-ft`); Lexique's other letters are that IPA.                                                                                             |
|-----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`TRANSCRIPTION_NOISE`](_autosummary/voxy.lexique.html.md#voxy.lexique.TRANSCRIPTION_NOISE)        | two pronunciations equal after this are one reading (open/closed vowels, schwa).                                                                                                                                                                     |
| [`LEXIQUE_TO_UPOS`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEXIQUE_TO_UPOS)            | Lexique's part of speech (`cgram`, whole or before its `:`) -> universal POS.                                                                                                                                                                        |
| [`LEXIQUE_POS_NAMES`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEXIQUE_POS_NAMES)          | Lexique's part of speech -> a reading name (`voxy.speechtext.FRENCH_READING_NAMES`).                                                                                                                                                                 |
| [`VERB_NAME`](_autosummary/voxy.lexique.html.md#voxy.lexique.VERB_NAME)                  | A pronunciation with a verb row is named `verb` when its heaviest part of speech is one of these: Lexique tags some verb forms as nouns or adjectives too (*violent*, *insolent*), while an adverb (*plus*) is genuinely heavier than its verb rows. |
| [`UNTAGGED_NAME`](_autosummary/voxy.lexique.html.md#voxy.lexique.UNTAGGED_NAME)              | The name of a reading whose part of speech Lexique leaves empty.                                                                                                                                                                                     |
| [`ORTHO`](_autosummary/voxy.lexique.html.md#voxy.lexique.ORTHO)                      | Columns read from a Lexique 3 file.                                                                                                                                                                                                                  |
| [`PHON`](_autosummary/voxy.lexique.html.md#voxy.lexique.PHON)                       | Columns read from a Lexique 3 file.                                                                                                                                                                                                                  |
| [`LEMMA`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEMMA)                      | Columns read from a Lexique 3 file.                                                                                                                                                                                                                  |
| [`CGRAM`](_autosummary/voxy.lexique.html.md#voxy.lexique.CGRAM)                      | Columns read from a Lexique 3 file.                                                                                                                                                                                                                  |
| [`LEXIQUE_CACHE_KIND`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEXIQUE_CACHE_KIND)         | Folder (under voxy's cache) of derived tables, one JSON file per file and arguments.                                                                                                                                                                 |
| [`CACHE_KEY_CHARS`](_autosummary/voxy.lexique.html.md#voxy.lexique.CACHE_KEY_CHARS)            | no collision among a user's tables).                                                                                                                                                                                                                 |
| [`LEXIQUE_DERIVATION_VERSION`](_autosummary/voxy.lexique.html.md#voxy.lexique.LEXIQUE_DERIVATION_VERSION) | Bump when the derivation's rules change, so cached tables are derived afresh.                                                                                                                                                                        |

### Functions

| [`cached_lexique_heteronyms`](_autosummary/voxy.lexique.html.md#voxy.lexique.cached_lexique_heteronyms)(path, \*[, cache, ...])   | [`lexique_heteronyms()`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_heteronyms), derived once and kept in `cache` (default [`lexique_cache()`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_cache)), rebuilt when the file, the arguments or the derivation rules (`LEXIQUE_DERIVATION_VERSION`) change, or when the entry is unreadable.   |
|------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`heteronyms_from_rows`](_autosummary/voxy.lexique.html.md#voxy.lexique.heteronyms_from_rows)(rows, \*[, ...])               | `{word: {reading name: IPA}}` for the spellings Lexique reads in more than one way.                                                                                                                                                                                                                                        |
| [`lexique_cache`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_cache)(\*[, cache_dir])                      | Derived tables as JSON files, `<key>.json` under `cache_dir` (default: `voxy_cache_dir("lexique")`): derived from your Lexique copy, so never in a repo.                                                                                                                                                                   |
| [`lexique_heteronyms`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_heteronyms)(path, \*[, min_frequency, ...])  | The heteronyms of a Lexique 3 file (tab-separated, e.g. `Lexique383.tsv`), as [`heteronyms_from_rows()`](_autosummary/voxy.lexique.html.md#voxy.lexique.heteronyms_from_rows) derives them.                                                                                                                                                        |
| [`lexique_to_ipa`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_to_ipa)(phon, \*[, symbols])                 | A Lexique pronunciation in IPA.                                                                                                                                                                                                                                                                                            |
| [`phon_key`](_autosummary/voxy.lexique.html.md#voxy.lexique.phon_key)(phon, \*[, noise])                         | What a Lexique pronunciation is compared as, transcription noise removed.                                                                                                                                                                                                                                                  |

### voxy.lexique.CACHE_KEY_CHARS *= 16*

no collision among a user’s tables).

* **Type:**
  Hex characters of a cache key (64 bits

### voxy.lexique.CGRAM *= 'cgram'*

Columns read from a Lexique 3 file.

### voxy.lexique.LEMMA *= 'lemme'*

Columns read from a Lexique 3 file.

### voxy.lexique.LEXIQUE_CACHE_KIND *= 'lexique'*

Folder (under voxy’s cache) of derived tables, one JSON file per file and arguments.

### voxy.lexique.LEXIQUE_DERIVATION_VERSION *= 1*

Bump when the derivation’s rules change, so cached tables are derived afresh.

### voxy.lexique.LEXIQUE_POS_NAMES *= {'ADJ': 'adjective', 'ADJ:dem': 'det', 'ADJ:ind': 'det', 'ADJ:int': 'det', 'ADJ:num': 'numeral', 'ADJ:pos': 'det', 'ADV': 'adverb', 'ART': 'det', 'AUX': 'verb', 'CON': 'conjunction', 'NOM': 'noun', 'ONO': 'interjection', 'PRE': 'preposition', 'PRO': 'pronoun', 'VER': 'verb'}*

Lexique’s part of speech -> a reading name (`voxy.speechtext.FRENCH_READING_NAMES`).

### voxy.lexique.LEXIQUE_TO_IPA *= {'1': 'œ̃', '2': 'ø', '5': 'ɛ̃', '8': 'y', '9': 'œ', '@': 'ɑ̃', 'E': 'ɛ', 'G': 'ŋ', 'N': 'ɲ', 'O': 'ɔ', 'R': 'ʁ', 'S': 'ʃ', 'Z': 'ʒ', 'g': 'ɡ', '§': 'ɔ̃', '°': 'ə'}*

Lexique’s phonetic code -> IPA in the vocabulary of voxy’s phoneme model
(`facebook/wav2vec2-lv-60-espeak-cv-ft`); Lexique’s other letters are that IPA.

### voxy.lexique.LEXIQUE_TO_UPOS *= {'ADJ': 'ADJ', 'ADJ:dem': 'DET', 'ADJ:ind': 'DET', 'ADJ:int': 'DET', 'ADJ:num': 'NUM', 'ADJ:pos': 'DET', 'ADV': 'ADV', 'ART': 'DET', 'AUX': 'AUX', 'CON': 'CCONJ', 'NOM': 'NOUN', 'ONO': 'INTJ', 'PRE': 'ADP', 'PRO': 'PRON', 'VER': 'VERB'}*

Lexique’s part of speech (`cgram`, whole or before its `:`) -> universal POS.

### voxy.lexique.ORTHO *= 'ortho'*

Columns read from a Lexique 3 file.

### voxy.lexique.PHON *= 'phon'*

Columns read from a Lexique 3 file.

### voxy.lexique.TRANSCRIPTION_NOISE *= {'8': 'y', '9': '2', 'E': 'e', 'O': 'o', '°': ''}*

two
pronunciations equal after this are one reading (open/closed vowels, schwa).

* **Type:**
  Lexique letters it writes inconsistently -> the letter they are compared as

### voxy.lexique.UNTAGGED_NAME *= 'word'*

The name of a reading whose part of speech Lexique leaves empty.

### voxy.lexique.VERB_NAME *= 'verb'*

A pronunciation with a verb row is named `verb` when its heaviest part of speech
is one of these: Lexique tags some verb forms as nouns or adjectives too (*violent*,
*insolent*), while an adverb (*plus*) is genuinely heavier than its verb rows.

### voxy.lexique.cached_lexique_heteronyms(path, `*`, cache=None, min_frequency=0.0, pos_names={'ADJ': 'adjective', 'ADJ:dem': 'det', 'ADJ:ind': 'det', 'ADJ:int': 'det', 'ADJ:num': 'numeral', 'ADJ:pos': 'det', 'ADV': 'adverb', 'ART': 'det', 'AUX': 'verb', 'CON': 'conjunction', 'NOM': 'noun', 'ONO': 'interjection', 'PRE': 'preposition', 'PRO': 'pronoun', 'VER': 'verb'}, symbols={'1': 'œ̃', '2': 'ø', '5': 'ɛ̃', '8': 'y', '9': 'œ', '@': 'ɑ̃', 'E': 'ɛ', 'G': 'ŋ', 'N': 'ɲ', 'O': 'ɔ', 'R': 'ʁ', 'S': 'ʃ', 'Z': 'ʒ', 'g': 'ɡ', '§': 'ɔ̃', '°': 'ə'}, noise={'8': 'y', '9': '2', 'E': 'e', 'O': 'o', '°': ''})

[`lexique_heteronyms()`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_heteronyms), derived once and kept in `cache` (default
[`lexique_cache()`](_autosummary/voxy.lexique.html.md#voxy.lexique.lexique_cache)), rebuilt when the file, the arguments or the derivation
rules (`LEXIQUE_DERIVATION_VERSION`) change, or when the entry is unreadable.
Returns a copy, so changing it never changes what later calls get.

```pycon
>>> import tempfile, pathlib
>>> tsv = pathlib.Path(tempfile.mkdtemp()) / "Lexique383.tsv"
>>> _ = tsv.write_text("ortho\tphon\tlemme\tcgram\tfreqfilms2\tfreqlivres\n"
...                    "est\te\têtre\tVER\t9\t9\nest\tEst\test\tNOM\t1\t1\n")
>>> cache = {}
>>> cached_lexique_heteronyms(tsv, cache=cache) == lexique_heteronyms(tsv), len(cache)
(True, 1)
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.lexique.heteronyms_from_rows(rows, `*`, min_frequency=0.0, pos_names={'ADJ': 'adjective', 'ADJ:dem': 'det', 'ADJ:ind': 'det', 'ADJ:int': 'det', 'ADJ:num': 'numeral', 'ADJ:pos': 'det', 'ADV': 'adverb', 'ART': 'det', 'AUX': 'verb', 'CON': 'conjunction', 'NOM': 'noun', 'ONO': 'interjection', 'PRE': 'preposition', 'PRO': 'pronoun', 'VER': 'verb'}, symbols={'1': 'œ̃', '2': 'ø', '5': 'ɛ̃', '8': 'y', '9': 'œ', '@': 'ɑ̃', 'E': 'ɛ', 'G': 'ŋ', 'N': 'ɲ', 'O': 'ɔ', 'R': 'ʁ', 'S': 'ʃ', 'Z': 'ʒ', 'g': 'ɡ', '§': 'ɔ̃', '°': 'ə'}, noise={'8': 'y', '9': '2', 'E': 'e', 'O': 'o', '°': ''})

`{word: {reading name: IPA}}` for the spellings Lexique reads in more than one way.

Pronunciations equal under [`phon_key()`](_autosummary/voxy.lexique.html.md#voxy.lexique.phon_key) are one reading, its heaviest
pronunciation the reading and the others `<name>~<IPA>` variants. Readings come
heaviest first (weight: the sum of their rows’ frequencies) and are named by their
heaviest part of speech (`verb` if any row is a verb); readings that share one
are named by lemma, or `<pos>:<IPA>` when their lemmas coincide too. Words whose
heaviest reading is under `min_frequency` (per million) are left out.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.lexique.lexique_cache(`*`, cache_dir=None)

Derived tables as JSON files, `<key>.json` under `cache_dir` (default:
`voxy_cache_dir("lexique")`): derived from your Lexique copy, so never in a repo.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.lexique.lexique_heteronyms(path, `*`, min_frequency=0.0, pos_names={'ADJ': 'adjective', 'ADJ:dem': 'det', 'ADJ:ind': 'det', 'ADJ:int': 'det', 'ADJ:num': 'numeral', 'ADJ:pos': 'det', 'ADV': 'adverb', 'ART': 'det', 'AUX': 'verb', 'CON': 'conjunction', 'NOM': 'noun', 'ONO': 'interjection', 'PRE': 'preposition', 'PRO': 'pronoun', 'VER': 'verb'}, symbols={'1': 'œ̃', '2': 'ø', '5': 'ɛ̃', '8': 'y', '9': 'œ', '@': 'ɑ̃', 'E': 'ɛ', 'G': 'ŋ', 'N': 'ɲ', 'O': 'ɔ', 'R': 'ʁ', 'S': 'ʃ', 'Z': 'ʒ', 'g': 'ɡ', '§': 'ɔ̃', '°': 'ə'}, noise={'8': 'y', '9': '2', 'E': 'e', 'O': 'o', '°': ''})

The heteronyms of a Lexique 3 file (tab-separated, e.g. `Lexique383.tsv`), as
[`heteronyms_from_rows()`](_autosummary/voxy.lexique.html.md#voxy.lexique.heteronyms_from_rows) derives them.

Raises `ValueError` if the file lacks one of `REQUIRED_COLUMNS`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.lexique.lexique_to_ipa(phon, `*`, symbols={'1': 'œ̃', '2': 'ø', '5': 'ɛ̃', '8': 'y', '9': 'œ', '@': 'ɑ̃', 'E': 'ɛ', 'G': 'ŋ', 'N': 'ɲ', 'O': 'ɔ', 'R': 'ʁ', 'S': 'ʃ', 'Z': 'ʒ', 'g': 'ɡ', '§': 'ɔ̃', '°': 'ə'})

A Lexique pronunciation in IPA.

```pycon
>>> lexique_to_ipa("kuv@"), lexique_to_ipa("pRezid@"), lexique_to_ipa("Est")
('kuvɑ̃', 'pʁezidɑ̃', 'ɛst')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.lexique.phon_key(phon, `*`, noise={'8': 'y', '9': '2', 'E': 'e', 'O': 'o', '°': ''})

What a Lexique pronunciation is compared as, transcription noise removed.

```pycon
>>> phon_key("vjOl°"), phon_key("vjol")
('vjol', 'vjol')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/voxy.library.html.md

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

| [`add_character`](_autosummary/voxy.library.html.md#voxy.library.add_character)(name, \*, voice, backend[, ...])    | Save a character: a backend's stock `voice` plus the acting `direction` that makes it someone, so `text_to_speech(text, voice=name)` applies both.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`clone_from_samples`](_autosummary/voxy.library.html.md#voxy.library.clone_from_samples)(name, \*[, model, ...])        | Clone the voice `name` from its stored samples and save the profile.                                                                                 |
| [`design_from_description`](_autosummary/voxy.library.html.md#voxy.library.design_from_description)(name, description, \*)    | Design a new voice from a text `description` and save it as `name`.                                                                                  |
| [`find_voice`](_autosummary/voxy.library.html.md#voxy.library.find_voice)(name, \*[, voices])                    | The library key of the voice called `name` (case-insensitive, aliases too).                                                                          |
| [`load_voice`](_autosummary/voxy.library.html.md#voxy.library.load_voice)(name, \*[, model_type, voices])        | The saved `model_type` profile of the voice called `name` (or an alias).                                                                             |
| [`profile_from_record`](_autosummary/voxy.library.html.md#voxy.library.profile_from_record)(record[, model_type, prefer]) | The record's saved `model_type` profile.                                                                                                             |
| [`profile_to_dict`](_autosummary/voxy.library.html.md#voxy.library.profile_to_dict)(profile)                          | A JSON-ready dict of `profile`; refuses segments that aren't plain data.                                                                             |
| [`save_voice`](_autosummary/voxy.library.html.md#voxy.library.save_voice)(name, profile, \*[, voices])           | Save `profile` under `name` (merged into any existing record) and return the record.                                                                 |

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
record fields work as for [`save_voice()`](_autosummary/voxy.library.html.md#voxy.library.save_voice); a name already used by a voice that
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
  * **model** ([`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A speech model; defaults to `create_speech_model(model_type)`.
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
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.design_from_description(name, description, `*`, preview=None, model=None, model_type='elevenlabs', voices=None, record_fields=None, overwrite=False, \*\*design_kwargs)

Design a new voice from a text `description` and save it as `name`.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Library name for the voice.
  * **description** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What it sounds like (age, accent, tone, pace, character).
  * **preview** – The chosen preview (or its id) from the model’s
    `design_voice_previews`; if omitted, the first generated one.
  * **model** ([`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A speech model that can design voices (default: `model_type`’s).
  * **record_fields** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Extra fields for the voice record (aliases…).
  * **overwrite** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace an existing profile of this backend for `name`
    (otherwise refused before any paid call).
  * **\*\*design_kwargs** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Passed to `model.design_voice` (`labels=`, `seed=`…).
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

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
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.library.profile_from_record(record, model_type=None, `*`, prefer=None)

The record’s saved `model_type` profile.

With `model_type=None`: the `prefer` profile if the record has one, else
the record’s `default_backend`, else its first.

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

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


# _autosummary/voxy.local_clone.html.md

# voxy.local_clone

Local voice cloning: speak any text in a voice learned from a short reference clip.

Each backend here (F5-TTS, Chatterbox, XTTS-v2, …) is a model that runs on your
own machine, CPU included. A *voice* is a reference: a clean clip of the speaker
plus its transcript, as a `VoiceProfile` whose segment is plain data
(`{"ref_audio": path, "ref_text": text}`), so it can be saved in the voice
library and reused by every local backend.

```pycon
>>> import voxy
>>> model = voxy.create_speech_model("f5tts")
>>> voice = model.clone_voice("ref.wav", "What the clip says.")
>>> model.synthesize(chapter_text, voice, nfe_step=32).save("ch1.wav")
```

Long text is split into paragraphs and sentence-packed chunks (`voxy.textsplit`),
each chunk is synthesized, trimmed of edge silence, and joined with `gap_ms` of
pause (`paragraph_gap_ms` between paragraphs).

`LocalSpeechModel` holds what every local model shares (chunking, joining, the
worker); `LocalCloneSpeechModel` adds reference voices. A local model with stock
voices (`voxy.kokoro_model`) subclasses `LocalSpeechModel` directly.

Seams (keyword arguments of every model):

- `generate(text, **voice_request, **params) -> (samples, sample_rate)`: the
  model call (`voice_request` is `ref_audio`/`ref_text` for a cloner, `voice`
  for kokoro). Default: a `voxy.worker.Worker` running the backend’s adapter in its
  own environment (built on first use under `$VOXY_DATA_DIR/envs`). Tests inject a fake.
- `chunker(text) -> [[chunk, ...], ...]`: default `split_text` at the backend’s
  `max_chars`.

```pycon
>>> import numpy as np
>>> fake = lambda text, **kw: (np.full(800, 0.1, dtype=np.float32), 8000)
>>> model = LocalCloneSpeechModel("f5tts", generate=fake)
>>> voice = reference_profile("ref.wav", "Hello there.", backend="f5tts")
>>> speech = model.synthesize("One. Two.\n\nThree.", voice)
>>> speech.format, speech.sample_rate, speech.backend
('wav', 8000, 'f5tts')
```

### Module Attributes

| [`LocalCloneBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneBackend)                                | The old name of `LocalBackend`; kept for compatibility, remove after the next release.   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| [`BUILTIN_BACKEND_MODULES`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.BUILTIN_BACKEND_MODULES)                          | Modules that register a built-in local backend when imported.                            |
| [`register_local_clone_backend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.register_local_clone_backend)(backend, \*[, ...]) | The old name of `register_local_backend`; remove after the next release.                 |

### Functions

| [`local_backends`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.local_backends)()                                  | Every local backend (cloners and stock-voice models), by name.                                                                                        |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`reference_profile`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.reference_profile)(ref_audio, ref_text, \*[, ...]) | A voice for local backends: a reference clip (or clips) and what it says.                                                                             |
| [`register_local_backend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.register_local_backend)(backend, \*[, replace])    | Add a local backend description (`replace=False`: keep one already there, as built-in modules do, so a user's own registration under that name wins). |
| [`register_local_clone_backend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.register_local_clone_backend)(backend, \*[, ...])  | The old name of `register_local_backend`; remove after the next release.                                                                              |

### Classes

| [`ChatterboxSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.ChatterboxSpeechModel)([backend, generate, ...])   | Chatterbox: expressive zero-shot cloning (`variant='original'|'turbo'`).                  |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| [`DesignPreview`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.DesignPreview)(seed, audio, text, ...)             | One candidate voice from `design_voice_previews`: listen, then pick.                      |
| [`F5TTSSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.F5TTSSpeechModel)([backend, generate, ...])        | F5-TTS: flow-matching zero-shot cloning (`params`: nfe_step, cfg_strength, speed...).     |
| [`LocalBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalBackend)(name, env[, init, params, ...])      | What voxy knows about one local model (a cloner, or one with stock voices).               |
| [`LocalCloneBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneBackend)                                 | The old name of `LocalBackend`; kept for compatibility, remove after the next release.    |
| [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)([backend, generate, ...])   | A local voice-cloning model: its voices are reference clips (`clone_voice`).              |
| [`LocalSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalSpeechModel)([backend, generate, ...])        | A model running on this machine, in its own environment, as a voxy backend.               |
| [`Qwen3TTSSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.Qwen3TTSSpeechModel)(\*args[, design])             | Qwen3-TTS: stable cloning (`init`: model_id 1.7B or 0.6B) and local voice design.         |
| [`VoxCPMSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.VoxCPMSpeechModel)([backend, generate, ...])       | VoxCPM2: high-similarity cloning (`params`: cfg_value, inference_timesteps, prompt_mode). |
| [`WorkerGenerate`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.WorkerGenerate)(backend, \*[, init, threads, ...]) | The default `generate`: the backend's adapter in its own environment.                     |
| [`XTTSSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.XTTSSpeechModel)(\*args[, accept_licence])         | XTTS-v2 through coqui-tts (weights under the non-commercial Coqui licence).               |

### voxy.local_clone.BUILTIN_BACKEND_MODULES *= ('voxy.kokoro_model',)*

Modules that register a built-in local backend when imported.

### *class* voxy.local_clone.ChatterboxSpeechModel(backend=None, `*`, generate=None, chunker=None, text_prep=None, gap_ms=250, paragraph_gap_ms=700, trim=True, threads=None, rootdir=None, auto_setup=True, env_vars=None, device='cpu', init=None, \*\*init_kwargs)

Bases: [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)

Chatterbox: expressive zero-shot cloning (`variant='original'|'turbo'`).

### *class* voxy.local_clone.DesignPreview(seed, audio, text, sample_rate, description)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One candidate voice from `design_voice_previews`: listen, then pick.

#### save(path)

Write the clip to `path` (to audition it).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### *class* voxy.local_clone.F5TTSSpeechModel(backend=None, `*`, generate=None, chunker=None, text_prep=None, gap_ms=250, paragraph_gap_ms=700, trim=True, threads=None, rootdir=None, auto_setup=True, env_vars=None, device='cpu', init=None, \*\*init_kwargs)

Bases: [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)

F5-TTS: flow-matching zero-shot cloning (`params`: nfe_step, cfg_strength, speed…).

### *class* voxy.local_clone.LocalBackend(name, env, init=dict(), params=dict(), max_chars=300, licence='', notes='', clones=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What voxy knows about one local model (a cloner, or one with stock voices).

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Registry name (also the adapter’s name, `workers/{name}_adapter.py`).
  * **env** ([`EnvSpec`](_autosummary/voxy.envs.html.md#voxy.envs.EnvSpec)) – The environment it runs in.
  * **init** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Default keyword arguments of the adapter’s `load` (model variant,
    checkpoint, device); override per model with `init=` or `**init`.
  * **params** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Documented synthesis parameters and their defaults (pass any of
    them to `synthesize`; the diagnosis grid sweeps them).
  * **max_chars** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Chunk size for long text.
  * **licence** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Code and weights licences (flag non-commercial ones).
  * **notes** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – One line on strengths and caveats.
  * **clones** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – True for a model whose voices are reference clips; False for one
    with stock voices (kokoro).

### voxy.local_clone.LocalCloneBackend

The old name of `LocalBackend`; kept for compatibility, remove after the next release.

### *class* voxy.local_clone.LocalCloneSpeechModel(backend=None, `*`, generate=None, chunker=None, text_prep=None, gap_ms=250, paragraph_gap_ms=700, trim=True, threads=None, rootdir=None, auto_setup=True, env_vars=None, device='cpu', init=None, \*\*init_kwargs)

Bases: [`LocalSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalSpeechModel)

A local voice-cloning model: its voices are reference clips (`clone_voice`).

#### clone_voice(audio_input, transcript=None, speaker_id=0, \*\*metadata)

A reference voice from a clip (path, or WAV bytes) and its transcript.

Without `transcript` the clip is transcribed locally (`voxy.refprep`).

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

### *class* voxy.local_clone.LocalSpeechModel(backend=None, `*`, generate=None, chunker=None, text_prep=None, gap_ms=250, paragraph_gap_ms=700, trim=True, threads=None, rootdir=None, auto_setup=True, env_vars=None, device='cpu', init=None, \*\*init_kwargs)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

A model running on this machine, in its own environment, as a voxy backend.

Speaks text of any length: chunks it, calls `generate` per chunk, trims and
joins the pieces. Subclasses say what a voice is with `_voice_request`.

* **Parameters:**
  * **backend** ([`LocalBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalBackend) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A `LocalBackend`, or the name of a registered local backend
    (subclasses fix it).
  * **generate** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The model call (see the module docstring); default: worker.
  * **chunker** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> [[chunk, ...], ...]`; default `split_text`.
  * **text_prep** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> text` applied before chunking (e.g.
    `lambda t: prepare_speech_text(t, ...).speech`, see `voxy.speechtext`).
  * **gap_ms** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Pause between chunks of a paragraph.
  * **paragraph_gap_ms** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Pause between paragraphs.
  * **trim** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Trim each chunk’s leading and trailing silence before joining.
  * **threads** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Threads of the worker’s model (default `$VOXY_NUM_THREADS` or 8).
  * **rootdir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Data root for environments and weights (default `$VOXY_DATA_DIR`).
  * **auto_setup** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Build the environment on first use (else raise if missing).
  * **env_vars** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Extra environment variables for the worker.
  * **init** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Keyword arguments of the model’s loader (e.g. `variant='turbo'`).

#### cache_settings(text, \*\*synth_kwargs)

The loader’s arguments, the packages its environment asks for, the pauses, the
trimming and the size of the chunks; for a `text_prep` or `chunker`, the chunks
they make of `text`.

Not the `generate` function, `env_vars`, nor an environment of your own: use
another cache for another one. The chunks are made at each lookup, and left out
for a text that can be read only once.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### close()

Free the model’s memory (the next call reloads it).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* default_cache_settings *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)*

one of your own, or a
shipped one that was changed, has all its settings in the key.

* **Type:**
  The usual pauses, and what voxy ships for this backend

#### synthesize(text, voice=None, \*\*params)

Speak `text` (any length) in `voice`.

`params` go to the model (see `self.backend.params` for the knobs); they
can’t override the voice’s own keywords (e.g. a cloner’s `ref_audio`).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### *class* voxy.local_clone.Qwen3TTSSpeechModel(\*args, design=None, \*\*kwargs)

Bases: [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)

Qwen3-TTS: stable cloning (`init`: model_id 1.7B or 0.6B) and local voice design.

Designing follows Qwen’s design-then-clone recipe: `design_voice_previews`
speaks a sample text in voices made from a description (one per seed, no real
person involved); `design_voice` keeps the chosen sample as a reference
profile, so long texts render through Base cloning with one stable voice.

Args (beyond `LocalCloneSpeechModel`):
: design: `(text, *, instruct, **params) -> (samples, sample_rate)`, the
  : VoiceDesign model call. Default: the worker’s `design` operation.

#### design_voice(description, `*`, name, preview=None, rootdir=None, \*\*preview_kwargs)

A reference profile from the chosen `preview` (default: the first generated).

The clip is kept at `samples/{name}/design.wav` under the data root, and
the profile points at it, so the voice survives like a cloned one.

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### design_voice_previews(description, `*`, text='The morning light crossed the water, and for a moment nothing else moved.', seeds=(0, 1, 2), language='English', \*\*params)

Candidate voices for `description`, each speaking `text` (one per seed).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`DesignPreview`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.DesignPreview)]

### *class* voxy.local_clone.VoxCPMSpeechModel(backend=None, `*`, generate=None, chunker=None, text_prep=None, gap_ms=250, paragraph_gap_ms=700, trim=True, threads=None, rootdir=None, auto_setup=True, env_vars=None, device='cpu', init=None, \*\*init_kwargs)

Bases: [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)

VoxCPM2: high-similarity cloning (`params`: cfg_value, inference_timesteps, prompt_mode).

### *class* voxy.local_clone.WorkerGenerate(backend, `*`, init=None, threads=None, rootdir=None, env_vars=None, auto_setup=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The default `generate`: the backend’s adapter in its own environment.

Builds the environment on first call (`auto_setup`), starts one worker,
keeps it (and the weights) alive until `close()`.

#### close()

Stop the worker and free its memory.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### design(text, `*`, instruct, \*\*params)

The adapter’s `design` operation (backends that can design voices).

### *class* voxy.local_clone.XTTSSpeechModel(\*args, accept_licence=None, \*\*kwargs)

Bases: [`LocalCloneSpeechModel`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalCloneSpeechModel)

XTTS-v2 through coqui-tts (weights under the non-commercial Coqui licence).

The weights’ licence must be accepted once: `accept_licence=True` or
`$VOXY_ACCEPT_COQUI_CPML=1` (else loading would stop to ask on a terminal).

#### synthesize(text, voice=None, \*\*params)

As `LocalCloneSpeechModel.synthesize`, once the licence is accepted.

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.local_clone.local_backends()

Every local backend (cloners and stock-voice models), by name.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`LocalBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalBackend)]

### voxy.local_clone.reference_profile(ref_audio, ref_text, `*`, backend='f5tts', sample_rate=24000, \*\*metadata)

A voice for local backends: a reference clip (or clips) and what it says.

```pycon
>>> reference_profile("ref.wav", "Hi.", backend="xtts").segment
{'ref_audio': 'ref.wav', 'ref_text': 'Hi.'}
```

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.local_clone.register_local_backend(backend, `*`, replace=True)

Add a local backend description (`replace=False`: keep one already there,
as built-in modules do, so a user’s own registration under that name wins).

* **Return type:**
  [`LocalBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalBackend)

### voxy.local_clone.register_local_clone_backend(backend, `*`, replace=True)

The old name of `register_local_backend`; remove after the next release.

* **Return type:**
  [`LocalBackend`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.LocalBackend)


# _autosummary/voxy.pauses.html.md

# voxy.pauses

Pauses in text to speak: SSML breaks, honoured on every backend.

The standard way to ask a speech engine for silence is the W3C SSML 1.1 break
element, written into the text [1]:

> Breathe in.<break time=”4s”/> And out, slowly.<break time=”6s”/>

Engines honour it unevenly: ElevenLabs’ v2-family models up to 3 s, `eleven_v3`
and `eleven_v4` not at all [2], local models never. So `voxy.text_to_speech`
resolves breaks itself. A break the backend renders (`SpeechModel.native_break_s`)
stays in the text; at any other break the text is cut, each part is spoken on its
own, and the parts are joined with exactly that much silence. Text with no markup
takes the old path, untouched.

The structure underneath is a list of [`Section`](_autosummary/voxy.pauses.html.md#voxy.pauses.Section) (`parse_sections`): the
text, cut at every `<break>` and every SSML `<mark name="..."/>`, each section
carrying the silence that follows it and the mark that ends it. A linear render
reads `plan_sections`, which cuts only where the backend needs a cut and drops
marks. A player that holds at a mark until the listener continues (SMIL 3.0’s
`end="<id>.activateEvent"` [3]) reads `parse_sections` and speaks section by
section: no other change is needed for that.

```pycon
>>> [(s.text, s.pause_s) for s in parse_sections('In.<break time="4s"/> Out.')]
[('In.', 4.0), ('Out.', 0.0)]
```

[1] W3C. Speech Synthesis Markup Language (SSML) Version 1.1, section 3.2.3.
: [https://www.w3.org/TR/speech-synthesis11/#edef_break](https://www.w3.org/TR/speech-synthesis11/#edef_break)

[2] ElevenLabs. Eleven v4 / Eleven v3 prompting guides (“SSML is not supported”).
: [https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4](https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4)

[3] W3C. SMIL 3.0 Timing and Synchronization (event-based end values).
: [https://www.w3.org/TR/SMIL3/smil-timing.html](https://www.w3.org/TR/SMIL3/smil-timing.html)

### Module Attributes

| [`BREAK_STRENGTH_S`](_autosummary/voxy.pauses.html.md#voxy.pauses.BREAK_STRENGTH_S)          | Seconds for each SSML `strength` (SSML leaves them to the engine; these are Azure Speech's documented values).   |
|----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------|
| [`ELEVENLABS_NATIVE_BREAK_S`](_autosummary/voxy.pauses.html.md#voxy.pauses.ELEVENLABS_NATIVE_BREAK_S) | The longest SSML `<break>` each ElevenLabs model renders itself (seconds).                                       |
| [`DFLT_SILENCE_RATE`](_autosummary/voxy.pauses.html.md#voxy.pauses.DFLT_SILENCE_RATE)         | The rate of a render that is nothing but silence (no section had text).                                          |

### Functions

| [`break_seconds`](_autosummary/voxy.pauses.html.md#voxy.pauses.break_seconds)(attrs)                           | The silence a `<break>` asks for, from its attribute string.                                                                                             |
|-------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`decode_speech`](_autosummary/voxy.pauses.html.md#voxy.pauses.decode_speech)(speech)                          | `(samples, rate)` of a `Speech`: WAV directly, anything else (mp3, ...) through ffmpeg.                                                                  |
| [`encode_audio`](_autosummary/voxy.pauses.html.md#voxy.pauses.encode_audio)(samples, rate, audio_format, \*)  | `samples` as `audio_format` bytes: WAV directly, anything else through ffmpeg (at `bitrate` if given, else the encoder default of `ffmpeg_encode`).      |
| [`has_pause_markup`](_autosummary/voxy.pauses.html.md#voxy.pauses.has_pause_markup)(text)                         | Whether `text` holds an SSML `<break>` or `<mark>`.                                                                                                      |
| [`join_sections`](_autosummary/voxy.pauses.html.md#voxy.pauses.join_sections)(sections, synthesize, \*[, ...]) | One `Speech`: each section spoken by `synthesize`, then its silence.                                                                                     |
| [`native_break_for`](_autosummary/voxy.pauses.html.md#voxy.pauses.native_break_for)(backend[, model_id])          | The longest SSML `<break>` `backend`'s model `model_id` renders itself (`0.0` when unknown: voxy then cuts at every break, which is exact on any model). |
| [`parse_sections`](_autosummary/voxy.pauses.html.md#voxy.pauses.parse_sections)(text)                           | `text` cut at every SSML `<break>` and `<mark>`.                                                                                                         |
| [`plan_sections`](_autosummary/voxy.pauses.html.md#voxy.pauses.plan_sections)(text, \*[, native_break_s])      | The sections to synthesize separately, for a backend that renders breaks of up to `native_break_s` seconds itself.                                       |
| [`register_native_breaks`](_autosummary/voxy.pauses.html.md#voxy.pauses.register_native_breaks)(backend, table)         | Declare the longest `<break>` each of `backend`'s models renders itself (`{model_id: seconds}`; a model not listed renders none).                        |
| [`render_break`](_autosummary/voxy.pauses.html.md#voxy.pauses.render_break)(seconds)                          | The SSML break for `seconds`, in the form ElevenLabs documents.                                                                                          |

### Classes

| [`Section`](_autosummary/voxy.pauses.html.md#voxy.pauses.Section)(text[, pause_s, mark])   | A stretch of text to speak, and how it ends.   |
|-----------------------------------------------------------------------------------|------------------------------------------------|

### voxy.pauses.BREAK_STRENGTH_S *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [float](https://docs.python.org/3/builtins/functions.html#float)]* *= {'medium': 0.75, 'none': 0.0, 'strong': 1.0, 'weak': 0.5, 'x-strong': 1.25, 'x-weak': 0.25}*

Seconds for each SSML `strength` (SSML leaves them to the engine; these are
Azure Speech’s documented values). A bare `<break/>` is `medium`.

### voxy.pauses.DFLT_SILENCE_RATE *= 24000*

The rate of a render that is nothing but silence (no section had text).

### voxy.pauses.ELEVENLABS_NATIVE_BREAK_S *= {'eleven_flash_v2': 3.0, 'eleven_flash_v2_5': 3.0, 'eleven_monolingual_v1': 3.0, 'eleven_multilingual_v1': 3.0, 'eleven_multilingual_v2': 3.0, 'eleven_turbo_v2': 3.0, 'eleven_turbo_v2_5': 3.0, 'eleven_v3': 0.0, 'eleven_v4': 0.0, 'eleven_v4_turbo': 0.0}*

The longest SSML `<break>` each ElevenLabs model renders itself (seconds).
The v2 family honours `<break time="..."/>` up to 3 s; `eleven_v3` and
`eleven_v4` support no SSML at all. A model not listed gets 0 (voxy cuts at
every break, which is exact on any model).

### *class* voxy.pauses.Section(text, pause_s=0.0, mark=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A stretch of text to speak, and how it ends.

`pause_s` is the silence after it; `mark` the name of the SSML mark that
ends it, if one does (a point a player may stop at).

### voxy.pauses.break_seconds(attrs)

The silence a `<break>` asks for, from its attribute string.

`time` (`"3s"`, `"250ms"`) wins over `strength`; neither means medium.

```pycon
>>> break_seconds(' time="250ms"'), break_seconds(" strength='strong'"), break_seconds("")
(0.25, 1.0, 0.75)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.pauses.decode_speech(speech)

`(samples, rate)` of a `Speech`: WAV directly, anything else (mp3,
…) through ffmpeg.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.pauses.encode_audio(samples, rate, audio_format, `*`, bitrate=None)

`samples` as `audio_format` bytes: WAV directly, anything else through
ffmpeg (at `bitrate` if given, else the encoder default of `ffmpeg_encode`).

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

### voxy.pauses.has_pause_markup(text)

Whether `text` holds an SSML `<break>` or `<mark>`.

```pycon
>>> has_pause_markup('Hi <break time="1s"/>'), has_pause_markup("Hi [softly]")
(True, False)
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.pauses.join_sections(sections, synthesize, \*, backend='', decode=<function decode_speech>, encode=<function encode_audio>)

One `Speech`: each section spoken by `synthesize`, then its silence.

`synthesize(text) -> Speech`. `decode(speech) -> (samples, rate)` reads a
section (default: WAV, or any format ffmpeg reads); sections at different
rates are resampled to the first one’s. The result is in the format the first
section came in: WAV, or `encode(samples, rate, format) -> bytes` for a
compressed one (default: ffmpeg), so a request for mp3 gets mp3 back. Lossy
encoders pad each section by tens of milliseconds, so a pause in a compressed
render can be up to ~50 ms off; ask for WAV or PCM where that matters.

### voxy.pauses.native_break_for(backend, model_id=None)

The longest SSML `<break>` `backend`’s model `model_id` renders itself
(`0.0` when unknown: voxy then cuts at every break, which is exact on any model).

```pycon
>>> native_break_for("elevenlabs", "eleven_multilingual_v2"), native_break_for("elevenlabs", "eleven_v3")
(3.0, 0.0)
>>> native_break_for("kokoro")
0.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.pauses.parse_sections(text)

`text` cut at every SSML `<break>` and `<mark>`.

Breaks in a row add up; a mark keeps the pause of breaks around it. A leading
break gives a first section with no text (silence first); a trailing one is
kept (silence last).

```pycon
>>> parse_sections('<break time="2s"/>One.<mark name="m1"/> Two.<break/><break/>')
[Section(text='', pause_s=2.0, mark=None), Section(text='One.', pause_s=0.0, mark='m1'), Section(text='Two.', pause_s=1.5, mark=None)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Section`](_autosummary/voxy.pauses.html.md#voxy.pauses.Section)]

### voxy.pauses.plan_sections(text, `*`, native_break_s=0.0)

The sections to synthesize separately, for a backend that renders breaks of
up to `native_break_s` seconds itself.

A break that short stays in the text (as [`render_break()`](_autosummary/voxy.pauses.html.md#voxy.pauses.render_break)); a mark is
dropped (a linear render has nothing to do at it); every other break ends a
section.

```pycon
>>> t = 'A.<break time="1s"/> B.<break time="5s"/> C.'
>>> [(s.text, s.pause_s) for s in plan_sections(t, native_break_s=3)]
[('A. <break time="1s" /> B.', 5.0), ('C.', 0.0)]
>>> [s.text for s in plan_sections(t)]
['A.', 'B.', 'C.']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Section`](_autosummary/voxy.pauses.html.md#voxy.pauses.Section)]

### voxy.pauses.register_native_breaks(backend, table)

Declare the longest `<break>` each of `backend`’s models renders itself
(`{model_id: seconds}`; a model not listed renders none).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.pauses.render_break(seconds)

The SSML break for `seconds`, in the form ElevenLabs documents.

```pycon
>>> render_break(1.5)
'<break time="1.5s" />'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/voxy.plan.html.md

# voxy.plan

The requests one model needs for a directed text: the text and options of each, and the
silence to splice after it, without synthesizing anything.

A caller that sends its own requests (its own client, cache key and billing) still needs
voxy’s knowledge of how a model takes a directed line: its markup dialect
([`voxy.direction`](_autosummary/voxy.direction.html.md#module-voxy.direction)) and the longest pause it renders itself ([`voxy.pauses`](_autosummary/voxy.pauses.html.md#module-voxy.pauses)).
[`plan_requests()`](_autosummary/voxy.plan.html.md#voxy.plan.plan_requests) combines the two, as `voxy.text_to_speech` does before speaking.

```pycon
>>> [(r.text, r.options, r.pause_s) for r in plan_requests('Hello. <break time="5s"/> [whispers] Bye.', "elevenlabs", "eleven_v3")]
[('Hello.', {}, 5.0), ('[whispers] Bye.', {}, 0.0)]
>>> [(r.text, r.pause_s) for r in plan_requests('A. <break time="1s"/> B.', "elevenlabs", "eleven_multilingual_v2")]
[('A. <break time="1s" /> B.', 0.0)]
```

### Functions

| [`plan_requests`](_autosummary/voxy.plan.html.md#voxy.plan.plan_requests)(text, backend[, model_id, ...])   | The requests that speak `text` on `backend`'s model `model_id`, in order.   |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|

### Classes

| [`Request`](_autosummary/voxy.plan.html.md#voxy.plan.Request)(text[, options, pause_s])   | One request to send: its `text` (SSML breaks the model renders itself kept inline), the synthesis `options` carrying its direction, and the `pause_s` of silence to splice after its audio.   |
|--------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

### *class* voxy.plan.Request(text, options=dict(), pause_s=0.0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One request to send: its `text` (SSML breaks the model renders itself kept
inline), the synthesis `options` carrying its direction, and the `pause_s` of
silence to splice after its audio. A request with no text is a pause alone.

### voxy.plan.plan_requests(text, backend, model_id=None, `*`, instruction=None, dialect=None, native_break_s=None, language=None, language_option=None)

The requests that speak `text` on `backend`’s model `model_id`, in order.

`text` may hold delivery directions (`[dryly]`, `[beat]`) and SSML
`<break>``s; ``instruction` is a direction for the whole text. The model’s
dialect ([`voxy.direction.dialect_for()`](_autosummary/voxy.direction.html.md#voxy.direction.dialect_for)) decides how directions are sent, and
the longest break it renders ([`voxy.pauses.native_break_for()`](_autosummary/voxy.pauses.html.md#voxy.pauses.native_break_for)) decides which
breaks stay in the text and which become silence between requests. `dialect` and
`native_break_s` override the two lookups (a model object passes its own). Pass
the model id the caller will send: an unknown model is planned conservatively (plain
text, every break cut into silence). `language` (‘en’) is added to every request
in the model’s own option ([`voxy.language.language_options()`](_autosummary/voxy.language.html.md#voxy.language.language_options)), or not at all
on a model that takes none. `language_option` overrides that lookup, as
`dialect` does (a model object passes its own `language_option()`).

```pycon
>>> plan_requests("Hi.", "fal", "fal-ai/bytedance/seed-speech/tts/v2", language="en")[0].options
{'language': 'en'}
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Request`](_autosummary/voxy.plan.html.md#voxy.plan.Request)]


# _autosummary/voxy.pronounce.html.md

# voxy.pronounce

Checking, in the audio, which reading of a flagged word a render used.

[`voxy.speechtext.flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) lists the words a model may misread (heteronyms
such as French “est” /ɛ/ vs “Est” /ɛst/). This module listens for the answer: it finds
the word in a render (word timestamps from ASR), asks a phoneme recogniser for its
frame-wise phoneme log-probabilities, and scores each candidate reading by its CTC
likelihood. The reading the audio supports best is the one the model said; a render
whose word came out as the wrong one can be re-rendered.

ASR word times are loose, so a word cropped alone carries bits of its neighbours, and a
neighbour’s /s/ or /t/ then reads as the longer reading. [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) (the call for a
finished render), [`verify_words()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.verify_words) and [`render_verified()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.render_verified) (the calls while
rendering) therefore score each reading as the whole phrase around it by default, the
neighbours written out by espeak ([`phrase_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_readings), [`espeak_phonemizer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.espeak_phonemizer)).
They share one seam, a [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer): [`phrase_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_scorer), [`spot_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_scorer) and
[`crop_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.crop_scorer) make one, each carrying the margin it is calibrated for, and
[`reading_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.reading_scorer) makes one by name ([`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS)).

The recogniser is `facebook/wav2vec2-lv-60-espeak-cv-ft`, run in its own torch env
([`PHONEME_ENV`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.PHONEME_ENV), built by `voxy.envs`, with a bundled espeak-ng). Its
`vocab.json` maps espeak IPA symbols to ids, so readings are written in IPA and
tokenised against that vocabulary. Everything above the recogniser is pure numpy and
takes the recogniser (`emitter`) and the phonemizer as arguments, so it is tested
without torch.

```pycon
>>> vocab = ["<pad>", "ɛ", "s", "t"]
>>> emissions = log_probs_from_path([1, 0, 0], vocab_size=4)  # hears /ɛ/ only
>>> best_reading(emissions, vocab, {"verb": "ɛ", "noun": "ɛst"})
'verb'
```

### Module Attributes

| [`DFLT_PHONEME_MODEL`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_PHONEME_MODEL)   | wav2vec2 fine-tuned to emit espeak IPA (CTC, 16 kHz).                                                                                                                                                                                                   |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`PHONEME_ENV`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.PHONEME_ENV)          | CPU torch plus transformers (the processor's vocab.json is all it needs).                                                                                                                                                                               |
| [`DFLT_CROP_PADDING`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_CROP_PADDING)    | ASR word edges are loose.                                                                                                                                                                                                                               |
| [`DFLT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_MARGIN)          | The margin of [`crop_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.crop_scorer) (mean log-likelihood per target symbol).                                                                                                                                   |
| [`DFLT_CONTEXT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_CONTEXT_MARGIN)  | The margin of [`phrase_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_scorer) (total nats).                                                                                                                                                            |
| [`DFLT_FILLER_PENALTY`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_FILLER_PENALTY)  | What spotting a word in its context charges per frame left to filler (nats).                                                                                                                                                                            |
| [`DFLT_LANGUAGE`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_LANGUAGE)        | The language of the texts checked, unless told otherwise.                                                                                                                                                                                               |
| [`ESPEAK_LANGUAGES`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.ESPEAK_LANGUAGES)     | espeak voices for [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit)'s `language` codes (others are passed as they are).                                                                                                                          |
| [`Phonemizer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Phonemizer)           | writes out the words around a flagged one.                                                                                                                                                                                                              |
| [`DFLT_CONTEXT_WORDS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_CONTEXT_WORDS)   | Words of context on each side of a flagged word when [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) scores it.                                                                                                                                |
| [`DFLT_SPOT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_SPOT_MARGIN)     | The margin of [`spot_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_scorer) (total nats).                                                                                                                                                              |
| [`DFLT_SCORING`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_SCORING)         | How readings are scored unless told otherwise (a name in [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS)).                                                                                                                                     |
| [`VARIANT_SEPARATOR`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.VARIANT_SEPARATOR)    | In a reading name, what separates a reading from one of its variants (`verb~liaison`).                                                                                                                                                                  |
| [`EDGE_PUNCTUATION`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.EDGE_PUNCTUATION)     | Punctuation stripped from the edges of an ASR or text word before it is matched or spoken.                                                                                                                                                              |
| [`HYPHENS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.HYPHENS)              | A hyphen as written, and the two Unicode ones an ASR or a typographer may use.                                                                                                                                                                          |
| [`BLANK_SYMBOL`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.BLANK_SYMBOL)         | The CTC blank of the recogniser's vocabulary (wav2vec2 uses its pad token).                                                                                                                                                                             |
| [`Emitter`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Emitter)              | `(audio, start, end) -> (log_probs [frames x vocab], vocab)`.                                                                                                                                                                                           |
| [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS)              | The ways a reading can be scored in the audio, by name (see [`reading_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.reading_scorer)); each scorer carries the margin it is calibrated for (see [`DFLT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_MARGIN)). |
| [`DFLT_MAX_ATTEMPTS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_MAX_ATTEMPTS)    | Renders of one line at most (the first take included).                                                                                                                                                                                                  |
| [`Check`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Check)                | one word to check.                                                                                                                                                                                                                                      |
| [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier)             | what the audio of one line says about its words.                                                                                                                                                                                                        |
| [`HETERONYMS_DIR`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.HETERONYMS_DIR)       | The heteronym tables voxy ships, one `<language>.json` per language.                                                                                                                                                                                    |
| [`GAP_ANCHORS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.GAP_ANCHORS)          | Words ASR placed, on each side of a missing one, that bound its aligned stretch.                                                                                                                                                                        |
| [`GAP_MARGIN_S`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.GAP_MARGIN_S)         | Audio added on each side of that stretch (s).                                                                                                                                                                                                           |

### Functions

| [`align_words`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.align_words)(text, words, \*[, elisions, ...])      | `{index of a word of text: index of the ASR word heard for it}`.                                                                                                                                                                     |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`audit`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit)(text, audio, \*[, readings, language, ...])  | Which reading did each heteronym of `text` get in the finished `audio`?                                                                                                                                                              |
| [`audit_verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit_verifier)(lines, \*[, emitter, ...])          | A [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier) over [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit), for the `lines` that will be rendered.                                                                    |
| [`best_reading`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.best_reading)(log_probs, vocab, readings, \*)       | The name of the reading `log_probs` support best.                                                                                                                                                                                    |
| [`checks_by_line`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_by_line)(risks, \*, readings[, expected])    | [`checks_from_risks()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_from_risks), grouped by the line each risk is on.                                                                                                                           |
| [`checks_from_risks`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_from_risks)(risks, \*, readings[, expected]) | `verify_words` checks for the flagged words that have known IPA readings.                                                                                                                                                            |
| [`checks_verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_verifier)(checks, \*[, emitter, ...])        | A [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier) for legacy `checks` ([`checks_by_line()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_by_line)): words by spelling.                                                              |
| [`close_phonemes`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.close_phonemes)()                                   | Stop the recogniser workers (free their memory).                                                                                                                                                                                     |
| [`crop_scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.crop_scorer)(\*, emitter[, padding, margin])        | The word alone, cut at its ASR times (`padding` each side), scored by [`score_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.score_readings); ASR word times are often too loose for this.                                                |
| [`ctc_log_likelihood`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.ctc_log_likelihood)(log_probs, target, \*[, blank]) | `log P(target | log_probs)` under CTC (the forward algorithm, in log space).                                                                                                                                                         |
| [`espeak_phonemizer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.espeak_phonemizer)(\*[, model, threads, rootdir])   | The default [`Phonemizer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Phonemizer): espeak-ng (bundled by `espeakng-loader`), run in the recogniser's env, so its IPA is the recogniser's own alphabet.                                         |
| [`failing`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.failing)(verdicts)                                  | The verdicts whose word was decidedly read the wrong way (`ok is False`).                                                                                                                                                            |
| [`heteronym_readings`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.heteronym_readings)([language])                     | voxy's own heteronym table for `language`: `{word: {reading name: IPA}}`.                                                                                                                                                            |
| [`known_symbols`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.known_symbols)(ipa, vocab)                          | The symbols of `ipa` the recogniser knows, longest first; stress marks, spaces and anything else it never emits are dropped.                                                                                                         |
| [`load_readings`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.load_readings)(path)                                | Heteronym readings `{word: {reading name: IPA}}` from a caller's file.                                                                                                                                                               |
| [`log_probs_from_path`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.log_probs_from_path)(path, \*, vocab_size[, ...])   | Log-probabilities of a recogniser that hears `path` (one id per frame).                                                                                                                                                              |
| [`normal_word`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.normal_word)(word)                                  | `word` as compared with ASR words: stripped, edge punctuation off, casefolded.                                                                                                                                                       |
| [`phoneme_emitter`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phoneme_emitter)(\*[, model, threads, rootdir])     | The default [`Emitter`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Emitter): the wav2vec2 phoneme recogniser in its own env.                                                                                                                |
| [`phrase_readings`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_readings)(log_probs, vocab, readings, \*)    | Each reading's CTC log-likelihood as the whole phrase `before + reading + after`.                                                                                                                                                    |
| [`phrase_scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_scorer)(\*, emitter[, phonemize, ...])       | Each reading as the whole phrase around the word ([`phrase_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_readings)), the `context` words on each side written out by `phonemize` in `language`.                                    |
| [`reading_name`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.reading_name)(name)                                 | The reading a name stands for: `"verb~liaison"` is a variant of `"verb"`.                                                                                                                                                            |
| [`reading_scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.reading_scorer)([scoring])                          | The [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer) named `scoring` in [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS), made with `options`.                                                                        |
| [`render_verified`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.render_verified)(lines, \*, render[, verify, ...])  | Render each line, and re-render the ones whose flagged words came out wrong.                                                                                                                                                         |
| [`score_readings`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.score_readings)(log_probs, vocab, readings, \*)     | Each reading's CTC log-likelihood per target symbol (higher is better).                                                                                                                                                              |
| [`speech_renderer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.speech_renderer)(model[, voice, outdir, ...])       | A `render` for [`render_verified()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.render_verified) over a [`voxy.base.SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel).                                               |
| [`split_elisions`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.split_elisions)(words, \*[, elisions, ...])         | Timed words split at each elision of `elisions` and before `pronouns`, as `_text_parts()` splits the text, so [`align_words()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.align_words) can match them.                                         |
| [`spoken_context`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spoken_context)(words, \*[, elisions])              | `(text, tail)`: what `words` say, for a phonemizer, and the IPA of an elided clitic they end with.                                                                                                                                   |
| [`spot_log_likelihood`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_log_likelihood)(log_probs, target, \*[, ...])  | `log P` of `target` said somewhere in `log_probs`, the rest being filler.                                                                                                                                                            |
| [`spot_readings`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_readings)(log_probs, vocab, readings, \*)      | Each reading's [`spot_log_likelihood()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_log_likelihood), less that of filler alone (higher is better).                                                                                                 |
| [`spot_scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_scorer)(\*, emitter[, context, padding, ...])  | The reading spotted in the window of `context` words on each side, the rest left to filler ([`spot_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_readings)); a neighbour's /s/ or /t/ can still be credited to the longer reading. |
| [`timed_words`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.timed_words)(segments)                              | The timed words of ASR segments (`voxy.refprep.transcribe`'s output).                                                                                                                                                                |
| [`tokenize_phonemes`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.tokenize_phonemes)(reading, vocab)                  | Vocabulary ids of an IPA `reading`, longest symbol first; spaces are ignored.                                                                                                                                                        |
| [`verify_words`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.verify_words)(audio, checks, \*, words[, ...])      | Verdicts for each `(word, readings, expected)` at each place ASR found it.                                                                                                                                                           |
| [`word_indices`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.word_indices)(words, word)                          | Indices of the ASR words matching `word` (case and punctuation aside).                                                                                                                                                               |
| [`word_spans`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.word_spans)(words, word)                            | `(start, end)` of every ASR word matching `word` (case and punctuation aside).                                                                                                                                                       |

### Classes

| [`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)(risk[, verdict, expected, located])   | One flagged word of a render: the risk, and what the audio said about it.                                                               |
|------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| [`LineTakes`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.LineTakes)(line, text[, takes])                | Every take of one line (1-based `line`, as [`voxy.speechtext.Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)). |
| [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)(\*args, \*\*kwargs)                    | Scores the readings of timed ASR word `words[i]` in `audio` (higher is better).                                                         |
| [`Take`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Take)(attempt, audio[, findings])              | One render of a line and what the audio says about its flagged words.                                                                   |
| [`Verdict`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict)(word, start, end, scores[, ...])      | What the audio says about one flagged word.                                                                                             |

### voxy.pronounce.BLANK_SYMBOL *= '<pad>'*

The CTC blank of the recogniser’s vocabulary (wav2vec2 uses its pad token).

### voxy.pronounce.Check

one word to check.

* **Type:**
  `(word, {reading name: IPA}, expected reading or None)`

alias of [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], str | None]

### voxy.pronounce.DFLT_CONTEXT_MARGIN *= 2.0*

The margin of [`phrase_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_scorer) (total nats).

### voxy.pronounce.DFLT_CONTEXT_WORDS *= 1*

Words of context on each side of a flagged word when [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) scores it.

### voxy.pronounce.DFLT_CROP_PADDING *= 0.08*

ASR word edges are loose.

* **Type:**
  Seconds kept on each side of a word’s ASR timestamps

### voxy.pronounce.DFLT_FILLER_PENALTY *= 1.0*

What spotting a word in its context charges per frame left to filler (nats).

### voxy.pronounce.DFLT_LANGUAGE *= 'fr'*

The language of the texts checked, unless told otherwise.

### voxy.pronounce.DFLT_MARGIN *= 0.5*

The margin of [`crop_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.crop_scorer) (mean log-likelihood per target symbol).

### voxy.pronounce.DFLT_MAX_ATTEMPTS *= 3*

Renders of one line at most (the first take included).

### voxy.pronounce.DFLT_PHONEME_MODEL *= 'facebook/wav2vec2-lv-60-espeak-cv-ft'*

wav2vec2 fine-tuned to emit espeak IPA (CTC, 16 kHz).

* **Type:**
  The phoneme recogniser

### voxy.pronounce.DFLT_SCORING *= 'phrase'*

How readings are scored unless told otherwise (a name in [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS)).

### voxy.pronounce.DFLT_SPOT_MARGIN *= 2.0*

The margin of [`spot_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_scorer) (total nats).

### voxy.pronounce.EDGE_PUNCTUATION *= '.,;:!?«»"()…“”'*

Punctuation stripped from the edges of an ASR or text word before it is matched or spoken.

### voxy.pronounce.ESPEAK_LANGUAGES *= {'en': 'en-us', 'fr': 'fr-fr'}*

espeak voices for [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit)’s `language` codes (others are passed as they are).

### voxy.pronounce.Emitter

`(audio, start, end) -> (log_probs [frames x vocab], vocab)`.

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]

### *class* voxy.pronounce.Finding(risk, verdict=None, expected=None, located=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One flagged word of a render: the risk, and what the audio said about it.

`verdict` is None when the word could not be located in the audio (ASR heard it
a different number of times than the text has it): listen to that one.

#### expected *: [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)* *= None*

The reading the word should have, when known (also when `verdict` is None).

#### located *: [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)* *= None*

“asr” (its ASR word), “text” (forced
alignment of the text, `audit(align_missing=...)`), or None (not found).

* **Type:**
  How the word was found in the audio

#### *property* ok *: [bool](https://docs.python.org/3/builtins/functions.html#bool) | [None](https://docs.python.org/3/builtins/constants.html#None)*

As [`Verdict.ok`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict.ok); None when unchecked or undecided.

### voxy.pronounce.GAP_ANCHORS *= 2*

Words ASR placed, on each side of a missing one, that bound its aligned stretch.

### voxy.pronounce.GAP_MARGIN_S *= 0.15*

Audio added on each side of that stretch (s).

### voxy.pronounce.HETERONYMS_DIR *= PosixPath('/home/runner/work/voxy/voxy/voxy/data/heteronyms')*

The heteronym tables voxy ships, one `<language>.json` per language.

### voxy.pronounce.HYPHENS *= '-‐‑'*

A hyphen as written, and the two Unicode ones an ASR or a typographer may use.

### *class* voxy.pronounce.LineTakes(line, text, takes=tuple())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Every take of one line (1-based `line`, as [`voxy.speechtext.Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)).

A blank line has no take.

#### *property* chosen *: [Take](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Take) | [None](https://docs.python.org/3/builtins/constants.html#None)*

The first take with no failing word, else the one with the fewest.

#### *property* unconfirmed *: [list](https://docs.python.org/3/builtins/stdtypes.html#list)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]*

Words with an expected reading that the chosen take did not confirm.

A word is confirmed when the audio decidedly gave the expected reading. It
stays unconfirmed when ASR never found it, or when the recogniser could not
decide.

#### *property* verified *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

No word misread, and every one with an expected reading confirmed.

### voxy.pronounce.PHONEME_ENV *= EnvSpec(name='phonemes', requirements=('torch', 'transformers', 'soundfile', 'numpy', 'librosa', 'phonemizer', 'espeakng-loader'), python='3.11', torch_backend='cpu', env_vars={})*

CPU torch plus transformers (the processor’s vocab.json is all it needs).

* **Type:**
  Its env

### voxy.pronounce.Phonemizer

writes out the words around a flagged one.

* **Type:**
  `(texts, language) -> IPA of each`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.pronounce.SCORERS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[..., [Scorer](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)]]* *= {'crop': <function crop_scorer>, 'phrase': <function phrase_scorer>, 'spot': <function spot_scorer>}*

The ways a reading can be scored in the audio, by name (see [`reading_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.reading_scorer));
each scorer carries the margin it is calibrated for (see [`DFLT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_MARGIN)).

### *class* voxy.pronounce.Scorer(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

Scores the readings of timed ASR word `words[i]` in `audio` (higher is better).

`margin` is the margin its scores are calibrated for, on their own scale.

### *class* voxy.pronounce.Take(attempt, audio, findings=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One render of a line and what the audio says about its flagged words.

#### *property* failing *: [list](https://docs.python.org/3/builtins/stdtypes.html#list)[[Verdict](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict)]*

The verdicts of this take whose word was decidedly misread.

#### *property* verdicts *: [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[Verdict](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict), ...]*

The verdicts of the findings whose word was located in the audio.

### voxy.pronounce.VARIANT_SEPARATOR *= '~'*

In a reading name, what separates a reading from one of its variants (`verb~liaison`).

### *class* voxy.pronounce.Verdict(word, start, end, scores, expected=None, margin=0.5)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What the audio says about one flagged word.

`margin` defaults to [`DFLT_MARGIN`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.DFLT_MARGIN), the crop scale; [`verify_words()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.verify_words)
and [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) give each verdict their scorer’s margin (phrase and spot scores
are totals in nats).

#### *property* decided *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Whether the best reading beats the runner-up reading by at least `margin`.

Variants of one reading do not compete with each other.

#### *property* heard *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The reading (variant included) the audio supports best.

#### *property* ok *: [bool](https://docs.python.org/3/builtins/functions.html#bool) | [None](https://docs.python.org/3/builtins/constants.html#None)*

True/False when an `expected` reading was given and the audio decided.

#### *property* reading *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The reading the audio supports best, variants folded in (`verb~e` is `verb`).

#### *property* reading_scores *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [float](https://docs.python.org/3/builtins/functions.html#float)]*

`scores` with each reading’s variants (`name~variant`) merged by their best.

### voxy.pronounce.Verifier

what the audio of one line says about its words.

* **Type:**
  `(text, audio, line) -> findings`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[Finding]]

### voxy.pronounce.align_words(text, words, `*`, elisions=(), pronouns=(), whole=())

`{index of a word of text: index of the ASR word heard for it}`.

The fleet’s aligner, `mixing.transcript.align_words()` (shared with an and
braidio), on voxy’s terms: words compared as [`normal_word()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.normal_word) says, each heard
word kept whole (`split_elisions` has already cut it as the text is cut). A word
ASR missed, merged or added elsewhere does not shift the others; a text word with no
exact counterpart is left out, and so is a heard word that is only punctuation. A
word elided onto one of `elisions` counts as two, and so does one followed by
`pronouns` that is not in `whole` (`_text_parts()`). Heard
words are timed (`start`, `end`); they are put in time order here, and an untimed one is ignored.

```pycon
>>> heard = [{"text": " Il", "start": 0.0, "end": 0.2}, {"text": " et", "start": 0.2, "end": 0.4},
...          {"text": " est", "start": 0.4, "end": 0.6}, {"text": " là.", "start": 0.6, "end": 0.9}]
>>> align_words("Il est là", heard)
{0: 0, 1: 2, 2: 3}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.pronounce.audit(text, audio, \*, readings=None, language='fr', elisions=None, clitics=None, pronouns=None, expected=None, detectors=(), emitter=None, words_of=<function \_transcribed_words>, scoring='phrase', phonemize=None, context=1, filler_penalty=1.0, padding=0.08, margin=None, scorer=None, align_missing=None)

Which reading did each heteronym of `text` get in the finished `audio`?

ASR (WER) checks cannot answer this: Whisper writes “est” whether the model said
/ɛ/ or /ɛst/. This flags the words of `text` that have several readings
([`voxy.speechtext.flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks)), finds each in the audio (ASR word times; the
n-th time the text has a word is the n-th time ASR heard it) and scores its
readings with the phoneme recogniser.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What the model was given (the speech text, not the display text).
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)) – The render.
  * **readings** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `{word: {reading name: IPA}}`; default [`heteronym_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.heteronym_readings)
    for `language`.
  * **elisions** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `{clitic: IPA}` of the language’s elisions (default
    `ELISIONS[language]`): text and ASR words are split there to be aligned.
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The clitics a heteronym is still flagged after (default
    `NOUN_CLITICS[language]`): “l’Est” is the risk `Est`, clitic `l'`.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – What follows a verb after a hyphen (default `INVERSIONS[language]`):
    “Est-ce” is the risk `Est`, pronouns `-ce`, expected a verb.
  * **expected** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`object`](https://docs.python.org/3/builtins/functions.html#object)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The reading each word should have: `{word: reading}`, or
    `risk -> reading` to decide per occurrence (`risk.line`, `risk.word`,
    `risk.clitic`). A mapping names an elided form by its clitic
    (`{"est": "verb", "l'est": "noun"}`); `"est"` alone does not cover
    “l’Est” nor “est-ce”. Otherwise “verb” for a word before a pronoun
    (`pronouns`), else what a `detectors` entry found for that word on that
    line (e.g. [`voxy.speechtext.pos_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.pos_detector)), else None (just report).
  * **detectors** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)]]) – `text -> risks` proposers of expected readings.
  * **emitter** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The phoneme recogniser; default [`phoneme_emitter()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phoneme_emitter).
  * **words_of** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]]) – `audio -> timed words`; default ASR (`voxy.refprep.transcribe`).
  * **scoring** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – How a reading is scored in the audio ([`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS)).
    `"phrase"` (default): as the whole phrase around the word, its
    `context` neighbours written out with `phonemize`
    ([`phrase_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_scorer)). `"spot"`: spotted in that window
    ([`spot_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_scorer)). `"crop"`: the word alone, cut at its ASR times
    ([`crop_scorer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.crop_scorer)). Only the options that scoring takes are used.
  * **phonemize** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – For `"phrase"`; default [`espeak_phonemizer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.espeak_phonemizer).
  * **context** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Words kept on each side of the flagged one.
  * **margin** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – See [`Verdict.decided`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict.decided); default `scorer.margin`.
  * **scorer** ([`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A ready [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer); wins over `scoring` and its options.
  * **align_missing** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(audio_path, words, *, start, end) -> [{"start", "end",
    ...}, ...]`, e.g. `voxy.align.force_align`: when ASR heard a flagged
    word as something else (a misread can change the word: “de l’est” heard
    “de lait”), the text between the nearest words ASR did place (those
    included) is aligned in the audio between them, and the word is scored
    where the text puts it (`Finding.located == "text"`). So it works on
    long recordings as long as such a gap fits the aligner (`force_align`:
    30 s); a gap that does not warns and leaves the word unchecked. Default
    None: such a word is reported, not checked.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)]

Returns the findings in text order; `[f for f in findings if f.ok is False]` are
the words decidedly misread (re-render those), `f.ok is None` ones were not
decided or not found.

* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – Before any ASR or scoring, when `expected` names a word or a
      reading the readings table does not have (a mapping is checked whole, so
      a key typo is caught too). A detector’s proposal naming no reading of its
      word is dropped instead, with a warning: that word is reported, not checked.
* **Return type:**
  [*list*](https://docs.python.org/3/builtins/stdtypes.html#list)[[*Finding*](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)]

### voxy.pronounce.audit_verifier(lines, \*, emitter=None, words_of=<function \_transcribed_words>, scorer='phrase', margin=None, \*\*audit_options)

A [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier) over [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit), for the `lines` that will be rendered.

`audit_options` are `audit`’s own (`readings`, `expected`, `detectors`,
`language`…), applied to one line at a time, so an `expected` function sees
the risk with its real line number. The `detectors` run once on all the lines, so
they read a sentence that spans two lines in context; the risks they propose for a
line outside the text are dropped. `emitter`, `words_of`, `scorer` and
`margin` are the defaults for `audit`’s.

* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – Here, before anything is rendered, when `expected` names a word
      or a reading the readings table does not have (with the real line number
      for an `expected` function), or when a line holds a newline. A detector’s
      proposal naming no reading is dropped with a warning, as in `audit`.
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)]]

### voxy.pronounce.best_reading(log_probs, vocab, readings, `*`, blank=None)

The name of the reading `log_probs` support best.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.pronounce.checks_by_line(risks, `*`, readings, expected=None)

[`checks_from_risks()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_from_risks), grouped by the line each risk is on.

Legacy: `render_verified`’s default verifier finds and tells apart the
occurrences itself; this feeds its `checks=` adapter.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]]]

### voxy.pronounce.checks_from_risks(risks, `*`, readings, expected=None)

`verify_words` checks for the flagged words that have known IPA readings.

Legacy: [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) (`render_verified`’s default verifier) does this per
occurrence; this feeds `render_verified`’s `checks=` adapter.

`readings` maps a word (case-insensitively) to `{name: IPA}`, e.g. from a
Lexique-derived heteronym list the caller supplies; `expected` names the
reading each word should have, and otherwise the risks’ own `expected` (what a
detector such as `voxy.speechtext.pos_detector` found) is used. Words with no
entry are skipped, and so are words elided onto a clitic or followed by a pronoun (a
risk with a `clitic`, “l’Est”, or `pronouns`, “Est-ce”), whose differing reading then leaves the word’s open: `verify_words`
matches spellings, not places (`render_verified`’s default verifier checks
places). Each word is checked once: `verify_words` finds every place
it is spoken, so a word whose risks name *different* readings gets none here
(group the risks by line with [`checks_by_line()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_by_line) to check each one).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]]

### voxy.pronounce.checks_verifier(checks, \*, emitter=None, words_of=<function \_transcribed_words>, scorer='phrase', margin=None)

A [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier) for legacy `checks` ([`checks_by_line()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_by_line)): words by spelling.

A checked word ASR never found is a finding without a verdict.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)]]

### voxy.pronounce.close_phonemes()

Stop the recogniser workers (free their memory).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.pronounce.crop_scorer(`*`, emitter, padding=0.08, margin=0.5)

The word alone, cut at its ASR times (`padding` each side), scored by
[`score_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.score_readings); ASR word times are often too loose for this.

* **Return type:**
  [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)

### voxy.pronounce.ctc_log_likelihood(log_probs, target, `*`, blank=0)

`log P(target | log_probs)` under CTC (the forward algorithm, in log space).

`log_probs` is `frames x vocab` (log-softmax). `-inf` when the target cannot
be aligned (more symbols than frames allow).

```pycon
>>> lp = log_probs_from_path([1, 2], vocab_size=3)
>>> ctc_log_likelihood(lp, [1, 2]) > ctc_log_likelihood(lp, [2, 1])
True
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.pronounce.espeak_phonemizer(`*`, model='facebook/wav2vec2-lv-60-espeak-cv-ft', threads=None, rootdir=None)

The default [`Phonemizer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Phonemizer): espeak-ng (bundled by `espeakng-loader`), run in
the recogniser’s env, so its IPA is the recogniser’s own alphabet.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.pronounce.failing(verdicts)

The verdicts whose word was decidedly read the wrong way (`ok is False`).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Verdict`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict)]

### voxy.pronounce.heteronym_readings(language='fr')

voxy’s own heteronym table for `language`: `{word: {reading name: IPA}}`.

A short, hand-made list (French: *est*, *fils*, *plus*, *tous*, the  *-ent* verbs…);
merge a fuller one: `{**voxy.lexique.cached_lexique_heteronyms(path), **heteronym_readings()}`
(Lexique-derived, the hand-made readings winning), or one read with [`load_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.load_readings).

```pycon
>>> heteronym_readings("fr")["est"]["noun"]
'ɛst'
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.pronounce.known_symbols(ipa, vocab)

The symbols of `ipa` the recogniser knows, longest first; stress marks, spaces
and anything else it never emits are dropped.

```pycon
>>> known_symbols("ˈtʁist ɛ", ["<pad>", "t", "ʁ", "i", "s", "ɛ"])
['t', 'ʁ', 'i', 's', 't', 'ɛ']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.pronounce.load_readings(path)

Heteronym readings `{word: {reading name: IPA}}` from a caller’s file.

A `.json` file holds that mapping; any other file is tab-separated
`word<TAB>reading name<TAB>IPA`, one reading per line (`#` lines and blank
lines skipped), e.g. a list derived from Lexique (`voxy.lexique.cached_lexique_heteronyms`
builds one from your copy; voxy ships no Lexique data).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.pronounce.log_probs_from_path(path, `*`, vocab_size, confidence=0.9)

Log-probabilities of a recogniser that hears `path` (one id per frame).

A test and doctest helper: each frame gives `confidence` to its id and shares
the rest evenly.

```pycon
>>> log_probs_from_path([0], vocab_size=2).round(2).tolist()
[[-0.11, -2.3]]
```

* **Return type:**
  `ndarray`

### voxy.pronounce.normal_word(word)

`word` as compared with ASR words: stripped, edge punctuation off, casefolded.

```pycon
>>> normal_word(" Smith’s,")
"smith's"
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.pronounce.phoneme_emitter(`*`, model='facebook/wav2vec2-lv-60-espeak-cv-ft', threads=None, rootdir=None)

The default [`Emitter`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Emitter): the wav2vec2 phoneme recogniser in its own env.

The env (torch, transformers) is built on first use under the data root, and the
model weights download from the Hugging Face hub then.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]

### voxy.pronounce.phrase_readings(log_probs, vocab, readings, `*`, before='', after='', blank=None)

Each reading’s CTC log-likelihood as the whole phrase `before + reading + after`.

The words around the flagged one are written out (IPA) and are the same in every
candidate, so the comparison isolates the word: its neighbours’ sounds cannot be
credited to a longer reading, as they are when the word is cropped or spotted alone.

```pycon
>>> vocab = ["<pad>", "ɛ", "s", "t", "l", "ə"]
>>> lp = log_probs_from_path([2, 3, 1, 4, 5], vocab_size=6)  # "(trist)e" s t ɛ l ə
>>> s = phrase_readings(lp, vocab, {"verb": "ɛ", "noun": "ɛst"}, before="st", after="lə")
>>> s["verb"] > s["noun"]
True
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### voxy.pronounce.phrase_scorer(`*`, emitter, phonemize=None, language='fr', elisions=None, context=1, padding=0.08, margin=2.0)

Each reading as the whole phrase around the word ([`phrase_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phrase_readings)), the
`context` words on each side written out by `phonemize` in `language`.

The neighbours are the same in every candidate, so only the word decides.
`phonemize` defaults to [`espeak_phonemizer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.espeak_phonemizer) (its worker starts on the first
call); it must give one IPA per text, or a `ValueError` is raised. An elided
clitic next to the word (`l'` before `Est`) is written from `elisions`
(default `ELISIONS[language]`, see [`spoken_context()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spoken_context)).

* **Return type:**
  [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)

### voxy.pronounce.reading_name(name)

The reading a name stands for: `"verb~liaison"` is a variant of `"verb"`.

```pycon
>>> reading_name("verb~liaison"), reading_name("noun")
('verb', 'noun')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.pronounce.reading_scorer(scoring='phrase', \*\*options)

The [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer) named `scoring` in [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS), made with `options`.

```pycon
>>> reading_scorer("crop", emitter=None).margin
0.5
```

* **Return type:**
  [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)

### voxy.pronounce.render_verified(lines, \*, render, verify=None, checks=None, emitter=None, words_of=<function \_transcribed_words>, max_attempts=3, scorer='phrase', margin=None)

Render each line, and re-render the ones whose flagged words came out wrong.

After each render, `verify(text, audio, line)` says what the audio did with each
flagged word ([`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)); the line is rendered again while a word is
decidedly misread (`f.ok is False`), up to `max_attempts` renders. A blank line
is not rendered (line numbers still count it, as `flag_risks` does).
[`LineTakes.chosen`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.LineTakes.chosen) is the take to keep; [`LineTakes.verified`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.LineTakes.verified) also
requires each expected reading to be confirmed (a word ASR did not find, or the
recogniser could not decide, leaves the line unverified rather than retried).

* **Parameters:**
  * **lines** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The lines to speak, in order (line numbers start at 1).
  * **render** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)]) – `(text, line, attempt) -> audio path`; each call should give a
    new take (a new seed, or a service’s own variation).
    [`speech_renderer()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.speech_renderer) adapts a [`voxy.base.SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel).
  * **verify** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Finding`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Finding)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A [`Verifier`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verifier). Default [`audit_verifier()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit_verifier) `(lines)`, which
    flags the line’s heteronyms itself and tells the occurrences of a word
    apart (“l’Est” from “est”); build it yourself to pass `audit`’s options
    (`readings`, `expected`, `detectors`…).
  * **checks** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Legacy, instead of `verify`: by line number, the words to check by
    spelling ([`checks_by_line()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_by_line)); [`checks_verifier()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_verifier) adapts them.
  * **emitter** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The phoneme recogniser for a `scorer` given by name; default
    [`phoneme_emitter()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phoneme_emitter).
  * **words_of** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]]) – `audio -> timed words`; the default transcribes with
    `voxy.refprep.transcribe`.
  * **max_attempts** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Renders of one line at most.
  * **scorer** ([`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – As in [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) (default: phrase scoring, its neighbours
    written out by the real espeak worker, so offline tests inject
    `phrase_scorer(emitter=..., phonemize=fake)` or use `"crop"`). They
    default the default verifier and `checks`; a `verify` has its own.
  * **margin** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As in [`audit()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit) (default: phrase scoring, its neighbours
    written out by the real espeak worker, so offline tests inject
    `phrase_scorer(emitter=..., phonemize=fake)` or use `"crop"`). They
    default the default verifier and `checks`; a `verify` has its own.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – For a bad `max_attempts`, both `verify` and `checks`, or (from
      [`audit_verifier()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.audit_verifier), when it is built) an expected reading the readings
      table does not have: all before the first render.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`LineTakes`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.LineTakes)]

```pycon
>>> heard = {"est": "ɛ"}  # a fake recogniser: what each word sounds like
>>> def emitter(audio, start, end):
...     vocab = ["<pad>", "ɛ", "s", "t", "l"]
...     path = [vocab.index(s) for s in "l" + heard["est"]]
...     return log_probs_from_path(path, vocab_size=5), vocab
>>> def render(text, line, attempt):
...     heard["est"] = "ɛst" if attempt else "ɛ"  # the second take is right
...     return f"take-{line}-{attempt}.wav"
>>> words = lambda audio: [{"start": 0.0, "end": 0.1, "text": "L'"},
...                        {"start": 0.1, "end": 0.3, "text": "Est"}]
>>> phonemize = lambda texts, language: ["l" for _ in texts]  # a fake espeak
>>> scorer = phrase_scorer(emitter=emitter, phonemize=phonemize)
>>> verify = audit_verifier(["L'Est"], words_of=words, scorer=scorer,
...                         readings={"est": {"verb": "ɛ", "noun": "ɛst"}},
...                         expected={"l'est": "noun"})
>>> [result] = render_verified(["L'Est"], render=render, verify=verify)
>>> [t.audio for t in result.takes], result.chosen.attempt, result.verified
(['take-1-0.wav', 'take-1-1.wav'], 1, True)
```

### voxy.pronounce.score_readings(log_probs, vocab, readings, `*`, blank=None)

Each reading’s CTC log-likelihood per target symbol (higher is better).

Normalising by length keeps a longer reading (“ɛst”) from losing to a shorter one
(“ɛ”) just for having more symbols to pay for. `blank` defaults to the id of
[`BLANK_SYMBOL`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.BLANK_SYMBOL) in `vocab` (0 if it has none).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### voxy.pronounce.speech_renderer(model, voice=None, `*`, outdir=None, take_kwarg=None, \*\*synthesize_kwargs)

A `render` for [`render_verified()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.render_verified) over a [`voxy.base.SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel).

Each take is saved as `<outdir>/<line>-<attempt>.<format>` (default outdir: a
new folder per renderer under `voxy_cache_dir("takes")`, so runs never
overwrite each other’s takes). With `take_kwarg` (e.g. `"seed"`), the attempt
number is passed to `model.synthesize` under that name, so a seeded model gives
a new take; without it, the model is simply called again.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.pronounce.split_elisions(words, `*`, elisions=(), pronouns=(), whole=())

Timed words split at each elision of `elisions` and before `pronouns`, as
`_text_parts()` splits the text, so [`align_words()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.align_words) can match them.

Whisper’s `" l" | "'est"` becomes `" l'" | "est"` (the apostrophe moved back);
a word heard whole, `" l'est"`, becomes `" l'"` (empty, at its start) and
`"est"` (its whole span); `" Est-ce"` heard whole becomes `" Est"` (its whole
span) and `"-ce"` (empty, at its end, or where the next word starts if that is
earlier), and `" Est-" | "ce"` becomes `" Est" | "-ce"`.
Other apostrophes (an English opening quote) are left alone.

```pycon
>>> words = [{"text": " à", "start": 0, "end": 1}, {"text": " l", "start": 1, "end": 2},
...          {"text": "'est", "start": 2, "end": 3}, {"text": " l'est", "start": 3, "end": 4},
...          {"text": " 'War", "start": 4, "end": 5}]
>>> [(w["text"], w["start"], w["end"]) for w in split_elisions(words, elisions={"l'": "l"})]
[(' à', 0, 1), (" l'", 1, 2), ('est', 2, 3), (" l'", 3, 3), ('est', 3, 4), (" 'War", 4, 5)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.pronounce.spoken_context(words, `*`, elisions=None)

`(text, tail)`: what `words` say, for a phonemizer, and the IPA of an elided
clitic they end with.

A clitic of `elisions` (`{clitic: IPA}`, e.g. `ELISIONS["fr"]`) that ASR split
from its word is joined back to it, whichever side the apostrophe went
(`L'` | `homme`, or Whisper’s `l` | `'aube`). One left at the end (its word
is the flagged one, or outside the window) is written from `elisions` instead of
being left to the phonemizer, which reads a standalone `l'` as /ɛl/. Anything
not in `elisions` (an English quote, `James'`) is left as it is. A word that ASR
split at its hyphen (`Est` | `-ce`) is joined back too.

```pycon
>>> fr = {"l'": "l", "d'": "d"}
>>> spoken_context([{"text": " L'"}, {"text": " homme,"}, {"text": " d’"}], elisions=fr)
("L'homme", 'd')
>>> spoken_context([{"text": " avant"}, {"text": " l"}, {"text": "'aube."}], elisions=fr)
("avant l'aube", '')
>>> spoken_context([{"text": " read"}, {"text": " 'War"}], elisions=fr)
("read 'War", '')
>>> spoken_context([{"text": " qu'est"}, {"text": "-ce"}, {"text": " que"}])
("qu'est-ce que", '')
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.pronounce.spot_log_likelihood(log_probs, target, `*`, blank=0, filler_penalty=None)

`log P` of `target` said somewhere in `log_probs`, the rest being filler.

Keyword spotting under CTC: frames before and after the target are explained by a
filler that takes each frame’s best symbol at a cost of `filler_penalty` nats.
Scoring a word inside a window that holds its neighbours, a reading wins by
matching phonemes that are really there, not by the window’s edges: a crop cut
from loose ASR word times otherwise favours the longer reading (/ɛst/ over /ɛ/).

```pycon
>>> vocab = ["<pad>", "ɛ", "s", "t", "l"]
>>> lp = log_probs_from_path([4, 1, 0, 4], vocab_size=5)  # "l ɛ l": the verb
>>> verb, noun = (spot_log_likelihood(lp, tokenize_phonemes(r, vocab)) for r in ("ɛ", "ɛst"))
>>> verb > noun
True
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.pronounce.spot_readings(log_probs, vocab, readings, `*`, blank=None, filler_penalty=None)

Each reading’s [`spot_log_likelihood()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_log_likelihood), less that of filler alone (higher is better).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### voxy.pronounce.spot_scorer(`*`, emitter, context=1, padding=0.08, filler_penalty=1.0, margin=2.0)

The reading spotted in the window of `context` words on each side, the rest
left to filler ([`spot_readings()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.spot_readings)); a neighbour’s /s/ or /t/ can still be
credited to the longer reading.

* **Return type:**
  [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer)

### voxy.pronounce.timed_words(segments)

The timed words of ASR segments (`voxy.refprep.transcribe`’s output).

Words without times are dropped; a segment with no timed word counts as one word.

```pycon
>>> timed_words([{"words": [{"start": 0.0, "end": 0.2, "text": "a"},
...                         {"start": None, "end": None, "text": "b"}]},
...              {"start": 1.0, "end": 2.0, "text": "c", "words": []}])
[{'start': 0.0, 'end': 0.2, 'text': 'a'}, {'start': 1.0, 'end': 2.0, 'text': 'c'}]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]

### voxy.pronounce.tokenize_phonemes(reading, vocab)

Vocabulary ids of an IPA `reading`, longest symbol first; spaces are ignored.

A reading may also be given as a sequence of symbols. Raises `ValueError` on a
symbol the recogniser does not know, since it could never be heard.

```pycon
>>> tokenize_phonemes("ɛ̃s", ["<pad>", "ɛ", "ɛ̃", "s"])
[2, 3]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.pronounce.verify_words(audio, checks, `*`, words, emitter=None, scorer='phrase', margin=None)

Verdicts for each `(word, readings, expected)` at each place ASR found it.

* **Parameters:**
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)) – The render.
  * **checks** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]]) – The words to check, each with its candidate readings
    (`{name: IPA}`) and the reading it should have (or None to just
    report). [`checks_from_risks()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.checks_from_risks) builds them from `flag_risks`.
  * **words** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]) – Timed words of the render (`transcribe(audio)`’s segments’ words).
  * **emitter** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(audio, start, end) -> (log_probs, vocab)` for a `scorer`
    given by name; default [`phoneme_emitter()`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.phoneme_emitter).
  * **scorer** ([`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – How each reading is scored: a [`Scorer`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Scorer), or a name in
    [`SCORERS`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.SCORERS) (default `"phrase"`: the whole phrase around the word,
    its neighbours written out by the real espeak worker, so offline tests
    inject `phrase_scorer(emitter=..., phonemize=fake)` or use `"crop"`).
  * **margin** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – See [`Verdict.decided`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict.decided); default `scorer.margin`.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Verdict`](_autosummary/voxy.pronounce.html.md#voxy.pronounce.Verdict)]

### voxy.pronounce.word_indices(words, word)

Indices of the ASR words matching `word` (case and punctuation aside).

```pycon
>>> word_indices([{"text": " Il"}, {"text": " est,"}, {"text": "Est"}], "est")
[1, 2]
>>> word_indices([{"text": " est…"}], "est")
[0]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.pronounce.word_spans(words, word)

`(start, end)` of every ASR word matching `word` (case and punctuation aside).

`words` are timed words as `voxy.refprep.transcribe` gives them
(`{"start", "end", "text", ...}`).

```pycon
>>> word_spans([{"start": 0.1, "end": 0.3, "text": " Est,"}], "est")
[(0.1, 0.3)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]


# _autosummary/voxy.refprep.html.md

# voxy.refprep

Prepare a speaker’s recordings for cloning and fine-tuning: clean, cut, transcribe, score.

```pycon
>>> from voxy import refprep
>>> clips = refprep.prepare_reference(["tape1.m4a", "tape2.mp3"], voice="ada")
>>> ref = refprep.best_references(clips)[0]
>>> ref["path"], ref["text"], ref["score"]
```

The steps, each a function you can call alone or replace:

1. `condition` (ffmpeg): any format to mono PCM WAV at `sample_rate`, with a
   high-pass, optional denoising (`denoise=`: ‘afftdn’, ‘anlmdn’, ‘deepfilternet’, or None) and
   loudness normalisation (EBU R128, `loudness_lufs`).
2. `transcribe`: timed segments and words from a local Whisper (scribed’s
   faster-whisper backend, in its own environment, see `voxy.envs`).
3. `speaker` (optional, `voxy.speakers.speaker_filter`): marks words, and
   untranscribed stretches, spoken by someone other than the target voice.
4. `plan_clips`: cut points at sentence/segment boundaries, so each clip is
   `min_seconds`-`max_seconds` long, carries its exact text, and never
   contains a marked word.
5. `score_clip`: duration, signal-to-noise estimate, clipping, level, ASR
   confidence, speaking rate and (with a speaker step) the speaker match,
   folded into a `score` in [0, 1].

`prepare_reference` runs them all and saves the clips plus `manifest.jsonl` in
the voice’s samples store (`voxy.stores.samples_store`), so any backend (a
reference clip) and fine-tuning (`voxy.finetune`, the whole set) read the same data.
It only ever adds to the store, keeping every run; `latest_runs` gives each source’s
latest run. `forget` (a source’s clips) and `forget_orphans` (keys no manifest entry
claims, listed by `orphans`) are the only functions that delete clips; edit the
manifest by hand and the clips of the entries you removed become orphans.

### Module Attributes

| [`SPEAKER_SCORE_RANGE`](_autosummary/voxy.refprep.html.md#voxy.refprep.SPEAKER_SCORE_RANGE)   | Speaker similarity mapped to the score's `speaker` part (0 at the low end, 1 at the high).                                                                                                                                |
|------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`SLUG_PATTERN`](_autosummary/voxy.refprep.html.md#voxy.refprep.SLUG_PATTERN)          | The slugs this module gives sources (see `_slug`), and the clip keys made from them.                                                                                                                                      |
| [`RUN_ID_TIME_FORMAT`](_autosummary/voxy.refprep.html.md#voxy.refprep.RUN_ID_TIME_FORMAT)    | its UTC start time to the microsecond, plus random hex characters, so ids sort by time and two runs never share one.                                                                                                      |
| [`LEGACY_RUN`](_autosummary/voxy.refprep.html.md#voxy.refprep.LEGACY_RUN)            | `forget(..., run=LEGACY_RUN)` selects entries written before runs were recorded (no `run` field), matching even a relative `source` exactly as it was typed.                                                              |
| [`PENDING_PREFIX`](_autosummary/voxy.refprep.html.md#voxy.refprep.PENDING_PREFIX)        | A running `prepare_reference` keeps a marker at `pending/<run>.json` (its run id, UTC start time and the slugs it reserved) until it finishes, so `orphans` does not take its keys, not yet in the manifest, for orphans. |
| [`UNICODE_FORM`](_autosummary/voxy.refprep.html.md#voxy.refprep.UNICODE_FORM)          | Names are compared in this Unicode normal form (APFS stores either; users type NFC).                                                                                                                                      |
| [`ATOMIC_TMP_SUFFIX`](_autosummary/voxy.refprep.html.md#voxy.refprep.ATOMIC_TMP_SUFFIX)     | Suffix of the temporary file an atomic write goes through (its name starts with `.`).                                                                                                                                     |
| [`ATOMIC_FILE_MODE`](_autosummary/voxy.refprep.html.md#voxy.refprep.ATOMIC_FILE_MODE)      | File mode of a file written atomically (`mkstemp` would leave it 0600).                                                                                                                                                   |
| [`DENOISE_FILTERS`](_autosummary/voxy.refprep.html.md#voxy.refprep.DENOISE_FILTERS)       | no denoising).                                                                                                                                                                                                            |
| [`DF_SAMPLE_RATE`](_autosummary/voxy.refprep.html.md#voxy.refprep.DF_SAMPLE_RATE)        | DeepFilterNet works at 48 kHz; it needs an old torch/torchaudio pair, hence its own env.                                                                                                                                  |

### Functions

| [`best_references`](_autosummary/voxy.refprep.html.md#voxy.refprep.best_references)(manifest, \*[, n, ...])            | The `n` best clips for zero-shot reference (length in range, best score first).                                                                                                                                                                                                                                                                                                                                       |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`close_asr`](_autosummary/voxy.refprep.html.md#voxy.refprep.close_asr)()                                        | Stop the transcription workers (free their memory).                                                                                                                                                                                                                                                                                                                                                                   |
| [`condition`](_autosummary/voxy.refprep.html.md#voxy.refprep.condition)(src, dst, \*[, sample_rate, start, ...]) | Convert `src` (any format ffmpeg reads) to clean mono 16-bit WAV at `dst`.                                                                                                                                                                                                                                                                                                                                            |
| [`conditioning_filters`](_autosummary/voxy.refprep.html.md#voxy.refprep.conditioning_filters)(\*[, denoise, ...])           | The ffmpeg audio filter chain for `condition`.                                                                                                                                                                                                                                                                                                                                                                        |
| [`deepfilternet_denoise`](_autosummary/voxy.refprep.html.md#voxy.refprep.deepfilternet_denoise)(src, dst, \*[, ...])         | Denoise the 48 kHz WAV `src` into `dst` with DeepFilterNet 3.                                                                                                                                                                                                                                                                                                                                                         |
| [`forget`](_autosummary/voxy.refprep.html.md#voxy.refprep.forget)(samples, source, \*[, run, dry_run, log])   | Remove `source`'s clips (only those of one `run`, if given) from a samples store: its manifest entries, their clip keys and the source's conditioned key.                                                                                                                                                                                                                                                             |
| [`forget_orphans`](_autosummary/voxy.refprep.html.md#voxy.refprep.forget_orphans)(samples, \*[, dry_run, ...])        | Delete the `orphans` of a samples store, and the stale pending markers (those older than `stale_after` seconds); return their keys.                                                                                                                                                                                                                                                                                   |
| [`latest_runs`](_autosummary/voxy.refprep.html.md#voxy.refprep.latest_runs)(manifest)                              | `manifest` with, per source, only the entries of its most recent run.                                                                                                                                                                                                                                                                                                                                                 |
| [`load_manifest`](_autosummary/voxy.refprep.html.md#voxy.refprep.load_manifest)(samples)                             | The manifest saved by `prepare_reference` in a samples store.                                                                                                                                                                                                                                                                                                                                                         |
| [`orphans`](_autosummary/voxy.refprep.html.md#voxy.refprep.orphans)(samples, \*[, stale_after])                | The keys of this module's own form (`clips/<slug>-NNNN.wav`, `conditioned/<slug>.wav`) whose slug no manifest entry and no live pending marker uses, sorted.                                                                                                                                                                                                                                                          |
| [`partial_transcribe`](_autosummary/voxy.refprep.html.md#voxy.refprep.partial_transcribe)([rootdir])                      | The default transcriber, bound to a data root.                                                                                                                                                                                                                                                                                                                                                                        |
| [`plan_clips`](_autosummary/voxy.refprep.html.md#voxy.refprep.plan_clips)(segments, \*[, min_seconds, ...])       | Clips `[{start, end, text, words}]` cut between words, ending sentences where possible.                                                                                                                                                                                                                                                                                                                               |
| [`prepare_reference`](_autosummary/voxy.refprep.html.md#voxy.refprep.prepare_reference)(sources, \*[, voice, ...])       | Condition, transcribe, cut and score `sources`; save clips and manifest; return it.                                                                                                                                                                                                                                                                                                                                   |
| [`score_clip`](_autosummary/voxy.refprep.html.md#voxy.refprep.score_clip)(samples, sample_rate, \*[, words, ...]) | Quality measures of a clip, and their combination `score` in [0, 1].                                                                                                                                                                                                                                                                                                                                                  |
| [`source_identity`](_autosummary/voxy.refprep.html.md#voxy.refprep.source_identity)(source)                            | What tells sources apart: the real path (so a relative and an absolute path, or a symlink, to one file are one source), spelled as the filesystem stores it when the file exists (so `Talk.wav` and `talk.wav` typed for one file on a case-insensitive filesystem are one source), then in Unicode normal form `UNICODE_FORM` (so an NFC and an NFD spelling of `Café.wav` are one source), then `os.path.normcase`. |
| [`summarize`](_autosummary/voxy.refprep.html.md#voxy.refprep.summarize)(manifest)                                | Totals for a manifest: clips, minutes, minutes above score thresholds.                                                                                                                                                                                                                                                                                                                                                |
| [`transcribe`](_autosummary/voxy.refprep.html.md#voxy.refprep.transcribe)(audio, \*[, language, model, ...])      | Timed segments `[{start, end, text, confidence, words: [...]}, ...]` of `audio`.                                                                                                                                                                                                                                                                                                                                      |
| [`transcribe_text`](_autosummary/voxy.refprep.html.md#voxy.refprep.transcribe_text)(audio, \*\*kwargs)                 | The transcript of `audio` as one string.                                                                                                                                                                                                                                                                                                                                                                              |
| [`unique_slugs`](_autosummary/voxy.refprep.html.md#voxy.refprep.unique_slugs)(sources, \*[, reserved])              | One distinct slug per source: the file's stem, plus parent folders only within a group of sources sharing a stem (stem tracks: every one is `vocals.wav`), numbered where folders cannot tell them apart.                                                                                                                                                                                                             |
| [`with_deepfilternet`](_autosummary/voxy.refprep.html.md#voxy.refprep.with_deepfilternet)([conditioner, denoiser, ...])   | A `conditioner` that denoises with DeepFilterNet between two ffmpeg passes.                                                                                                                                                                                                                                                                                                                                           |

### voxy.refprep.ATOMIC_FILE_MODE *= 420*

File mode of a file written atomically (`mkstemp` would leave it 0600).

### voxy.refprep.ATOMIC_TMP_SUFFIX *= '.tmp'*

Suffix of the temporary file an atomic write goes through (its name starts with `.`).

### voxy.refprep.DENOISE_FILTERS *= {'afftdn': ['afftdn=nr=12:nf=-50:tn=1'], 'anlmdn': ['anlmdn=s=0.0005'], 'deepfilternet': [], None: []}*

no denoising).

* **Type:**
  ffmpeg filters for each `denoise` strategy (None

### voxy.refprep.DF_SAMPLE_RATE *= 48000*

DeepFilterNet works at 48 kHz; it needs an old torch/torchaudio pair, hence its own env.

### voxy.refprep.LEGACY_RUN *= 'legacy'*

`forget(..., run=LEGACY_RUN)` selects entries written before runs were recorded
(no `run` field), matching even a relative `source` exactly as it was typed.
Older voxy rewrote the whole manifest on every call, so such entries all come from
one call, in one folder: a relative string among them names one file.

### voxy.refprep.PENDING_PREFIX *= 'pending/'*

A running `prepare_reference` keeps a marker at `pending/<run>.json` (its run id,
UTC start time and the slugs it reserved) until it finishes, so `orphans` does not
take its keys, not yet in the manifest, for orphans. A crashed run leaves its marker;
one older than `PENDING_STALE_S` seconds is stale and claims nothing.

### voxy.refprep.RUN_ID_TIME_FORMAT *= '%Y%m%dT%H%M%S.%fZ'*

its UTC start time to the microsecond, plus
random hex characters, so ids sort by time and two runs never share one.

* **Type:**
  A run id (`run` in each manifest entry)

### voxy.refprep.SLUG_PATTERN *= re.compile('[a-z0-9-]+')*

The slugs this module gives sources (see `_slug`), and the clip keys made from them.

### voxy.refprep.SPEAKER_SCORE_RANGE *= (0.3, 0.7)*

Speaker similarity mapped to the score’s `speaker` part (0 at the low end, 1 at the high).

### voxy.refprep.UNICODE_FORM *= 'NFC'*

Names are compared in this Unicode normal form (APFS stores either; users type NFC).

### voxy.refprep.best_references(manifest, `*`, n=3, min_seconds=5.0, max_seconds=12.0, min_score=0.0, latest_only=True)

The `n` best clips for zero-shot reference (length in range, best score first).

With `latest_only` (the default) it picks from `latest_runs(manifest)`: an older
run of a source is the same audio cut again, so its clips would come back as
near-duplicates of the newer ones, and the newer run is the one made with the
current settings. A reference saved from an older run stays valid either way (its
key and bytes are kept); pass `latest_only=False` to choose among every run.

```pycon
>>> m = [{"duration": 8, "score": 0.7}, {"duration": 2, "score": 0.9},
...      {"duration": 10, "score": 0.8}]
>>> [c["score"] for c in best_references(m, n=2)]
[0.8, 0.7]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.refprep.close_asr()

Stop the transcription workers (free their memory).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.refprep.condition(src, dst, `*`, sample_rate=24000, start=None, duration=None, filters=None, run=None)

Convert `src` (any format ffmpeg reads) to clean mono 16-bit WAV at `dst`.

`run` replaces the fleet’s ffmpeg runner (`run(cmd, check=True)`).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.refprep.conditioning_filters(`*`, denoise='afftdn', loudness_lufs=-20.0, highpass_hz=70)

The ffmpeg audio filter chain for `condition`.

```pycon
>>> conditioning_filters(denoise=None, loudness_lufs=-20, highpass_hz=70)
['highpass=f=70', 'loudnorm=I=-20:TP=-1.5:LRA=11']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.refprep.deepfilternet_denoise(src, dst, \*, rootdir=None, threads=None, run=<function run>, ensure=<function ensure_env>)

Denoise the 48 kHz WAV `src` into `dst` with DeepFilterNet 3.

Runs the `deepFilter` command of the isolated `DF_ENV` (built once with
`uv` under the data root: see `voxy.envs`). One short call per file, so it needs
no resident worker.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.refprep.forget(samples, source, \*, run=None, dry_run=False, log=<built-in function print>)

Remove `source`’s clips (only those of one `run`, if given) from a samples
store: its manifest entries, their clip keys and the source’s conditioned key.
Returns the deleted keys (with `dry_run=True`: the keys it would delete, changing
nothing).

With `forget_orphans`, one of the only two functions in voxy that delete voice
samples (`prepare_reference` never does), so it is careful about what it deletes:

- entries match `source` by `source_identity` (real path, in the case the
  filesystem stores it): of their `source_path`, or, for entries an older voxy
  wrote without one, of their `source` only if it is absolute. A relative
  `source` names whatever file had that name where that run started, so such
  entries never match; they are logged, and `run=LEGACY_RUN` removes them
  deliberately (matching `source` exactly as recorded, as in
  `forget(samples, "vocals.wav", run=LEGACY_RUN)`);
- only keys of the form this module writes (`clips/<slug>-NNNN.wav`,
  `conditioned/<slug>.wav`), with a slug taken from a matched entry’s clip key, are
  deleted, never a top-level sample;
- a key a remaining entry names, or whose slug a remaining entry uses, is kept;
- one writer at a time: two processes changing one store at once can lose a
  manifest update (the store has no lock);
- the manifest is read just before it is written, and written first, so an
  interruption leaves unlisted files, never a manifest naming deleted ones.

```pycon
>>> store = {"clips/a-0001.wav": b"A", "conditioned/a.wav": b"C",
...          "clips/b-0001.wav": b"B", "tape1.wav": b"T"}
>>> store[MANIFEST_KEY] = _dump_manifest([
...     {"key": "clips/a-0001.wav", "slug": "a", "source": "/s/a.wav"},
...     {"key": "clips/b-0001.wav", "slug": "b", "source": "/s/b.wav"},
...     {"key": "tape1.wav", "source": "/s/a.wav"}])
>>> forget(store, "/s/a.wav", dry_run=True)
['clips/a-0001.wav', 'conditioned/a.wav']
>>> len(load_manifest(store)), len(store)
(3, 5)
>>> forget(store, "/s/a.wav")
['clips/a-0001.wav', 'conditioned/a.wav']
>>> [e["key"] for e in load_manifest(store)], sorted(store)
(['clips/b-0001.wav'], ['clips/b-0001.wav', 'manifest.jsonl', 'tape1.wav'])
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.refprep.forget_orphans(samples, `*`, dry_run=True, stale_after=21600)

Delete the `orphans` of a samples store, and the stale pending markers (those
older than `stale_after` seconds); return their keys. A dry run by default: it
returns what it would delete and changes nothing, so look first, then pass
`dry_run=False`.

**Removing entries from the manifest by hand makes their clips orphans**, which
`forget_orphans` then deletes, even if a saved voice profile’s `ref_audio` still
points at one. To drop a source’s clips, use `forget` (it lists, with
`dry_run=True`, exactly what it removes), never a hand edit of the manifest.

With `forget`, one of the only two functions in voxy that delete voice samples.
It refuses (raises, deleting nothing) where `orphans` does: a missing or empty
manifest beside unclaimed clip or conditioned keys, a manifest or pending marker it
cannot read. Keys a running `prepare_reference` reserved (its live marker) are
kept, but a run that is still going after `stale_after` seconds loses that claim.

```pycon
>>> store = {"conditioned/z.wav": b"", "clips/a-0001.wav": b"", "tape1.wav": b""}
>>> store[MANIFEST_KEY] = _dump_manifest([{"key": "clips/a-0001.wav"}])
>>> forget_orphans(store), sorted(store)
(['conditioned/z.wav'], ['clips/a-0001.wav', 'conditioned/z.wav', 'manifest.jsonl', 'tape1.wav'])
>>> forget_orphans(store, dry_run=False), sorted(store)
(['conditioned/z.wav'], ['clips/a-0001.wav', 'manifest.jsonl', 'tape1.wav'])
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.refprep.latest_runs(manifest)

`manifest` with, per source, only the entries of its most recent run.

`prepare_reference` keeps every run, so a source processed twice is in the
manifest twice (the same audio, cut again); consumers that want one copy of each
recording (training sets, reference picks, summaries) read this. Sources are told
apart by `source_identity` (of `source_path`, or an absolute `source`), so one
file recorded in two spellings on a case-insensitive filesystem is one source;
entries with no `run` count as one run older than any recorded one; entries whose
source cannot be known (none, or a relative path from an older voxy) are all kept.
Order is kept. A source whose newest run gave no clips keeps its older run’s
entries.

```pycon
>>> m = [{"key": "a1", "source_path": "/a", "run": "20260101T000000.000000Z-x"},
...      {"key": "a2", "source_path": "/a", "run": "20261101T000000.000000Z-y"},
...      {"key": "a0", "source_path": "/a"},
...      {"key": "b1", "source_path": "/b"},
...      {"key": "t", "source": "tape.wav"}]
>>> [e["key"] for e in latest_runs(m)]
['a2', 'b1', 't']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]

### voxy.refprep.load_manifest(samples)

The manifest saved by `prepare_reference` in a samples store.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.refprep.orphans(samples, `*`, stale_after=21600)

The keys of this module’s own form (`clips/<slug>-NNNN.wav`,
`conditioned/<slug>.wav`) whose slug no manifest entry and no live pending marker
uses, sorted.

**Removing entries from the manifest by hand makes their clips orphans**, which
`forget_orphans` then deletes, even if a saved voice profile’s `ref_audio` still
points at one. To drop a source’s clips, use `forget` (it lists, with
`dry_run=True`, exactly what it removes), never a hand edit of the manifest.

Where they come from: a run that failed part-way (the failing source’s conditioned
file and any clips it had cut), a source that gave no clips (its conditioned file),
a manifest edited by hand. `prepare_reference` never reuses their slugs and
`forget` never deletes them, since no entry names them. A key an entry names is
never an orphan (its slug is that entry’s), nor is any other key (a top-level
sample, the manifest). A running `prepare_reference` claims its slugs with a
pending marker (`PENDING_PREFIX`), so its keys not in the manifest yet are not
orphans; a marker older than `stale_after` seconds (a crashed run’s) claims
nothing.

It raises, rather than guess, when the manifest has a line that is not an object,
when a pending marker cannot be read, and when the manifest is missing or empty
while keys of this module’s form are unclaimed (a lost or truncated manifest would
otherwise make every clip an orphan).

```pycon
>>> store = {"clips/a-0001.wav": b"", "clips/x-0001.wav": b"", "conditioned/a.wav": b"",
...          "conditioned/z.wav": b"", "tape1.wav": b""}
>>> store[MANIFEST_KEY] = _dump_manifest([{"key": "clips/a-0001.wav", "slug": "a"}])
>>> orphans(store)
['clips/x-0001.wav', 'conditioned/z.wav']
>>> store["pending/r.json"] = _pending_marker("r", ["x"])  # a run is cutting x
>>> orphans(store), orphans(store, stale_after=0)
(['conditioned/z.wav'], ['clips/x-0001.wav', 'conditioned/z.wav'])
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.refprep.partial_transcribe(rootdir=None)

The default transcriber, bound to a data root.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### voxy.refprep.plan_clips(segments, `*`, min_seconds=3.0, max_seconds=12.0, pad_seconds=0.12, total_seconds=None)

Clips `[{start, end, text, words}]` cut between words, ending sentences where possible.

Words accumulate until the clip passes `min_seconds` and a word ends a
sentence (or the next word would push it past `max_seconds`). Cuts fall in
the pause between two words, padded by up to `pad_seconds`. A word marked
`keep=False` (someone else’s, see `voxy.speakers`) ends the clip before it,
and the next clip starts after it.

```pycon
>>> w = lambda s, e, t: {"start": s, "end": e, "text": t, "confidence": 0.9}
>>> segs = [{"words": [w(0, 1, "One"), w(1.1, 2, "two."), w(3, 4, "Three"),
...                    w(4.1, 5, "four.")], "start": 0, "end": 5, "text": ""}]
>>> [c["text"] for c in plan_clips(segs, min_seconds=1.5, max_seconds=3)]
['One two.', 'Three four.']
>>> segs[0]["words"].insert(2, {**w(2.2, 2.6, " yes"), "keep": False})
>>> [(c["text"], c["start"]) for c in plan_clips(segs, min_seconds=1.5, max_seconds=3)]
[('One two.', 0.0), ('Three four.', 2.88)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.refprep.prepare_reference(sources, \*, voice=None, samples=None, sample_rate=24000, denoise='afftdn', loudness_lufs=-20.0, min_seconds=3.0, max_seconds=12.0, language=None, transcriber=None, conditioner=None, speaker=None, rootdir=None, log=<built-in function print>)

Condition, transcribe, cut and score `sources`; save clips and manifest; return it.

* **Parameters:**
  * **sources** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)]) – Recordings, any format ffmpeg reads.
  * **voice** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice name: clips go to `samples_store(voice)`.
  * **samples** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A store to write to instead (`filename -> bytes`).
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Conditioning (see `condition`).
  * **denoise** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Conditioning (see `condition`).
  * **loudness_lufs** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Conditioning (see `condition`).
  * **min_seconds** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Clip length bounds.
  * **max_seconds** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Clip length bounds.
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Force the ASR language (default: detected).
  * **transcriber** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(wav_path, language=) -> segments` (default `transcribe`).
  * **conditioner** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(src, dst, sample_rate=, filters=) -> path` (default `condition`).
  * **speaker** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(wav_path, segments) -> segments` marking other voices’ words
    (`voxy.speakers.speaker_filter`); None keeps every voice.
* **Returns:**
  one dict per clip (`key`, `path` if on disk, `text`,
  `source` as given, `source_path` (its `source_identity`), `slug`,
  `run` (one id per call), `start`, `end`, and the `score_clip`
  measures), best first, earlier runs’ entries included.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

It never deletes or overwrites anything in the store. Run again into the same store
(another recording, or the same file again), it gives this run’s sources fresh slugs
that no manifest entry and no clip or conditioned key in the store already uses, so
every earlier clip keeps its key and its bytes, and saved reference profiles
(`ref_audio` + `ref_text`) stay valid. The manifest keeps every earlier entry and
gets each source’s new ones as soon as that source is done (re-read just before
each write, so a `forget` or another run that finished meanwhile is not undone):
a run that fails part-way leaves its finished sources recorded, and only the
failing source’s keys (its conditioned file, any clips already cut) in no manifest,
which `orphans` lists and `forget_orphans` removes. Re-processing a source
therefore adds clips beside its earlier ones; consumers read
`latest_runs(manifest)` to see one run per source, and
`forget(samples, source, run=...)` removes the others explicitly. A file given
twice in one call (by `source_identity`) is processed once. While it runs, a
pending marker (`pending/<run>.json`: run id, start time, reserved slugs) keeps
`forget_orphans` off its keys; it is removed when the run finishes, and a crashed
run’s marker stays (showing the crash) until it is stale (`PENDING_STALE_S`).

### voxy.refprep.score_clip(samples, sample_rate, `*`, words=(), text='', min_seconds=3.0, max_seconds=12.0)

Quality measures of a clip, and their combination `score` in [0, 1].

- `snr_db`: loud-frame level minus quiet-frame level (speech vs floor).
- `clipped`: fraction of samples at full scale.
- `level_db`: level of the loud frames.
- `asr_confidence`: mean Whisper word probability (low: mumbling, noise, music).
- `chars_per_second`: speaking rate (outliers: bad alignment).
- `speaker_similarity`: lowest match of a word to the target voice (words
  annotated by `voxy.speakers`; None otherwise).

```pycon
>>> rng = np.random.default_rng(0)
>>> speechy = np.concatenate([0.3 * rng.standard_normal(40000), 0.001 * rng.standard_normal(8000)])
>>> s = score_clip(speechy, 8000, text="x" * 70)
>>> s["snr_db"] > 30, 0 < s["score"] <= 1
(True, True)
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.refprep.source_identity(source)

What tells sources apart: the real path (so a relative and an absolute path, or
a symlink, to one file are one source), spelled as the filesystem stores it when
the file exists (so `Talk.wav` and `talk.wav` typed for one file on a
case-insensitive filesystem are one source), then in Unicode normal form
`UNICODE_FORM` (so an NFC and an NFD spelling of `Café.wav` are one source), then
`os.path.normcase`. A file that does not exist (any more) falls back to its real
path as typed.

```pycon
>>> source_identity("/no/such/Dir/a.wav") == os.path.normcase(
...     os.path.realpath("/no/such/Dir/a.wav"))
True
>>> source_identity("/no/Cafe\u0301.wav") == source_identity("/no/Caf\u00e9.wav")
True
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.refprep.summarize(manifest)

Totals for a manifest: clips, minutes, minutes above score thresholds.

```pycon
>>> summarize([{"duration": 60, "score": 0.9}, {"duration": 30, "score": 0.4}])
{'clips': 2, 'minutes': 1.5, 'minutes_score_0.5+': 1.0, 'minutes_score_0.7+': 1.0}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.refprep.transcribe(audio, `*`, language=None, model='large-v3-turbo', threads=None, rootdir=None)

Timed segments `[{start, end, text, confidence, words: [...]}, ...]` of `audio`.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.refprep.transcribe_text(audio, \*\*kwargs)

The transcript of `audio` as one string.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.refprep.unique_slugs(sources, `*`, reserved=())

One distinct slug per source: the file’s stem, plus parent folders only within a
group of sources sharing a stem (stem tracks: every one is `vocals.wav`), numbered
where folders cannot tell them apart. Slugs never climb past what separates a group,
and a source whose stem is unique keeps it.

```pycon
>>> unique_slugs(["/s/one/vocals.wav", "/s/two/vocals.wav", "/s/talk.m4a"])
['one-vocals', 'two-vocals', 'talk']
>>> unique_slugs(["/Users/x/audio/talk.m4a", "/Users/x/audio/talk.wav"])
['talk', 'talk-2']
>>> unique_slugs(["/s/a.wav", "/s/a.wav", "/s/a-2.wav"])
['a', 'a-3', 'a-2']
```

`reserved` slugs (already used in the store) are never given out:

```pycon
>>> unique_slugs(["/t/vocals.wav"], reserved=["vocals"])
['vocals-2']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.refprep.with_deepfilternet(conditioner=None, `*`, denoiser=None, rootdir=None)

A `conditioner` that denoises with DeepFilterNet between two ffmpeg passes.

Pass 1 converts the source to a 48 kHz mono WAV (no filters); DeepFilterNet cleans
it; pass 2 applies the usual `filters` (high-pass, loudness) and resamples to
`sample_rate`. `conditioner` (default [`condition()`](_autosummary/voxy.refprep.html.md#voxy.refprep.condition)) does both ffmpeg passes.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]


# _autosummary/voxy.say_model.html.md

# voxy.say_model

Local speech with the macOS `say` command: free, offline, no API key, no deps.

Good for previews and drafts before spending credits on a cloud voice. Voices are
the system’s (`say -v '?'`): e.g. “Samantha”, “Daniel”, “Karen”.

```pycon
>>> SaySpeechModel(run=lambda *a, **k: None).dflt_voice
'Samantha'
```

### Functions

| [`parse_say_voices`](_autosummary/voxy.say_model.html.md#voxy.say_model.parse_say_voices)(listing)   | Parse `say -v '?'` output.   |
|------------------------------------------------------------------------------|------------------------------|

### Classes

| [`SaySpeechModel`](_autosummary/voxy.say_model.html.md#voxy.say_model.SaySpeechModel)(\*[, voice, sample_rate, run])   | macOS `say` as a voxy backend.   |
|--------------------------------------------------------------------------------------------------|----------------------------------|

### *class* voxy.say_model.SaySpeechModel(`*`, voice='Samantha', sample_rate=22050, run=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

macOS `say` as a voxy backend.

* **Parameters:**
  * **voice** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Default system voice.
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Output WAV sample rate.
  * **run** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `subprocess.run`-like callable (tests inject a fake).

#### cache_settings(text, \*\*synth_kwargs)

The settings of this model that reach the audio of `text`, for the key of the
speech cache ([`voxy.speech_cache`](_autosummary/voxy.speech_cache.html.md#module-voxy.speech_cache)).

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
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'say'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

WAV speech from `say` (`voice`: a system voice name or profile).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.say_model.parse_say_voices(listing)

Parse `say -v '?'` output.

```pycon
>>> [v.name for v in parse_say_voices("Albert              en_US    # Hello!\n"
...                                     "Eddy (English (US)) en_US    # Hi!\n")]
['Albert', 'Eddy (English (US))']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`VoiceInfo`](_autosummary/voxy.base.html.md#voxy.base.VoiceInfo)]


# _autosummary/voxy.score.html.md

# voxy.score

Scores for singing: the notes of a melody (pitch, timing, word) in the form voxy’s
singing backends take, read from MIDI, MusicXML or plain code.

A `Note` is one sung note in absolute seconds: its MIDI pitch, the word sung on it,
and whether the word starts on it (`starts_word`) or continues from the note
before (a melisma, or the later syllables of a word). Rests are the gaps between
notes. A singing backend turns a list of notes into its own input format
(`voxy.soulx.soulx_metadata` for SoulX-Singer).

```pycon
>>> from voxy.score import read_score
>>> notes = read_score("melody.mid", "Light a can-dle in the win-dow")
>>> notes = read_score("song.musicxml")         # the score's own lyrics
```

Reading a score is audiate’s job: `read_score` takes the sung line from
`audiate.sung_line` (its module docstring states the reading rules: which line,
which verse, repeats, melismas, karaoke files) and makes `Note``s of it. When
audiate is not sure (several candidate lines, a chord, a lyric on no note), it
raises and names the choices. ``read_score` (and `voxy.sing`) take them as
`track=`, `channel=`, `part=`, `verse=`, `chords=` and `score_voice=`
(audiate’s `voice=`: in voxy, `voice=` is the singer), and audiate’s errors
are reworded to match; for audiate’s other options read the line with
`audiate.sung_line` and pass the notes it returns. audiate is in the
`voxy[singing]` extra and imported only when a score is read or lyrics attached.

Lyrics given by hand are one whitespace-separated token per sung note: `can-dle`
spreads one word over two notes, a bare `-` (or `_`, `~`) holds the previous
word one more note (`audiate.sung.lyric_tokens`).

```pycon
>>> notes = notes_from_pitches([(64, 1), (67, 1), (60, 2)], bpm=120)
>>> [(n.start, n.dur, n.pitch) for n in notes]
[(0.0, 0.5, 64), (0.5, 0.5, 67), (1.0, 1.0, 60)]
```

### Module Attributes

| [`SCORE_READER`](_autosummary/voxy.score.html.md#voxy.score.SCORE_READER)     | The module that reads scores (`sung_line`) and attaches lyrics (`attach_lyrics`).   |
|-------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`MIN_AUDIATE`](_autosummary/voxy.score.html.md#voxy.score.MIN_AUDIATE)      | The first audiate release that has `SCORE_READER` (keep in step with pyproject).    |
| [`SUNG_LINE_NAMES`](_autosummary/voxy.score.html.md#voxy.score.SUNG_LINE_NAMES)  | `read_score`'s name for each `audiate.sung_line` option it renames.                 |
| [`DFLT_FILLER_WORD`](_autosummary/voxy.score.html.md#voxy.score.DFLT_FILLER_WORD) | The word given to sung notes that have none (a score without lyrics on every note). |

### Functions

| [`notes_from_pitches`](_autosummary/voxy.score.html.md#voxy.score.notes_from_pitches)(pitches, \*[, bpm, start])   | Notes from `(midi_pitch, beats)` pairs, back to back; a pitch of 0 or None is a rest.                                                  |
|--------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| [`read_score`](_autosummary/voxy.score.html.md#voxy.score.read_score)(score[, lyrics, filler, track, ...]) | The notes of `score`, with words: from `lyrics` if given, else the score's own.                                                        |
| [`to_note`](_autosummary/voxy.score.html.md#voxy.score.to_note)(note)                                   | A `Note` from any note with `start`, `dur`, `pitch` (and optionally `word`, `starts_word`): an `audiate.SungNote`, or a `Note` itself. |

### Classes

| [`Note`](_autosummary/voxy.score.html.md#voxy.score.Note)(start, dur, pitch[, word, starts_word])   | One sung note, in absolute seconds.   |
|-------------------------------------------------------------------------------------------------|---------------------------------------|

### voxy.score.DFLT_FILLER_WORD *= 'la'*

The word given to sung notes that have none (a score without lyrics on every note).

### voxy.score.MIN_AUDIATE *= '0.0.4'*

The first audiate release that has `SCORE_READER` (keep in step with pyproject).

### *class* voxy.score.Note(start, dur, pitch, word='', starts_word=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One sung note, in absolute seconds.

* **Parameters:**
  * **start** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Onset (seconds from the start of the score).
  * **dur** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Duration in seconds.
  * **pitch** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – MIDI note number (60 is middle C).
  * **word** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The word sung on it (’’ until lyrics are attached).
  * **starts_word** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – True if the word starts here; False if it continues the
    previous note’s word (melisma, later syllable).

#### *property* end *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Where the note stops (seconds).

### voxy.score.SCORE_READER *= 'audiate.sung'*

The module that reads scores (`sung_line`) and attaches lyrics (`attach_lyrics`).

### voxy.score.SUNG_LINE_NAMES *= {'score_voice': 'voice'}*

`read_score`’s name for each `audiate.sung_line` option it renames.

### voxy.score.notes_from_pitches(pitches, `*`, bpm=100, start=0.0)

Notes from `(midi_pitch, beats)` pairs, back to back; a pitch of 0 or None is a rest.

```pycon
>>> [(n.start, n.pitch) for n in notes_from_pitches([(60, 1), (0, 1), (62, 1)], bpm=60)]
[(0.0, 60), (2.0, 62)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Note`](_autosummary/voxy.score.html.md#voxy.score.Note)]

### voxy.score.read_score(score, lyrics=None, `*`, filler='la', track=None, channel=None, part=None, verse=None, score_voice=None, chords=None)

The notes of `score`, with words: from `lyrics` if given, else the score’s own.

* **Parameters:**
  * **score** – A MIDI file (`.mid`, `.midi`, `.kar`), a MusicXML file (or
    anything music21 parses), its bytes, a music21 stream (all read with
    `audiate.sung_line`), or a sequence of notes (`Note`, or
    `audiate.SungNote` as `audiate.sung_line` returns them).
  * **lyrics** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A lyric line (one token per note, see `audiate.sung.lyric_tokens`);
    replaces the score’s own words, which are then not read.
  * **filler** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The word for sung notes that still have none and continue no word
    (a note after a rest, in a score with lyrics on only some notes); a
    score with no words at all, and no `lyrics`, is an error.
  * **track** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The MIDI line to sing (`track`: index in the file;
    `channel`: 1 to 16).
  * **channel** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The MIDI line to sing (`track`: index in the file;
    `channel`: 1 to 16).
  * **part** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The music21 part (an index, or a name or id) and the lyric
    verse to sing.
  * **verse** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The music21 part (an index, or a name or id) and the lyric
    verse to sing.
  * **score_voice** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The voice of that part (its MusicXML voice number; the
    `voice=` of `audiate.sung_line`).
  * **chords** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Two notes at once: an error (None, the default), or sing the
    `"top"` or `"bottom"` one.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Note`](_autosummary/voxy.score.html.md#voxy.score.Note)]

Which line and verse are sung by default, and when the reading raises
instead of guessing, is audiate’s to say: see `audiate.sung`.

```pycon
>>> [n.word for n in read_score([Note(0, 1, 60, "do"), Note(1, 1, 62, "re")])]
['do', 're']
```

### voxy.score.to_note(note)

A `Note` from any note with `start`, `dur`, `pitch` (and optionally
`word`, `starts_word`): an `audiate.SungNote`, or a `Note` itself.

```pycon
>>> to_note(Note(0.0, 0.5, 60, "la"))
Note(start=0.0, dur=0.5, pitch=60, word='la', starts_word=True)
```

* **Return type:**
  [`Note`](_autosummary/voxy.score.html.md#voxy.score.Note)


# _autosummary/voxy.script.html.md

# voxy.script

Render a cast script: text segments, each read by its own voice, one audio file per section.

For anything narrated by more than one voice (an audiobook with a narrator and a quoted
guide, a dialogue, a radio play). Three plain-data inputs, each a JSON-able mapping so a
person can edit them and the rest follows:

- the **script**: a list of sections `{"id", "title"?, "segments": [{"role", "text"}]}`;
- the **casting**: `{"roles": {role: voice name or None}, "takes": {section id: take},
  "default_role"?}`; a role mapped to `None` has no voice yet (its sections are listed,
  not rendered);
- the **voices**: voice name -> `{"backend"?, "init"?, "params"?, "tempo"?, "effect"?,
  "external"?}` plus how to load it (`"library": name`, `"reference": {"audio", "text"}`
  or `"voice": id-or-name` passed to the backend as is). `tempo` (pitch kept, rubberband)
  and `effect` (an ffmpeg audio filter) are finishing steps; `external` marks a voice
  synthesised elsewhere (`missing_takes` lists what it owes, `add_take` files the audio).

Files under `root`:

> segments/<key>.wav|json   one take of one segment; the key hashes (voice, settings,
> : spoken text, take number), so a take is never overwritten
>   and an edit makes a new one

> segments/<key>.answer     only when an engine’s answer could not be made a take: it is
> : paid for, so the next render reads it again before it asks

> sections/<id>.mp3         a section’s takes joined: pauses, tempo, effect, loudness
> : (EBU R128) evened across voices, a gap where the voice changes

> index.json                per section: status, segments (key, role, voice), file, seconds

Render again after editing: only segments whose key changed are synthesised, and only
sections whose takes or finishing changed are rebuilt. A retake of a section is
`"takes": {"s1": 2}` in the casting (a `seed` in the voice’s params moves with the take).

```pycon
>>> script = [{"id": "s1", "segments": [{"role": "guide", "text": "Come."}, {"role": "author", "text": "I come."}]}]
>>> casting = {"roles": {"guide": "g", "author": "a"}}
>>> [(s["role"], s["voice"]) for s in plan_script(script, casting)[0]["segments"]]
[('guide', 'g'), ('author', 'a')]
```

### Functions

| [`add_take`](_autosummary/voxy.script.html.md#voxy.script.add_take)(root, segment, audio, \*[, ...])       | File one take: `segments/<key>.wav` (`audio`: WAV bytes) and its `.json`.                           |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| [`finish_section`](_autosummary/voxy.script.html.md#voxy.script.finish_section)(wavs, out, finish)               | Join takes (each `(wav path, voice spec)`) into one MP3 at `out`.                                   |
| [`lengthen_pauses`](_autosummary/voxy.script.html.md#voxy.script.lengthen_pauses)(samples, sr, \*, tiers[, ...])  | `samples` (mono float array) with each inner pause lengthened by its tier's extra seconds.          |
| [`load_voice_profile`](_autosummary/voxy.script.html.md#voxy.script.load_voice_profile)(spec, \*[, root])            | The voice to hand `synthesize` from a voices entry (see the module docstring).                      |
| [`missing_takes`](_autosummary/voxy.script.html.md#voxy.script.missing_takes)(script, root, \*[, casting, ...]) | Segments with no take yet (by default only those of external voices), in script order.              |
| [`plan_script`](_autosummary/voxy.script.html.md#voxy.script.plan_script)(script, casting, \*[, text_prep])   | Each section with its segments resolved: `{role, voice, text, tts_text, take}`.                     |
| [`render_script`](_autosummary/voxy.script.html.md#voxy.script.render_script)(script, root, \*[, casting, ...]) | Render what is missing or changed, section by section in script order; return (and save) the index. |
| [`segment_key`](_autosummary/voxy.script.html.md#voxy.script.segment_key)(segment, voice)                     | A take's identity: a hash of the voice (loading and settings), spoken text and take number.         |
| [`status`](_autosummary/voxy.script.html.md#voxy.script.status)(root)                                    | Progress from `index.json`: counts per status, total `seconds`, `segments_by_voice`.                |

### voxy.script.add_take(root, segment, audio, `*`, generation_seconds=None)

File one take: `segments/<key>.wav` (`audio`: WAV bytes) and its `.json`.

`segment` is an entry of `missing_takes` (or the renderer’s own), with `key` and
`voice_spec`. Audio that cannot be read as WAV, or is empty, is a `ValueError`, and
nothing is written.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.script.finish_section(wavs, out, finish)

Join takes (each `(wav path, voice spec)`) into one MP3 at `out`.

Per take: pauses, then tempo, effect and loudness; a silent gap follows each take but
the last. Needs `ffmpeg` (with rubberband for `tempo`).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.script.lengthen_pauses(samples, sr, `*`, tiers, floor_db=-35.0)

`samples` (mono float array) with each inner pause lengthened by its tier’s extra seconds.

A pause is a run of 10 ms frames `floor_db` below the loud frames (95th percentile);
it is lengthened by repeating its own middle, so the room tone carries on. Leading and
trailing silence is left as is.

```pycon
>>> tone = np.sin(np.arange(8000) / 3.0).astype(np.float32)
>>> y = np.concatenate([tone, np.zeros(4000, np.float32), tone])  # 0.5 s pause at 8 kHz
>>> len(lengthen_pauses(y, 8000, tiers=[[0.4, 0.25]])) - len(y)
2000
```

### voxy.script.load_voice_profile(spec, `*`, root=None)

The voice to hand `synthesize` from a voices entry (see the module docstring).

### voxy.script.missing_takes(script, root, `*`, casting=None, voices=None, text_prep=None, external_only=True)

Segments with no take yet (by default only those of external voices), in script order.

Each is `{section, role, voice, text, tts_text, take, key, voice_spec}`: hand it to
whatever renders that voice, then file the audio with `add_take(root, segment, wav)`.
With `external_only=False`, a segment whose answer waits in `segments/<key>.answer`
is listed too: `render_script` makes its take without a new call.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.script.plan_script(script, casting, `*`, text_prep=None)

Each section with its segments resolved: `{role, voice, text, tts_text, take}`.

`tts_text` is `text_prep(text)` (what is spoken; default: the text itself), so the
take’s key follows what the voice says, not the displayed text.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.script.render_script(script, root, \*, casting=None, voices=None, only=None, finish=None, text_prep=None, model_factory=None, voice_loader=<function load_voice_profile>, log=<built-in function print>)

Render what is missing or changed, section by section in script order; return (and save) the index.

* **Parameters:**
  * **script** ([`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)]) – Sections `{"id", "title"?, "segments": [{"role", "text"}]}`.
  * **root** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)) – The output folder; `casting` and `voices` default to its
    `casting.json` and `voices.json`.
  * **only** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Section ids to render (default all); the index still lists every section.
  * **finish** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Overrides of `DFLT_FINISH` (gap between voices, loudness, bitrate, pauses).
  * **text_prep** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> spoken text` per segment (e.g. `voxy.speechtext` preparation).
  * **model_factory** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(backend, **init) -> SpeechModel` (default `voxy.create_speech_model`).
  * **voice_loader** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – `(voice spec, root=) -> voice` (default `load_voice_profile`).
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.script.segment_key(segment, voice)

A take’s identity: a hash of the voice (loading and settings), spoken text and take number.

`tempo` and `effect` are finishing steps, left out: changing them rebuilds the
section files without new takes.

```pycon
>>> a = segment_key({"tts_text": "Hi", "take": 1}, {"params": {"seed": 1}})
>>> a == segment_key({"tts_text": "Hi", "take": 1}, {"params": {"seed": 1}, "tempo": 0.8})
True
>>> a == segment_key({"tts_text": "Hi", "take": 2}, {"params": {"seed": 1}})
False
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.script.status(root)

Progress from `index.json`: counts per status, total `seconds`, `segments_by_voice`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)


# _autosummary/voxy.separate.html.md

# voxy.separate

Split a recording into the voice and the rest (music, noise) before using the voice.

A song or a noisy interview has to lose its backing before its voice can be cloned,
transcribed or edited. `separate` runs Demucs (MIT; `htdemucs_ft` by default, the
fine-tuned hybrid transformer) in its own environment, built on first use under the
data root like the other local models, and returns the two stems as WAV bytes:
the voice, and `rest`, the input minus the voice (so the two add back up to it).

```pycon
>>> from voxy.separate import separate
>>> stems = separate("song.mp3")
>>> open("vocals.wav", "wb").write(stems["vocals"])
```

`run` is the seam (`(audio_path, out_dir, *, stem, sample_rate, \*\*options) ->
{stem: path}`); tests and other separators plug in there.

```pycon
>>> import tempfile, pathlib
>>> def fake(audio, out_dir, **options):
...     paths = {n: pathlib.Path(out_dir) / f"{n}.wav" for n in ("vocals", "rest")}
...     for p in paths.values():
...         p.write_bytes(b"RIFF")
...     return paths
>>> sorted(separate(b"RIFF....", run=fake))
['rest', 'vocals']
```

### Module Attributes

| [`DFLT_STEM`](_autosummary/voxy.separate.html.md#voxy.separate.DFLT_STEM)      | The stem kept as "the voice"; Demucs also has drums, bass and other.            |
|-----------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`FLOAT_SUBTYPE`](_autosummary/voxy.separate.html.md#voxy.separate.FLOAT_SUBTYPE)  | float, so no level is lost.                                                     |
| [`MODEL_SOURCES`](_autosummary/voxy.separate.html.md#voxy.separate.MODEL_SOURCES)  | The stems of the pretrained models whose sources are known before loading them. |
| [`SEPARATION_ENV`](_autosummary/voxy.separate.html.md#voxy.separate.SEPARATION_ENV) | torch is bounded to the releases Demucs 4.0.1 was checked with.                 |

### Functions

| [`check_stem`](_autosummary/voxy.separate.html.md#voxy.separate.check_stem)(stem, model)                       | Raise `ValueError` if `model` is known (`MODEL_SOURCES`) and lacks `stem`.                                                                                                                                                                                                       |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`close_separation`](_autosummary/voxy.separate.html.md#voxy.separate.close_separation)()                            | Stop the Demucs workers (free their memory).                                                                                                                                                                                                                                     |
| [`separate`](_autosummary/voxy.separate.html.md#voxy.separate.separate)(audio, \*[, stem, sample_rate, run]) | `{stem: wav, "rest": wav}`: `audio` split into `stem` and everything else.                                                                                                                                                                                                       |
| [`speech_separator`](_autosummary/voxy.separate.html.md#voxy.separate.speech_separator)(\*[, stem, run])             | `separate` as a `(samples (frames, channels), sample_rate) -> (speech, music)` callable, the separator seam of reeleehq/mixing (`mixing.audio.separation.separate_speech(audio, separator=speech_separator())`), so mixing can run Demucs out of process, in voxy's environment. |
| [`worker_run`](_autosummary/voxy.separate.html.md#voxy.separate.worker_run)(\*[, model, threads, rootdir])     | The default `run`: the Demucs adapter in its own environment.                                                                                                                                                                                                                    |

### voxy.separate.DFLT_STEM *= 'vocals'*

The stem kept as “the voice”; Demucs also has drums, bass and other.

### voxy.separate.FLOAT_SUBTYPE *= 'FLOAT'*

float, so no level is lost.

* **Type:**
  What `speech_separator` asks the worker to write

### voxy.separate.MODEL_SOURCES *= {'htdemucs': ('drums', 'bass', 'other', 'vocals'), 'htdemucs_6s': ('drums', 'bass', 'other', 'vocals', 'guitar', 'piano'), 'htdemucs_ft': ('drums', 'bass', 'other', 'vocals')}*

The stems of the pretrained models whose sources are known before loading them.

### voxy.separate.SEPARATION_ENV *= EnvSpec(name='demucs', requirements=('demucs==4.0.1', 'torch>=2.11,<2.16', 'soundfile', 'numpy'), python='3.11', torch_backend='cpu', env_vars={'TORCH_HOME': '{models}'})*

torch is bounded to the releases Demucs 4.0.1 was checked with. torchaudio comes in
as a Demucs dependency, unpinned: Demucs imports it but never calls it here.

### voxy.separate.check_stem(stem, model)

Raise `ValueError` if `model` is known (`MODEL_SOURCES`) and lacks `stem`.

```pycon
>>> check_stem("vocals", "htdemucs_ft")
>>> check_stem("guitar", "htdemucs_ft")
Traceback (most recent call last):
  ...
ValueError: 'guitar' is not a stem of htdemucs_ft: ['drums', 'bass', 'other', 'vocals']
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.separate.close_separation()

Stop the Demucs workers (free their memory).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.separate.separate(audio, `*`, stem='vocals', sample_rate=None, run=None, \*\*options)

`{stem: wav, "rest": wav}`: `audio` split into `stem` and everything else.

`rest` is the input minus the voice, so `stem + rest` rebuilds the input (as
the model hears it: resampled and with its channels). Both are 16-bit PCM WAV
with the model’s channels (Demucs: stereo; a mono input is duplicated, the first
two channels of a wider one are kept) at the model’s rate (Demucs: 44.1 kHz)
unless `sample_rate` says otherwise, whatever the input. If either stem would
clip, both are divided by one common factor (Demucs’s `prevent_clip`), so they
still add up to the input times that factor.

The whole file is decoded and held in memory, and Demucs takes about 24 s per
minute of audio on CPU for one model (`htdemucs_ft` runs only the sub-model
fine-tuned for `stem`); split hours-long recordings first.

* **Parameters:**
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – A path to any format soundfile reads (WAV, FLAC, OGG, MP3 with a
    recent libsndfile), or WAV bytes.
  * **stem** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The stem to keep apart (`"vocals"`; Demucs also has drums, bass,
    other).
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The rate of the returned WAVs (default: the model’s).
  * **run** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(audio_path, out_dir, *, stem, sample_rate, \*\*options) ->
    {stem: path}`; default `worker_run()` (Demucs `htdemucs_ft` on CPU).
  * **\*\*options** – Passed to `run` (Demucs: `shifts`, `overlap`).
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]

### voxy.separate.speech_separator(`*`, stem='vocals', run=None, \*\*options)

`separate` as a `(samples (frames, channels), sample_rate) -> (speech, music)`
callable, the separator seam of reeleehq/mixing
(`mixing.audio.separation.separate_speech(audio, separator=speech_separator())`),
so mixing can run Demucs out of process, in voxy’s environment.

Mono or stereo in; the stems come back at the input’s rate, channels and length,
at the input’s level (no clip rescaling, float WAV in between: `speech + music`
is the input). Keyword arguments are `separate`’s. For mixing’s `remove_talk`,
give it htdemucs’s context: `SeparationStrategy(..., context_s=3.0)` around this
callable (a bare callable gets mixing’s 1 s default).

```pycon
>>> def fake(audio, out_dir, *, stem, sample_rate, **options):
...     samples, sr = read_wav_channels(audio)
...     paths = {}
...     for name, part in ((stem, samples * 0.75), ("rest", samples * 0.25)):
...         paths[name] = f"{out_dir}/{name}.wav"
...         open(paths[name], "wb").write(write_wav_channels(part, sr))
...     return paths
>>> speech, music = speech_separator(run=fake)(np.ones((4, 2)), 8000)
>>> speech.shape, float(speech[0, 0]), float(music[0, 1])
((4, 2), 0.75, 0.25)
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, `ndarray`]]

### voxy.separate.worker_run(`*`, model='htdemucs_ft', threads=None, rootdir=None)

The default `run`: the Demucs adapter in its own environment.

A stem the model lacks fails before the worker starts for the models in
`MODEL_SOURCES`, and inside the worker (a `WorkerError` carrying the same
message) for the others.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]


# _autosummary/voxy.singing.html.md

# voxy.singing

Singing: sing a score with lyrics in a voice (SVS), or re-voice a sung take (SVC).

```pycon
>>> import voxy
>>> voxy.sing("melody.mid", "Light a can-dle in the win-dow").save("sung.wav")
>>> voice = voxy.singing_voice("me.wav", "phrase.mid", "la la la la")
>>> voxy.sing("song.musicxml", voice=voice).save("song.wav")
>>> voxy.convert_singing("take.wav", voice=voice).save("take-in-my-voice.wav")
```

A singing *voice* is a sung clip, plus, for synthesis, the notes and words it sings
(`singing_voice`): a zero-shot singer copies the clip’s timbre, and SoulX-Singer
also aligns the clip with its notes and phonemes. The simplest way to get that
alignment is to make the clip from a known score: sing a short given phrase (its
MIDI or MusicXML, with its lyrics) and pass the recording with that score. Without
a voice, a synthetic one is used (`synthetic_singing_voice`: a formant
synthesiser singing “la”, which belongs to no one). Conversion needs only the clip.
Only clone a singing voice with its owner’s consent; each backend records its own
usage restrictions in `singing_backends()[name].consent`.

Scores are MIDI or MusicXML files, music21 streams, or lists of notes
(`voxy.score.read_score`, which reads files with `audiate.sung_line`); lyrics
are one token per note (`can-dle` spreads a word over two notes, `-` holds it
one more).

Backends are `SingingBackend` records (`singing_backends()`), each running in
its own environment (`python -m voxy setup soulx`); `soulx` (SoulX-Singer,
Apache-2.0) is the built-in one. A model is the seam: `sing(..., model=...)`
takes any object with `sing(notes, voice, *, transpose, language, **params)` and
`convert(audio_path, voice, *, transpose, **params)` returning a `Speech`.

```pycon
>>> class Echo:
...     name = "echo"
...     def sing(self, notes, voice, **kw):
...         return Speech(b"RIFF", "wav", "echo", text=" ".join(n.word for n in notes))
>>> from voxy.score import notes_from_pitches
>>> sing(notes_from_pitches([(60, 1), (62, 1)]), "do re", voice=VoiceProfile(
...     {"prompt_audio": "v.wav", "prompt_notes": []}, 0, "echo", 24000), model=Echo()).text
'do re'
```

### Module Attributes

| [`DFLT_SINGING_SAMPLES`](_autosummary/voxy.singing.html.md#voxy.singing.DFLT_SINGING_SAMPLES)       | The samples store that keeps singing clips given as bytes.                  |
|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`FIT_VOICE`](_autosummary/voxy.singing.html.md#voxy.singing.FIT_VOICE)                  | `transpose` value meaning "move the melody into the voice's register".      |
| [`BUILTIN_SINGING_MODULES`](_autosummary/voxy.singing.html.md#voxy.singing.BUILTIN_SINGING_MODULES)    | Modules that register a built-in singing backend when imported.             |
| [`SYNTHETIC_PROMPT_PHRASE`](_autosummary/voxy.singing.html.md#voxy.singing.SYNTHETIC_PROMPT_PHRASE)    | `(midi, beats)`.                                                            |
| [`SYNTHETIC_PRESET_TRANSPOSE`](_autosummary/voxy.singing.html.md#voxy.singing.SYNTHETIC_PRESET_TRANSPOSE) | Semitones each synthetic voice preset sings the phrase at, from as written. |

### Functions

| [`close_singing_models`](_autosummary/voxy.singing.html.md#voxy.singing.close_singing_models)([models])                    | Stop the cached singing models' workers and free their memory (a model stays loaded, about 6 GB for SoulX, until this is called or the process ends).                                                                                     |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`convert_singing`](_autosummary/voxy.singing.html.md#voxy.singing.convert_singing)(audio, \*[, voice, backend, ...]) | Re-voice the sung `audio` in `voice`, keeping its melody, words and timing.                                                                                                                                                               |
| [`get_singing_model`](_autosummary/voxy.singing.html.md#voxy.singing.get_singing_model)([backend, models])              | The (cached) model of `backend`; `models` replaces the shared cache.                                                                                                                                                                      |
| [`register_singing_backend`](_autosummary/voxy.singing.html.md#voxy.singing.register_singing_backend)(backend, \*[, replace])  | Add a singing backend (`replace=False` keeps one already registered).                                                                                                                                                                     |
| [`resolve_singing_voice`](_autosummary/voxy.singing.html.md#voxy.singing.resolve_singing_voice)(voice, \*[, backend, ...])  | The singing voice `voice` names: a profile as is; a library name or alias (its `backend` profile); a path to a sung clip (for conversion); None, the synthetic voice.                                                                     |
| [`sing`](_autosummary/voxy.singing.html.md#voxy.singing.sing)(score[, lyrics, voice, backend, ...])        | Sing `score` with `lyrics` in `voice` and return the audio (`.save(path)`).                                                                                                                                                               |
| [`singing_backends`](_autosummary/voxy.singing.html.md#voxy.singing.singing_backends)()                                | Every singing backend, by name (the built-in ones registered first).                                                                                                                                                                      |
| [`singing_voice`](_autosummary/voxy.singing.html.md#voxy.singing.singing_voice)(audio[, score, lyrics, ...])        | A singing voice: a sung clip, and (for synthesis) the score it sings.                                                                                                                                                                     |
| [`synthetic_singing_voice`](_autosummary/voxy.singing.html.md#voxy.singing.synthetic_singing_voice)([preset, backend])        | A voice that belongs to no one: a formant synthesiser singing "la" on a short phrase (`voxy.formant_singer`), rendered once into voxy's cache (the file is named by a hash of everything it is rendered from, so a change re-renders it). |

### Classes

| [`SingingBackend`](_autosummary/voxy.singing.html.md#voxy.singing.SingingBackend)(name, env, factory[, init, ...])   | What voxy knows about one singing model.                                                                                             |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| [`SingingModel`](_autosummary/voxy.singing.html.md#voxy.singing.SingingModel)(\*args, \*\*kwargs)                  | What `sing` and `convert_singing` call.                                                                                              |
| [`SingingWorker`](_autosummary/voxy.singing.html.md#voxy.singing.SingingWorker)(backend, \*[, init, threads, ...])  | The default model call of a singing backend: its adapter in its own environment, given the backend's fetched `source` as `repo_dir`. |

### voxy.singing.BUILTIN_SINGING_MODULES *= ('voxy.soulx',)*

Modules that register a built-in singing backend when imported.

### voxy.singing.DFLT_SINGING_SAMPLES *= 'singing-voices'*

The samples store that keeps singing clips given as bytes.

### voxy.singing.FIT_VOICE *= 'fit_voice'*

`transpose` value meaning “move the melody into the voice’s register”.

### voxy.singing.SYNTHETIC_PRESET_TRANSPOSE *= {'high': 0, 'low': -12}*

Semitones each synthetic voice preset sings the phrase at, from as written.

### voxy.singing.SYNTHETIC_PROMPT_PHRASE *= ((67, 1), (64, 1), (65, 1), (62, 1), (64, 1), (60, 1), (62, 1), (60, 2))*

`(midi, beats)`.

* **Type:**
  The phrase the synthetic voices sing (”la” on each note)

### *class* voxy.singing.SingingBackend(name, env, factory, init=dict(), params=dict(), source=None, licence='', consent='', notes='', sings=True, converts=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What voxy knows about one singing model.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Registry name (also its adapter’s, `workers/{name}_adapter.py`).
  * **env** ([`EnvSpec`](_autosummary/voxy.envs.html.md#voxy.envs.EnvSpec)) – The environment it runs in.
  * **factory** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`SingingModel`](_autosummary/voxy.singing.html.md#voxy.singing.SingingModel)]) – `(**kwargs) -> SingingModel`.
  * **init** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Default keyword arguments of the adapter’s `load`.
  * **params** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Documented parameters and their defaults (pass any to `sing`).
  * **source** ([`GitSource`](_autosummary/voxy.envs.html.md#voxy.envs.GitSource) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Code fetched at a pinned commit and handed to the adapter as
    `repo_dir` (for a model that pip can’t install), or None.
  * **licence** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Code and weights licences.
  * **consent** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The model’s own restrictions on cloning and impersonation.
  * **notes** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – One line on strengths and caveats.
  * **sings** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether it does SVS, SVC.
  * **converts** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether it does SVS, SVC.

### *class* voxy.singing.SingingModel(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

What `sing` and `convert_singing` call.

### *class* voxy.singing.SingingWorker(backend, `*`, init=None, threads=None, rootdir=None, env_vars=None, auto_setup=True)

Bases: [`WorkerGenerate`](_autosummary/voxy.local_clone.html.md#voxy.local_clone.WorkerGenerate)

The default model call of a singing backend: its adapter in its own
environment, given the backend’s fetched `source` as `repo_dir`.

`worker(op, **request)` runs operation `op`, which writes a WAV to the
`out_path` it is given, and returns `(samples, sample_rate)`.

### voxy.singing.close_singing_models(models=None)

Stop the cached singing models’ workers and free their memory (a model stays
loaded, about 6 GB for SoulX, until this is called or the process ends).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.singing.convert_singing(audio, `*`, voice=None, backend='soulx', output_path=None, transpose='fit_voice', model=None, models=None, voices=None, \*\*params)

Re-voice the sung `audio` in `voice`, keeping its melody, words and timing.

* **Parameters:**
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – A sung clip without accompaniment (a path, or WAV bytes); separate a
    song first (`voxy.separate.separate`).
  * **voice** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A singing voice, a library voice, a path to a clip of the target
    voice, or None (the synthetic voice).
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'fit_voice'`]]) – ‘fit_voice’ (default: move the melody into the voice’s register)
    or semitones (0: keep it).
  * **arguments** (*Other*) – as `sing`.
* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.singing.get_singing_model(backend='soulx', `*`, models=None)

The (cached) model of `backend`; `models` replaces the shared cache.

* **Return type:**
  [`SingingModel`](_autosummary/voxy.singing.html.md#voxy.singing.SingingModel)

### voxy.singing.register_singing_backend(backend, `*`, replace=True)

Add a singing backend (`replace=False` keeps one already registered).

* **Return type:**
  [`SingingBackend`](_autosummary/voxy.singing.html.md#voxy.singing.SingingBackend)

### voxy.singing.resolve_singing_voice(voice, `*`, backend='soulx', voices=None)

The singing voice `voice` names: a profile as is; a library name or alias
(its `backend` profile); a path to a sung clip (for conversion); None, the
synthetic voice.

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

### voxy.singing.sing(score, lyrics=None, `*`, voice=None, backend='soulx', output_path=None, transpose=0, language='English', track=None, channel=None, part=None, verse=None, score_voice=None, chords=None, model=None, models=None, voices=None, \*\*params)

Sing `score` with `lyrics` in `voice` and return the audio (`.save(path)`).

* **Parameters:**
  * **score** – A MIDI or MusicXML file, a music21 stream, or notes
    (`voxy.score.Note`, or `audiate.SungNote`).
  * **lyrics** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – One token per note (`can-dle`: a word over two notes; `-`: hold
    the word); default: the score’s own lyrics.
  * **voice** ([`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A singing voice (`singing_voice`), a library voice saved for
    `backend`, or None (the synthetic voice).
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The singing backend (`singing_backends()`).
  * **output_path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Also save the audio there.
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'fit_voice'`]]) – Semitones to move the melody (0: as written), or ‘fit_voice’
    (into the voice’s register).
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Of the lyrics (SoulX here: English).
  * **track** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of a MIDI file to sing (`track`: index in
    the file; `channel`: 1 to 16).
  * **channel** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of a MIDI file to sing (`track`: index in
    the file; `channel`: 1 to 16).
  * **part** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which part (an index, a name or an id) and lyric verse of a
    MusicXML score to sing.
  * **verse** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which part (an index, a name or an id) and lyric verse of a
    MusicXML score to sing.
  * **score_voice** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which voice of that part (its MusicXML voice number; named
    so because `voice` is the singer).
  * **chords** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – 

    Two notes at once: an error (None), or sing the `"top"` or
    `"bottom"` one.

    When the score leaves one of these choices open, reading it raises
    and names the candidates (see `voxy.score.read_score` and
    `audiate.sung`).
  * **model** ([`SingingModel`](_autosummary/voxy.singing.html.md#voxy.singing.SingingModel) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A ready model (its backend is then the backend).
  * **models** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Model cache to use instead of the shared one.
  * **voices** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Voice library store (default `voxy.voices_store()`).
  * **\*\*params** – The backend’s parameters (`singing_backends()[b].params`).
* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.singing.singing_backends()

Every singing backend, by name (the built-in ones registered first).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`SingingBackend`](_autosummary/voxy.singing.html.md#voxy.singing.SingingBackend)]

### voxy.singing.singing_voice(audio, score=None, lyrics=None, `*`, backend='soulx', sample_rate=24000, name='singing-voices', rootdir=None, track=None, channel=None, part=None, verse=None, score_voice=None, chords=None, \*\*metadata)

A singing voice: a sung clip, and (for synthesis) the score it sings.

* **Parameters:**
  * **audio** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – The clip, 5 to 30 s of one voice singing, without accompaniment: a
    path, or WAV bytes (kept in the samples store of voice `name`, under
    the data root `rootdir`, so the voice outlives the session).
  * **score** – What the clip sings, timed as in the clip (a MIDI or MusicXML file,
    a music21 stream, or notes, such as `audiate.sung_line` returns for
    a line its defaults don’t pick; see `voxy.score.read_score`). Needed by
    `sing`; `convert_singing` needs only the clip.
  * **lyrics** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Its words, if the score has none.
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The backend the voice is for (its `model_type`).
  * **track** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **channel** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **part** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **verse** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **score_voice** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **chords** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Which line of the
    score the clip sings, as in `sing`.
  * **\*\*metadata** – Kept with the voice (e.g. `consent=`, `description=`).
* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

The profile’s `segment` is plain data (`prompt_audio` path, `prompt_notes`),
so it can be saved in the voice library: `voxy.save_voice(name, voice,
consent=...)`.

### voxy.singing.synthetic_singing_voice(preset='high', `*`, backend='soulx')

A voice that belongs to no one: a formant synthesiser singing “la” on a short
phrase (`voxy.formant_singer`), rendered once into voxy’s cache (the file is
named by a hash of everything it is rendered from, so a change re-renders it).

`preset` is ‘high’ or ‘low’ (an octave down, darker vowels).

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)


# _autosummary/voxy.soulx.html.md

# voxy.soulx

SoulX-Singer (Soul AI Lab, 2026; code and weights Apache-2.0): zero-shot singing
voice synthesis and conversion, as the `soulx` singing backend.

```pycon
>>> import voxy
>>> voxy.sing("melody.mid", "Light a can-dle in the win-dow", backend="soulx")
```

How it runs: in its own environment (`python -m voxy setup soulx`: Python 3.11,
torch 2.2, transformers 4.41, the upstream pins). SoulX-Singer has no
`pyproject.toml`, so pip can’t install it: voxy fetches its repository at a pinned
commit (`SOULX_SOURCE`) into `models/soulx/source/<commit>` on first use, and the
adapter puts that folder on `sys.path`. Weights (two 2.8 GB checkpoints, SVS and
SVC, plus RMVPE for F0) come from the Hugging Face Hub at pinned revisions; SVC also
loads `openai/whisper-base` (Apache-2.0) on first use. On Apple Silicon it runs on
MPS, with the vocoder on the CPU; elsewhere on CUDA or the CPU (about 8x real time).

What it reads: SoulX metadata, a list of *segments*, one entry per note in every
field, made here from `voxy.score` notes by `soulx_metadata`:

> {“index”: “target_0”, “language”: “English”, “time”: [0, 6080],
> : “duration”: “0.30 0.60 …”, “text”: “<SP> Light a candle candle …”,
>   “phoneme”: “”, “note_pitch”: “0 64 64 67 …”, “note_type”: “1 2 2 3 …”, “f0”: “”}

`note_type` is 1 for a rest (`<SP>`), 2 where a word starts, 3 where it
continues; a word sung over several notes is written on each. Phonemes are left
empty and filled in the worker (English, g2p_en), so the host needs no phonemizer.
A synthesis prompt needs the same metadata, aligned to its clip
(`soulx_prompt_metadata`).

Usage disclaimer (upstream README; not a licence term): do not use the model to
impersonate anyone without authorisation or to create deceptive audio; respect
intellectual property, privacy and personal consent.

```pycon
>>> from voxy.score import Note
>>> meta = soulx_metadata([Note(0.0, 0.5, 64, "hel"), Note(0.5, 0.5, 67, "hel", False)])
>>> meta[0]["text"], meta[0]["note_type"], meta[0]["duration"]
('<SP> hel hel <SP>', '1 2 3 1', '0.30 0.50 0.50 0.40')
```

### Module Attributes

| [`WORD_JOINER`](_autosummary/voxy.soulx.html.md#voxy.soulx.WORD_JOINER)        | Joins the words of an elision (several words sung on one note) into the one `text` token of that note; the adapter phonemizes each word and joins their phones (the same constant is in `workers/soulx_adapter.py`).   |
|---------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_LEAD_S`](_autosummary/voxy.soulx.html.md#voxy.soulx.DFLT_LEAD_S)        | Rest before the first note and after the last (upstream's examples start with <SP>).                                                                                                                                   |
| [`DFLT_MIN_REST_S`](_autosummary/voxy.soulx.html.md#voxy.soulx.DFLT_MIN_REST_S)    | A gap shorter than this joins the previous note (legato); a longer one is a rest.                                                                                                                                      |
| [`DFLT_SPLIT_REST_S`](_autosummary/voxy.soulx.html.md#voxy.soulx.DFLT_SPLIT_REST_S)  | A rest longer than this ends a segment.                                                                                                                                                                                |
| [`DFLT_MAX_SEGMENT_S`](_autosummary/voxy.soulx.html.md#voxy.soulx.DFLT_MAX_SEGMENT_S) | No segment longer than this (upstream allows 60 s; shorter is safer on MPS).                                                                                                                                           |
| [`SOULX_ENV`](_autosummary/voxy.soulx.html.md#voxy.soulx.SOULX_ENV)          | Upstream's inference pins (its requirements.txt minus the preprocessing, web UI and training stacks).                                                                                                                  |

### Functions

| [`fit_voice_shift`](_autosummary/voxy.soulx.html.md#voxy.soulx.fit_voice_shift)(target, prompt)                   | Semitones that move `target` into the register of the voice singing `prompt`: median prompt pitch minus median target pitch, over notes.    |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| [`soulx_metadata`](_autosummary/voxy.soulx.html.md#voxy.soulx.soulx_metadata)(notes, \*[, name, language, ...])  | SoulX-Singer metadata (segments, phonemes left empty) for sung `notes`.                                                                     |
| [`soulx_prompt_metadata`](_autosummary/voxy.soulx.html.md#voxy.soulx.soulx_prompt_metadata)(notes, \*[, language, ...]) | The one-segment metadata of a prompt clip whose notes are `notes`, at the clip's own times (SoulX crops the clip to the metadata's length). |

### Classes

| [`SoulXSingingModel`](_autosummary/voxy.soulx.html.md#voxy.soulx.SoulXSingingModel)(\*[, run, init, threads, ...])   | SoulX-Singer as a singing model (`voxy.sing(..., backend="soulx")`).   |
|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|

### voxy.soulx.DFLT_LEAD_S *= 0.3*

Rest before the first note and after the last (upstream’s examples start with <SP>).

### voxy.soulx.DFLT_MAX_SEGMENT_S *= 30.0*

No segment longer than this (upstream allows 60 s; shorter is safer on MPS).

### voxy.soulx.DFLT_MIN_REST_S *= 0.2*

A gap shorter than this joins the previous note (legato); a longer one is a rest.

### voxy.soulx.DFLT_SPLIT_REST_S *= 2.0*

A rest longer than this ends a segment.

### voxy.soulx.SOULX_ENV *= EnvSpec(name='soulx', requirements=('torch==2.2.0', 'torchaudio==2.2.0', 'numpy<2', 'transformers==4.41.2', 'accelerate==1.11.0', 'librosa==0.11.0', 'soundfile', 'omegaconf==2.3.0', 'scipy', 'tqdm', 'huggingface_hub>=0.20,<1', 'g2p_en==2.1.0', 'nltk==3.9.2'), python='3.11', torch_backend='cpu', env_vars={'PYTORCH_ENABLE_MPS_FALLBACK': '1', 'NLTK_DATA': '{models}/nltk_data'})*

Upstream’s inference pins (its requirements.txt minus the preprocessing, web UI
and training stacks).

### *class* voxy.soulx.SoulXSingingModel(`*`, run=None, init=None, threads=None, rootdir=None, auto_setup=True, env_vars=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

SoulX-Singer as a singing model (`voxy.sing(..., backend="soulx")`).

* **Parameters:**
  * **run** – `(op, **request) -> (samples, sample_rate)`, where `op` is the
    adapter’s ‘sing’ or ‘convert’; default: a `SingingWorker` running
    `workers/soulx_adapter.py` in the `soulx` environment (built, and the
    source fetched, on first use). Tests inject a fake.
  * **init** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Keyword arguments of the adapter’s `load` over the backend’s
    (`device='cpu'`, `weights_dir=` local weights, `preload=`).
  * **threads** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As `voxy.local_clone.WorkerGenerate`.
  * **rootdir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As `voxy.local_clone.WorkerGenerate`.
  * **auto_setup** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – As `voxy.local_clone.WorkerGenerate`.
  * **env_vars** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As `voxy.local_clone.WorkerGenerate`.

#### close()

Stop the worker (free the weights).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### convert(audio, voice, `*`, transpose='fit_voice', \*\*params)

Re-voice the sung clip at `audio` with `voice`’s timbre.

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

#### sing(notes, voice, `*`, transpose=0, language='English', \*\*params)

Sing `notes` (with words) in `voice` (a clip and the notes it sings).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

### voxy.soulx.WORD_JOINER *= '+'*

Joins the words of an elision (several words sung on one note) into the one
`text` token of that note; the adapter phonemizes each word and joins their
phones (the same constant is in `workers/soulx_adapter.py`).

### voxy.soulx.fit_voice_shift(target, prompt)

Semitones that move `target` into the register of the voice singing
`prompt`: median prompt pitch minus median target pitch, over notes.

Upstream computes this per segment (and weights notes by their phoneme count),
so a long song would change key between segments; voxy computes it once.

```pycon
>>> fit_voice_shift([Note(0, 1, 60), Note(1, 1, 64)], [Note(0, 1, 55)])
-5
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### voxy.soulx.soulx_metadata(notes, `*`, name='target', language='English', lead_s=0.3, tail_s=0.4, min_rest_s=0.2, split_rest_s=2.0, max_segment_s=30.0)

SoulX-Singer metadata (segments, phonemes left empty) for sung `notes`.

The line starts `lead_s` after a rest, gaps of `min_rest_s` or more become
rests (shorter ones join the previous note), and a segment ends at a rest
longer than `split_rest_s` or before it would pass `max_segment_s`.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.soulx.soulx_prompt_metadata(notes, `*`, language='English', tail_s=0.0, min_rest_s=0.2)

The one-segment metadata of a prompt clip whose notes are `notes`, at the
clip’s own times (SoulX crops the clip to the metadata’s length).

```pycon
>>> from voxy.score import Note
>>> soulx_prompt_metadata([Note(0.3, 0.6, 67, "la")])[0]["duration"]
'0.30 0.60'
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]


# _autosummary/voxy.speakers.html.md

# voxy.speakers

Keep one speaker: find their voice in a recording and mark everyone else’s words.

Recordings of a person are rarely just that person: an interviewer asks the
questions, someone says “yes” or “uh-huh” in the middle of an answer. A clone or a
fine-tune trained on those clips learns the other voices too. This module
compares the voice in short sliding windows with a **voice print** (the mean
ECAPA speaker embedding of the target) and marks every transcribed word, and
every untranscribed stretch of someone else’s voice, that does not match it:

```pycon
>>> from voxy import refprep, speakers
>>> print_ = speakers.voice_print("clean_answer.wav")
>>> refprep.prepare_reference(["interview.m4a"], voice="ada",
...                           speaker=speakers.speaker_filter(print_))
```

`plan_clips` then never puts a marked word, or the pause around one, inside a
clip. With no voice print, `speaker_filter()` takes each recording’s
**dominant** voice (an iterated centroid over its loud windows), which is right
for a talk or an interview where the target does most of the talking.

The embeddings come from SpeechBrain’s ECAPA-TDNN (Apache-2.0, VoxCeleb weights)
running in voxy’s isolated `speaker` environment (`SPEAKER_ENV`, built on
first use, see `voxy.envs`); everything after the embeddings is numpy, so the
logic below is testable with made-up vectors.

### Module Attributes

| [`DFLT_MATCH_SIMILARITY`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_MATCH_SIMILARITY)       | Cosine similarity to the voice print below which a window is someone else.                                                                                                                                                                                             |
|------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_SILENCE_MARGIN_DB`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_SILENCE_MARGIN_DB)      | neither voice.                                                                                                                                                                                                                                                         |
| [`DFLT_MIN_FOREIGN_SECONDS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_MIN_FOREIGN_SECONDS)    | Untranscribed foreign stretches shorter than this are ignored (one window's wobble).                                                                                                                                                                                   |
| [`DFLT_FOREIGN_PAD_SECONDS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_FOREIGN_PAD_SECONDS)    | Margin added around a foreign stretch, so a cut never clips its edge into a clip.                                                                                                                                                                                      |
| [`DFLT_WORD_OVERLAP`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_WORD_OVERLAP)           | A word with this share of its length inside a foreign stretch is not kept.                                                                                                                                                                                             |
| [`DFLT_DIP_SIMILARITY`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_DIP_SIMILARITY)         | Inside a transcribed turn, a stretch is someone else's only below this (smoothed) match: one-second windows of old, noisy audio dip well below `DFLT_MATCH_SIMILARITY` on the target's own voice, so a turn that matches as a whole is only cut where the dip is deep. |
| [`DFLT_SMOOTH_WINDOWS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_SMOOTH_WINDOWS)         | Window similarities are averaged over this many neighbours before finding stretches.                                                                                                                                                                                   |
| [`DFLT_MIN_TURN_SECONDS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_MIN_TURN_SECONDS)       | never kept.                                                                                                                                                                                                                                                            |
| [`DFLT_ID_WINDOW_SECONDS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_ID_WINDOW_SECONDS)      | longer and sparser than for filtering (a meeting is long, and a cluster's print averages many windows anyway).                                                                                                                                                         |
| [`DFLT_MIN_PRINT_TURN_SECONDS`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_MIN_PRINT_TURN_SECONDS) | Diarized turns shorter than this are left out of a cluster's print (too little voice).                                                                                                                                                                                 |
| [`DFLT_IDENTIFY_SIMILARITY`](_autosummary/voxy.speakers.html.md#voxy.speakers.DFLT_IDENTIFY_SIMILARITY)    | Cosine similarity between a cluster's print and an enrolled print to name the cluster.                                                                                                                                                                                 |

### Functions

| [`close_speaker`](_autosummary/voxy.speakers.html.md#voxy.speakers.close_speaker)()                                   | Stop the embedding workers (free their memory).                                                    |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| [`cluster_prints`](_autosummary/voxy.speakers.html.md#voxy.speakers.cluster_prints)(audio, turns, \*[, window, ...])   | One voice print per diarized cluster, from the stretches where it speaks alone.                    |
| [`dominant_centroid`](_autosummary/voxy.speakers.html.md#voxy.speakers.dominant_centroid)(vectors, \*[, iterations, ...]) | The voice heard most: re-centre on the windows most like the centroid, repeatedly.                 |
| [`embed_windows`](_autosummary/voxy.speakers.html.md#voxy.speakers.embed_windows)(audio, \*[, spans, window, ...])    | ECAPA embeddings of `window`-second windows every `hop` s of `audio`.                              |
| [`foreign_spans`](_autosummary/voxy.speakers.html.md#voxy.speakers.foreign_spans)(windows, similarity, \*[, ...])     | Stretches where a loud window does not match the voice print, padded by `pad`.                     |
| [`loud_mask`](_autosummary/voxy.speakers.html.md#voxy.speakers.loud_mask)(windows, samples, sample_rate, \*)      | Windows with speech in them: loud frames within `margin_db` of the speech level.                   |
| [`mark_speaker`](_autosummary/voxy.speakers.html.md#voxy.speakers.mark_speaker)(segments, windows, similarity, \*)   | Annotate each timed word with `speaker_similarity` and `keep`; add gap markers.                    |
| [`match_prints`](_autosummary/voxy.speakers.html.md#voxy.speakers.match_prints)(prints, enrolled, \*[, threshold])   | Each cluster's best enrolled match: `{cluster: {"person", "similarity"}}`, above `threshold` only. |
| [`smooth`](_autosummary/voxy.speakers.html.md#voxy.speakers.smooth)(similarity[, windows])                     | Moving average of `similarity` over `windows` neighbours (edges: the shorter mean).                |
| [`solo_spans`](_autosummary/voxy.speakers.html.md#voxy.speakers.solo_spans)(turns, \*[, min_seconds])              | `{cluster: [[start, end], ...]}`: where each cluster speaks alone (overlaps removed).              |
| [`speaker_filter`](_autosummary/voxy.speakers.html.md#voxy.speakers.speaker_filter)([target, threshold, ...])          | A `refprep.prepare_reference(speaker=...)` step: `(wav_path, segments) -> segments`.               |
| [`turn_rows`](_autosummary/voxy.speakers.html.md#voxy.speakers.turn_rows)(turns)                                  | `(start, end, cluster)` rows from scribed `Turn` s, tuples or dicts.                               |
| [`turn_similarity`](_autosummary/voxy.speakers.html.md#voxy.speakers.turn_similarity)(segments, windows, ...[, loud])   | Match of each transcribed segment (a turn) to `voice_print`, from its mean window.                 |
| [`unit`](_autosummary/voxy.speakers.html.md#voxy.speakers.unit)(v)                                           | `v` scaled to length 1 (a zero vector stays zero).                                                 |
| [`voice_print`](_autosummary/voxy.speakers.html.md#voxy.speakers.voice_print)(audio, \*[, spans, embed])            | The voice print of `audio` (one recording or several): the dominant voice's centroid.              |

### Classes

| [`ClusterPrint`](_autosummary/voxy.speakers.html.md#voxy.speakers.ClusterPrint)(vector, seconds, windows)   | A diarized cluster's voice print, and how much voice it was made from.                |
|-------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| [`Windows`](_autosummary/voxy.speakers.html.md#voxy.speakers.Windows)(times, vectors)                  | Speaker embeddings of sliding windows: `times` (n, 2) seconds, unit `vectors` (n, d). |

### *class* voxy.speakers.ClusterPrint(vector, seconds, windows)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A diarized cluster’s voice print, and how much voice it was made from.

### voxy.speakers.DFLT_DIP_SIMILARITY *= 0.15*

Inside a transcribed turn, a stretch is someone else’s only below this (smoothed) match:
one-second windows of old, noisy audio dip well below `DFLT_MATCH_SIMILARITY` on the
target’s own voice, so a turn that matches as a whole is only cut where the dip is deep.

### voxy.speakers.DFLT_FOREIGN_PAD_SECONDS *= 0.15*

Margin added around a foreign stretch, so a cut never clips its edge into a clip.

### voxy.speakers.DFLT_IDENTIFY_SIMILARITY *= 0.5*

Cosine similarity between a cluster’s print and an enrolled print to name the cluster.

### voxy.speakers.DFLT_ID_WINDOW_SECONDS *= 2.0*

longer and sparser than for filtering
(a meeting is long, and a cluster’s print averages many windows anyway).

* **Type:**
  Windows for identifying a meeting’s voices

### voxy.speakers.DFLT_MATCH_SIMILARITY *= 0.45*

Cosine similarity to the voice print below which a window is someone else.

### voxy.speakers.DFLT_MIN_FOREIGN_SECONDS *= 0.2*

Untranscribed foreign stretches shorter than this are ignored (one window’s wobble).

### voxy.speakers.DFLT_MIN_PRINT_TURN_SECONDS *= 1.0*

Diarized turns shorter than this are left out of a cluster’s print (too little voice).

### voxy.speakers.DFLT_MIN_TURN_SECONDS *= 1.0*

never kept.

* **Type:**
  Turns shorter than this are too short to attribute (”Yes.”, ”Uh-huh”)

### voxy.speakers.DFLT_SILENCE_MARGIN_DB *= 25.0*

neither voice.

* **Type:**
  Windows this far below the recording’s speech level are silence

### voxy.speakers.DFLT_SMOOTH_WINDOWS *= 3*

Window similarities are averaged over this many neighbours before finding stretches.

### voxy.speakers.DFLT_WORD_OVERLAP *= 0.25*

A word with this share of its length inside a foreign stretch is not kept.

### *class* voxy.speakers.Windows(times, vectors)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Speaker embeddings of sliding windows: `times` (n, 2) seconds, unit `vectors` (n, d).

#### similarity(voice_print)

Cosine similarity of each window to `voice_print`.

* **Return type:**
  `ndarray`

### voxy.speakers.close_speaker()

Stop the embedding workers (free their memory).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.speakers.cluster_prints(audio, turns, `*`, window=2.0, hop=1.0, min_seconds=1.0, embed=None, \*\*embed_kwargs)

One voice print per diarized cluster, from the stretches where it speaks alone.

`turns` are diarization turns (scribed’s `Turn`, `(start, end, cluster)` or
dicts). All clusters are embedded in one pass; each print is the mean of its unit
window embeddings, renormalised.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`ClusterPrint`](_autosummary/voxy.speakers.html.md#voxy.speakers.ClusterPrint)]

### voxy.speakers.dominant_centroid(vectors, `*`, iterations=6, quantile=0.5)

The voice heard most: re-centre on the windows most like the centroid, repeatedly.

Clustering fragments a noisy voice into several clusters; this converges on
the majority voice instead (it needs that voice to be more than half the windows
the first mean is computed from).

```pycon
>>> rng = np.random.default_rng(0)
>>> a, b = np.eye(4)[0], np.eye(4)[1]
>>> vs = np.array([_unit(a + 0.1 * rng.standard_normal(4)) for _ in range(30)]
...             + [_unit(b + 0.1 * rng.standard_normal(4)) for _ in range(10)])
>>> bool(dominant_centroid(vs) @ a > 0.95)
True
```

* **Return type:**
  `ndarray`

### voxy.speakers.embed_windows(audio, `*`, spans=None, window=1.0, hop=0.1, model='speechbrain/spkrec-ecapa-voxceleb', threads=None, rootdir=None, device=None)

ECAPA embeddings of `window`-second windows every `hop` s of `audio`.

`spans` restricts the windows to those `(start, end)` stretches (default:
the whole file). Any sample rate; the worker resamples to 16 kHz.

`device` is where the encoder runs: None (the default) or `"cpu"` is the CPU; `"auto"`
picks cuda, then mps, then cpu inside the worker; or name one (`"mps"`). A long
recording is several times faster on a GPU. `voice_print` and `cluster_prints`
pass it on (their `**embed_kwargs`).

* **Return type:**
  [`Windows`](_autosummary/voxy.speakers.html.md#voxy.speakers.Windows)

### voxy.speakers.foreign_spans(windows, similarity, `*`, threshold=0.45, loud=None, min_seconds=0.2, pad=0.15)

Stretches where a loud window does not match the voice print, padded by `pad`.

`threshold` is one similarity, or one per window.

Each window speaks for the `hop`-wide slot around its centre, so a short “yes”
marks about the length of the dip it causes, not a whole window.

```pycon
>>> t = np.array([[i * 0.1, i * 0.1 + 1] for i in range(20)])
>>> sim = np.array([0.8] * 8 + [0.1] * 4 + [0.8] * 8)
>>> [[round(x, 2) for x in s] for s in foreign_spans(Windows(t, None), sim, pad=0)]
[[1.25, 1.65]]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### voxy.speakers.loud_mask(windows, samples, sample_rate, `*`, margin_db=25.0)

Windows with speech in them: loud frames within `margin_db` of the speech level.

```pycon
>>> w = Windows(np.array([[0, 1], [1, 2]]), np.zeros((2, 3)))
>>> x = np.concatenate([0.3 * np.ones(8000), np.zeros(8000)])
>>> loud_mask(w, x, 8000).tolist()
[True, False]
```

* **Return type:**
  `ndarray`

### voxy.speakers.mark_speaker(segments, windows, similarity, `*`, threshold=0.45, loud=None, turns=None, dip_threshold=0.15, min_turn_seconds=1.0, word_overlap=0.25, pad=0.15, min_seconds=0.2)

Annotate each timed word with `speaker_similarity` and `keep`; add gap markers.

Without `turns`, a word is kept when the windows centred inside it match the
voice print on average. With `turns` (one match per segment, see
[`turn_similarity()`](_autosummary/voxy.speakers.html.md#voxy.speakers.turn_similarity)), a word is kept when its whole segment matches and lasts
at least `min_turn_seconds`, and its `speaker_similarity` is the segment’s;
inside a segment only a deep dip (below `dip_threshold`) counts as someone else,
and a one-word sentence (“Yes.”) must match the voice print on its own.
Either way a word is dropped when `word_overlap` of it lies in a foreign
stretch. Every foreign stretch is also added as an empty word with
`keep=False` (an untranscribed “uh-huh” has no word of its own), padded by up
to `pad` and trimmed back to the kept words around it, so `refprep.plan_clips`
never puts it inside a clip. A segment without word timings is judged as one word.

```pycon
>>> t = np.array([[i * 0.1, i * 0.1 + 1] for i in range(40)])
>>> sim = np.array([0.8] * 15 + [0.1] * 5 + [0.8] * 20)
>>> w = lambda s, e, x: {"start": s, "end": e, "text": x}
>>> segs = [{"start": 0, "end": 4, "text": "a b",
...          "words": [w(0.5, 1.4, " a"), w(2.5, 3.8, " b")]}]
>>> out = mark_speaker(segs, Windows(t, None), sim)
>>> [(x["text"], x["keep"]) for x in out[0]["words"]], out[1]["words"][0]["end"]
([(' a', True), (' b', True)], 2.5)
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.speakers.match_prints(prints, enrolled, `*`, threshold=0.5)

Each cluster’s best enrolled match: `{cluster: {"person", "similarity"}}`, above `threshold` only.

Several clusters may match one person (a diarizer often splits a voice in two).

```pycon
>>> e = {"ada": np.eye(3)[0], "carl": np.eye(3)[1]}
>>> match_prints({"S0": np.eye(3)[0], "S1": np.eye(3)[2]}, e)
{'S0': {'person': 'ada', 'similarity': 1.0}}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.speakers.smooth(similarity, windows=3)

Moving average of `similarity` over `windows` neighbours (edges: the shorter mean).

```pycon
>>> smooth(np.array([1.0, 1.0, 0.0, 1.0, 1.0])).round(2).tolist()
[1.0, 0.67, 0.67, 0.67, 1.0]
```

* **Return type:**
  `ndarray`

### voxy.speakers.solo_spans(turns, `*`, min_seconds=1.0)

`{cluster: [[start, end], ...]}`: where each cluster speaks alone (overlaps removed).

```pycon
>>> solo_spans([(0, 4, "a"), (3, 6, "b"), (8, 8.5, "a")])
{'a': [[0.0, 3.0]], 'b': [[4.0, 6.0]]}
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.speakers.speaker_filter(target=None, `*`, threshold=0.45, dip_threshold=0.15, smooth_windows=3, min_turn_seconds=1.0, embed=None, \*\*embed_kwargs)

A `refprep.prepare_reference(speaker=...)` step: `(wav_path, segments) -> segments`.

Decides per transcribed segment (a turn: [`turn_similarity()`](_autosummary/voxy.speakers.html.md#voxy.speakers.turn_similarity)), then cuts
deep dips inside kept turns and other voices between them ([`mark_speaker()`](_autosummary/voxy.speakers.html.md#voxy.speakers.mark_speaker)).

* **Parameters:**
  * **target** (`ndarray` | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The voice print to keep (from [`voice_print()`](_autosummary/voxy.speakers.html.md#voxy.speakers.voice_print)); None takes each
    recording’s dominant voice.
  * **threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Cosine similarity a turn (or a stretch between turns) needs to
    count as the target.
  * **dip_threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Smoothed similarity below which a stretch inside a kept turn
    is someone else.
  * **smooth_windows** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Neighbouring windows averaged before finding stretches.
  * **min_turn_seconds** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Shorter turns are never kept.
  * **embed** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Windows`](_autosummary/voxy.speakers.html.md#voxy.speakers.Windows)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(path, **embed_kwargs) -> Windows` (default [`embed_windows()`](_autosummary/voxy.speakers.html.md#voxy.speakers.embed_windows)).
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### voxy.speakers.turn_rows(turns)

`(start, end, cluster)` rows from scribed `Turn` s, tuples or dicts.

```pycon
>>> turn_rows([{"start": 2, "end": 3, "cluster": "b"}, (0, 1, "a")])
[(0.0, 1.0, 'a'), (2.0, 3.0, 'b')]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.speakers.turn_similarity(segments, windows, voice_print, `*`, loud=None)

Match of each transcribed segment (a turn) to `voice_print`, from its mean window.

Averaging the embeddings over a whole turn is far steadier than any one window
on noisy audio: it is what tells an interviewer’s question from an answer. None
for a segment with no (loud) window centred in it.

```pycon
>>> t = np.array([[i * 0.1, i * 0.1 + 1] for i in range(40)])
>>> v = np.array([np.eye(2)[0]] * 20 + [np.eye(2)[1]] * 20)
>>> turn_similarity([{"start": 0, "end": 2}, {"start": 2.6, "end": 4.4}],
...                 Windows(t, v), np.eye(2)[0])
[1.0, 0.0]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]

### voxy.speakers.unit(v)

`v` scaled to length 1 (a zero vector stays zero).

* **Return type:**
  `ndarray`

### voxy.speakers.voice_print(audio, `*`, spans=None, embed=None, \*\*embed_kwargs)

The voice print of `audio` (one recording or several): the dominant voice’s centroid.

Pass recordings (or `spans` of one) where the target speaks alone, and this is
simply their voice; over mixed recordings it is whoever speaks most.

* **Return type:**
  `ndarray`


# _autosummary/voxy.speech_cache.html.md

# voxy.speech_cache

A content-addressed cache of synthesized speech, so re-rendering unchanged text is free.

The key covers what the caller asked for: the backend, its model settings (each model class
says which, in [`voxy.base.SpeechModel.cache_settings()`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel.cache_settings)), the voice, the text and the
synthesis options. It does not cover what a service decides later (the model behind a name
or a quality, a default in its own configuration): use another cache when that changes. A
store is any `MutableMapping` from key to
[`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech); [`SpeechCache`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.SpeechCache) is the default, a folder of audio files
with a small JSON record each.

```pycon
>>> import tempfile
>>> cache = SpeechCache(tempfile.mkdtemp())
>>> calls = []
>>> class Fake:
...     name, model_id = "fake", "m1"
...     def synthesize(self, text, voice=None, **kw):
...         from voxy.base import Speech
...         calls.append(text)
...         return Speech(text.encode(), format="wav", backend="fake", voice=voice, text=text)
>>> synth = cached_synthesizer(Fake(), cache)
>>> synth("hi", "v").cached, synth("hi", "v").cached, len(calls)
(False, True, 1)
```

### Module Attributes

| [`KEY_VERSION`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.KEY_VERSION)       | Bump when the meaning of a key changes, so old entries stop matching.   |
|--------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`MIN_CHARS_PER_S`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.MIN_CHARS_PER_S)   | Speaking-rate bounds (characters per second) for a take of a long text. |
| [`MAX_CHARS_PER_S`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.MAX_CHARS_PER_S)   | Speaking-rate bounds (characters per second) for a take of a long text. |
| [`MIN_CHECKED_CHARS`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.MIN_CHECKED_CHARS) | Speaking-rate bounds (characters per second) for a take of a long text. |

### Functions

| [`cached_synthesizer`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.cached_synthesizer)(model, cache, \*[, ...])        | `model.synthesize`, served from `cache` when the same request was made before.                                                                                                 |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`default_speech_cache_dir`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.default_speech_cache_dir)()                         | `$VOXY_SPEECH_CACHE_DIR`, else `$XDG_CACHE_HOME/voxy/speech`, else `~/.cache/voxy/speech`.                                                                                     |
| [`resolve_cache`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.resolve_cache)(cache)                               | `None`/`False`: no cache; `True`: the default folder; a path: that folder; a mapping: used as is.                                                                              |
| [`speaking_rate_check`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.speaking_rate_check)(speech, text, \*[, ...])       | A problem description if `speech` cannot be `text` spoken, else `None`.                                                                                                        |
| [`speech_key`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.speech_key)(model, text, voice, options, \*[, ...]) | The cache key: a SHA-256 over backend, model settings, voice, text and options.                                                                                                |
| [`validated`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.validated)(synthesize, validate, \*[, retries])     | `synthesize` that re-asks (up to `retries` times) while `validate(speech, text)` reports a problem, then raises [`TakeRejected`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.TakeRejected). |

### Classes

| [`SpeechCache`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.SpeechCache)([root])   | Speech on disk: `<key>.<format>` audio plus `<key>.json` (everything else).   |
|------------------------------------------------------------------------|-------------------------------------------------------------------------------|

### Exceptions

| [`TakeRejected`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.TakeRejected)   | An engine kept returning takes that failed validation (never cached).   |
|-----------------------------------------------------------------|-------------------------------------------------------------------------|

### voxy.speech_cache.KEY_VERSION *= 1*

Bump when the meaning of a key changes, so old entries stop matching.

### voxy.speech_cache.MAX_CHARS_PER_S *= 30.0*

Speaking-rate bounds (characters per second) for a take of a long text. Speech
runs about 12-17 chars/s; a take far slower is noise, breath or silence (seen: a
177-character request answered with 29 s of breathing), far faster is a truncation.

### voxy.speech_cache.MIN_CHARS_PER_S *= 7.0*

Speaking-rate bounds (characters per second) for a take of a long text. Speech
runs about 12-17 chars/s; a take far slower is noise, breath or silence (seen: a
177-character request answered with 29 s of breathing), far faster is a truncation.

### voxy.speech_cache.MIN_CHECKED_CHARS *= 60*

Speaking-rate bounds (characters per second) for a take of a long text. Speech
runs about 12-17 chars/s; a take far slower is noise, breath or silence (seen: a
177-character request answered with 29 s of breathing), far faster is a truncation.

### *class* voxy.speech_cache.SpeechCache(root=None)

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

Speech on disk: `<key>.<format>` audio plus `<key>.json` (everything else).

### *exception* voxy.speech_cache.TakeRejected

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

An engine kept returning takes that failed validation (never cached).

### voxy.speech_cache.cached_synthesizer(model, cache, `*`, validate=None, retries=2)

`model.synthesize`, served from `cache` when the same request was made before.

A served result has `cached=True`, so callers can tell spend from reuse.
`validate(speech, text) -> problem | None` (e.g. [`speaking_rate_check()`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.speaking_rate_check))
runs on every new take before it is cached: a bad take is re-asked up to
`retries` times and never stored, so a cache cannot freeze a broken take.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)]

### voxy.speech_cache.default_speech_cache_dir()

`$VOXY_SPEECH_CACHE_DIR`, else `$XDG_CACHE_HOME/voxy/speech`, else `~/.cache/voxy/speech`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.speech_cache.resolve_cache(cache)

`None`/`False`: no cache; `True`: the default folder; a path: that folder;
a mapping: used as is.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.speech_cache.speaking_rate_check(speech, text, `*`, min_chars_per_s=7.0, max_chars_per_s=30.0, min_chars=60)

A problem description if `speech` cannot be `text` spoken, else `None`.

Only texts of `min_chars` or more are judged (a short line’s lead-in and
tail dominate its duration). Needs no model: the duration comes from the audio.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.speech_cache.speech_key(model, text, voice, options, `*`, settings=None)

The cache key: a SHA-256 over backend, model settings, voice, text and options.

`settings` are the model’s settings that are not at their default. If not given, they
are read from the `model`, and its default voice stands for no `voice`. For a given
voice and no such settings, the key is the one of voxy up to 0.0.101, which left them
out, so what was paid for before is still found.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.speech_cache.validated(synthesize, validate, `*`, retries=2)

`synthesize` that re-asks (up to `retries` times) while `validate(speech, text)`
reports a problem, then raises [`TakeRejected`](_autosummary/voxy.speech_cache.html.md#voxy.speech_cache.TakeRejected).

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)]


# _autosummary/voxy.speechtext.html.md

# voxy.speechtext

Display text vs speech text, and spotting words a model may misread.

A text a person reads and the text a model should be given are not always the same.
Measured case (French, a Qwen3-TTS clone): a verse line starting with a capitalised
verb, “Est parti” after a line “Mon frere”, was read as the noun /est/ (“l’Est”) in 4
of 4 takes; lowercased (“est parti”) it was read correctly in 4 of 4. The capital, not
the line break, is the trigger: line-initial “Est” tokenises like the noun in “l’Est”.
ASR checks cannot catch this (Whisper hears “est” either way), so the fix is upstream:

1. [`prepare_speech_text()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text) turns display text into speech text: it lowercases a
   *verse-initial* capital that does not start a sentence (keeping deliberate capitals:
   words also capitalised mid-line, or named in `keep`), then applies a per-language
   respelling table and proper-name aliases, and returns every change it made.
2. [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) lists the words of a text a model may misread (heteronyms you
   supply, e.g. from Lexique; more detectors plug in through `extra`), saying which
   ones sit where the capital trigger bites. [`pos_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.pos_detector) is one such
   detector: it tags the text and, for heteronyms whose part of speech picks the
   reading (French “est”: verb /ɛ/, noun /ɛst/), names the `expected` reading;
   [`llm_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.llm_detector) asks a language model for the risky words and their readings.

Engines differ in what they accept: for several local models text is the only lever
(they take no phonemes or SSML), so this is a text-level step; it plugs into
`LocalCloneSpeechModel(text_prep=...)`. Verifying the audio itself (phoneme
recognition of the flagged words) is [`voxy.pronounce`](_autosummary/voxy.pronounce.html.md#module-voxy.pronounce).

```pycon
>>> text = "Mon frere\nEst parti\nLoin d'ici."
>>> prepare_speech_text(text).speech
"Mon frere\nest parti\nloin d'ici."
>>> prepare_speech_text(text, keep={"Est", "Loin"}).speech == text
True
```

### Module Attributes

| [`SENTENCE_END`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.SENTENCE_END)         | the next line's capital then starts a new one.                                                                                                                      |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ELISIONS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.ELISIONS)             | a phonemizer reads one left standalone (`l'` split by ASR from `Est`) as a letter name (espeak: `l'` /ɛl/, `d'` /de/, `j'` /ʒi/), a vowel that is not in the audio. |
| [`NOUN_CLITICS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.NOUN_CLITICS)         | those that can come before its noun reading ("l'Est", "vent d'est").                                                                                                |
| [`INVERSIONS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.INVERSIONS)           | Pronouns that follow a verb after a hyphen, by language ("Est-ce", "a-t-il", "lis-le").                                                                             |
| [`Tagger`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Tagger)               | `text -> (char offset, token, universal POS tag)` for every token.                                                                                                  |
| [`DFLT_SPACY_MODEL`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.DFLT_SPACY_MODEL)     | The spaCy model [`spacy_tagger()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.spacy_tagger) loads by default (French).                                                          |
| [`FRENCH_READING_NAMES`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.FRENCH_READING_NAMES) | the names of voxy's French table (`voxy.pronounce.heteronym_readings`), of `FRENCH_POS_HETERONYMS` and of the readings `voxy.lexique` derives.                      |
| [`VERB_READING`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.VERB_READING)         | The reading a word has before a pronoun of [`INVERSIONS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.INVERSIONS).                                                             |
| [`LLM_RISK_PROMPT`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.LLM_RISK_PROMPT)      | The prompt [`llm_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.llm_detector) sends; `$language` and `$text` are filled in.                                            |

### Functions

| [`elided_words`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.elided_words)(line, clitics)                      | `(word, clitic)` of each word of `line`, as written (clitic `""` when none).                                                         |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| [`flag_risks`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks)(text, \*[, heteronyms, extra, ...])   | Words of `text` a model may misread, in text order.                                                                                  |
| [`llm_detector`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.llm_detector)(\*[, chat, language, prompt, ...])  | A [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) `extra` detector that asks a language model for risky words.         |
| [`pos_detector`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.pos_detector)([rules, tagger, clitics, pronouns]) | A [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) `extra` detector: heteronyms whose part of speech picks the reading. |
| [`prepare_speech_text`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text)(text, \*[, ...])             | Display text in, speech text out, with a record of every change.                                                                     |
| [`spacy_tagger`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.spacy_tagger)([model])                            | A [`Tagger`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Tagger) over a spaCy pipeline, loaded on first use.                                |
| [`split_clitic`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.split_clitic)(word, clitics)                      | `(clitic, rest)` of `word` when it starts with one of `clitics` (written with a straight apostrophe, lowercase), else `("", word)`.  |
| [`split_pronouns`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.split_pronouns)(word, pronouns, \*[, whole])      | `(rest, tail)` of `word` when it ends with one or more of `pronouns` (written with their hyphen, lowercase), else `(word, "")`.      |

### Classes

| [`Change`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Change)(line, original, replacement, reason)   | One edit [`prepare_speech_text()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text) made (`line` counts from 1).   |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| [`Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)(line, word, reason[, readings, ...])     | A word a model may misread: where it is, why it is flagged, its known readings.                                |
| [`SpeechText`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.SpeechText)(display, speech[, changes])        | The text to show (`display`), the text to speak (`speech`) and what changed.                                   |

### *class* voxy.speechtext.Change(line, original, replacement, reason)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One edit [`prepare_speech_text()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text) made (`line` counts from 1).

### voxy.speechtext.DFLT_SPACY_MODEL *= 'fr_core_news_sm'*

The spaCy model [`spacy_tagger()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.spacy_tagger) loads by default (French).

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

The prompt [`llm_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.llm_detector) sends; `$language` and `$text` are filled in.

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

The reading a word has before a pronoun of [`INVERSIONS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.INVERSIONS).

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
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text that will be spoken (run it through [`prepare_speech_text()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text)
    first to see what is left).
  * **heteronyms** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Words with more than one reading, as a collection or as
    `{word: readings}` (e.g. from Lexique). Matched case-insensitively.
  * **extra** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)]]]) – More detectors, each `text -> risks` (a part-of-speech rule, an LLM
    proposer). Their risks are merged in by line.
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Clitics a heteronym may be elided onto and still be flagged
    (e.g. [`NOUN_CLITICS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.NOUN_CLITICS)): “l’Est” is then the risk `Est` with
    `clitic="l'"`.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – What follows a verb after a hyphen ([`INVERSIONS`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.INVERSIONS)): “Est-ce” is
    then the risk `Est` with `pronouns="-ce"` and the `expected` reading
    “verb”. Not flagged when the readings are given and none is named “verb” (two
    verbs told apart by lemma, such as “convient”), nor split when
    `heteronyms` lists the hyphenated word. French by default: pass `()` for
    a text in another language.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)]

```pycon
>>> [r] = flag_risks("Est-ce vous ?", heteronyms={"est": ("verb", "noun")})
>>> r.word, r.pronouns, r.expected
('Est', '-ce', 'verb')
```

A heteronym that is capitalised at a line start where no sentence begins is flagged
with `line_initial_capital=True`: that is where the capital trigger bites.

### voxy.speechtext.llm_detector(`*`, chat=None, language='French', prompt='You help a text-to-speech system avoid misreadings. Below is a $language text, its lines numbered. List the words a speech model may misread: heteronyms (words with more than one pronunciation, such as French "est" as a verb or as a noun), names, abbreviations. For each, give the line, the word exactly as written, short names of its possible readings, and the reading this context needs.\\n\\nAnswer with a JSON list only, one object per word:\\n[{"line": 2, "word": "est", "readings": ["verb", "noun"], "expected": "verb", "why": "..."}]\\nUse "expected": null when the context does not decide. Answer [] if nothing is risky.\\n\\n$text\\n', clitics=("l'", "d'", "j'", "m'", "t'", "s'", "n'", "c'", "qu'", "jusqu'", "lorsqu'", "puisqu'", "quoiqu'"), pronouns=('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en'))

A [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) `extra` detector that asks a language model for risky words.

The model’s proposals are kept only when the word (or the run of words, such as a
full name, or the number in digits) is really on the line it names,
and an `expected` reading only when it is one of the proposed `readings`; a
reply that is not a JSON list proposes nothing.

Use it beside a heteronym table and [`pos_detector()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.pos_detector), not instead of them: on one
chapter of French prose (35 heteronyms) those two flagged all 35 together, and this
one 20 and 5 with two models (thorwhalen/voxy#20). What it adds is mostly names.

* **Parameters:**
  * **chat** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `prompt -> reply text`; default `aix.chat` (`pip install 'voxy[aix]'`,
    keys and model from aix’s own config). Each call costs a model request.
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text’s language, named in the prompt.
  * **prompt** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – A `string.Template` with `$language` and `$text` (numbered lines).
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The clitics a word is elided onto in `language` (as `pos_detector`); a proposal for
    “l’Est” (or for “Est”, when the line only has it elided) carries the
    `clitic`, as [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) gives it.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Likewise, the pronouns of `language` that follow a verb after a hyphen.
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)]]

```pycon
>>> fake = lambda prompt: '[{"line": 1, "word": "est", "readings": ["verb", "noun"], "expected": "verb"}]'
>>> [(r.line, r.word, r.expected) for r in llm_detector(chat=fake)("Il est parti")]
[(1, 'est', 'verb')]
```

### voxy.speechtext.pos_detector(rules={'affections': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'affluent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'as': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'content': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'convergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'couvent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'coïncident': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'divergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'est': {'ADJ': 'noun', 'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'excellent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'exceptions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'expédient': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'ferment': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'fier': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'influent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'insolent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'intentions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'inventions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'lis': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'mentions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'négligent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'options': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'parent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'portions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'président': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'relations': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'résident': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'sens': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'somnolent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'talent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'tous': {'DET': 'det', 'PRON': 'pronoun'}, 'urgent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'violent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'vis': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'éditions': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'émergent': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}, 'équivalent': {'AUX': 'verb', 'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb'}, 'évident': {'ADJ': 'adjective', 'AUX': 'verb', 'VERB': 'verb'}}, `*`, tagger=None, clitics=("l'", "d'", "j'", "m'", "t'", "s'", "n'", "c'", "qu'", "jusqu'", "lorsqu'", "puisqu'", "quoiqu'"), pronouns=('-je', '-tu', '-il', '-elle', '-on', '-ce', '-nous', '-vous', '-ils', '-elles', '-t-il', '-t-elle', '-t-on', '-t-ils', '-t-elles', '-moi', '-toi', '-le', '-la', '-les', '-lui', '-leur', '-y', '-en'))

A [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks) `extra` detector: heteronyms whose part of speech picks the reading.

Run it on the *speech* text ([`prepare_speech_text()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.prepare_speech_text)): a stray verse-initial
capital fools the tagger the same way it fools the speech model.

* **Parameters:**
  * **rules** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – `{word: {UPOS tag: reading name}}`, words matched case-insensitively
    (default `FRENCH_POS_HETERONYMS`).
  * **tagger** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> (offset, token, UPOS)`; default [`spacy_tagger()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.spacy_tagger)
    (French), loaded on first use.
  * **clitics** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Elision clitics (straight apostrophe, lowercase): a risk right after
    one of them (“l’” then “Est”) gets it as its `clitic`; an opening quote
    does not count.
  * **pronouns** ([`Collection`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Collection)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – As for [`flag_risks()`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.flag_risks): before one of them (“Est” of “Est-ce”) the
    verb reading is expected, whatever the tag (French by default, as `rules`).
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Risk`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Risk)]]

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
  [`SpeechText`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.SpeechText)
* **Returns:**
  A [`SpeechText`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.SpeechText).

### voxy.speechtext.spacy_tagger(model='fr_core_news_sm')

A [`Tagger`](_autosummary/voxy.speechtext.html.md#voxy.speechtext.Tagger) over a spaCy pipeline, loaded on first use.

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


# _autosummary/voxy.splice.html.md

# voxy.splice

Correct words in a recording, in the speaker’s voice: find, render, splice, check.

```pycon
>>> from voxy.splice import replace_words
>>> fixed = replace_words("narration.wav", "Anna Smyth", "Anna Smith",
...                       voice="ada")
>>> fixed.passed, fixed.save("narration-fixed.wav")
```

Replace the whole coarticulated phrase, not one word: a surname spliced alone was
heard with the wrong first consonant, because the first name before it anticipates
the old surname’s lips; replacing first name and surname worked (voxy#38).

Steps, each a seam (keyword argument of `replace_words`):

- `words`: the recording’s timed ASR words (default: `transcriber(audio)`,
  `voxy.refprep.transcribe`); `old` is found among them (`find_phrase`).
- `render(text) -> (samples, sample_rate)`: the new phrase in the voice
  (default `tts_render(voice)`: `voxy.text_to_speech`; a speech-to-speech
  conversion of a spoken correction, or a local clone, plug in the same way).
- The cut lands at the quietest moment near each end of the phrase
  (`cut_points`): in the gap when there is one, and a little past ASR’s word
  times when there is none, since those are often early (a final /z/ left behind
  was heard as “Smith’s”). The render is trimmed, resampled, loudness-matched to
  what it replaces (`level`: by default the RMS of the loud frames on both
  sides, `speech_level`, so pauses do not count), and crossfaded. With
  `keep_pauses` (default), the pauses the cut removed are put back around the
  render from the cut’s own edges, so they keep their length and their background.
- `background(samples, sample_rate, length)`: what is mixed under the render so
  the recording’s floor does not drop out while the new words play (default
  `quiet_background`: the recording’s quietest frames, or nothing when even
  those are not quiet, as in wall-to-wall audio; `None` for no background).
- `verify`: checks of the result (default `heard_check`: the new words are
  transcribed where they were put, and the old ones are gone; `voice_check`
  compares the new phrase’s voice print with the rest of the recording’s,
  `voxy.speakers`).

```pycon
>>> import numpy as np
>>> sr = 8000
>>> tone = lambda s, amp: amp * np.sin(np.arange(int(s * sr)) / 3).astype(np.float32)
>>> gap = np.zeros(sr // 2)
>>> speech = np.concatenate([tone(1, .3), gap, tone(1, .3), gap, tone(.5, .3)])
>>> words = [{"text": "Hello", "start": 0.0, "end": 1.0},
...          {"text": "Smyth", "start": 1.5, "end": 2.5},
...          {"text": "there.", "start": 3.0, "end": 3.5}]
>>> fixed = replace_words(speech, "smyth", "Smith", words=words, sample_rate=sr,
...                       render=lambda text: (tone(0.8, 0.9), sr), verify=())
>>> fixed.replaced, round(fixed.start, 3), round(fixed.end, 3), fixed.passed
((1.375, 2.625), 1.48, 2.28, None)
```

### Module Attributes

| [`DFLT_MAX_MARGIN_MS`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_MAX_MARGIN_MS)        | How far a cut may sit from the phrase when the neighbouring gap is wider.                                                                              |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_SNAP_MS`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_SNAP_MS)              | How far past an ASR word boundary the cut may look for a quiet moment.                                                                                 |
| [`DFLT_QUIET_TOLERANCE_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_QUIET_TOLERANCE_DB)   | Frames within this many dB of the quietest count as equally quiet.                                                                                     |
| [`DFLT_LOUD_MARGIN_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_LOUD_MARGIN_DB)       | Frames within this many dB of the loudest count as speech when matching levels.                                                                        |
| [`DFLT_CHECK_CONTEXT_S`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_CHECK_CONTEXT_S)      | Audio heard around the splice when checking it (ASR needs some context).                                                                               |
| [`DFLT_PAUSE_DROP_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_PAUSE_DROP_DB)        | A frame this far below the loudest of a stretch counts as pause, not speech.                                                                           |
| [`DFLT_BACKGROUND_SHARE`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_BACKGROUND_SHARE)     | Share of the recording's frames, the quietest, that its background is built from.                                                                      |
| [`DFLT_BACKGROUND_DROP_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_BACKGROUND_DROP_DB)   | Those frames count as background only this far below the speech level, or further.                                                                     |
| [`DFLT_BACKGROUND_SPREAD_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_BACKGROUND_SPREAD_DB) |                                                                                                                                                        |
| [`DFLT_PAUSE_ABOVE_FLOOR_DB`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_PAUSE_ABOVE_FLOOR_DB) | A frame within this much of the recording's floor counts as pause when padding: soft consonants (/f/, /s/, /h/, 25-35 dB below the vowel) stay speech. |
| [`FLOOR_PERCENTILE`](_autosummary/voxy.splice.html.md#voxy.splice.FLOOR_PERCENTILE)          | this percentile of its frame levels.                                                                                                                   |
| [`DFLT_RENDER_FORMATS`](_autosummary/voxy.splice.html.md#voxy.splice.DFLT_RENDER_FORMATS)       | ElevenLabs returns mp3 by default; raw PCM decodes without ffmpeg.                                                                                     |

### Functions

| [`cap_peak`](_autosummary/voxy.splice.html.md#voxy.splice.cap_peak)(samples[, peak])                          | `samples`, scaled down if needed so that no sample exceeds `peak`.                                                                                                                                |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`crossfade_join`](_autosummary/voxy.splice.html.md#voxy.splice.crossfade_join)(head, middle, tail, \*, fade)       | `(head + middle + tail, where middle starts in it)`, with linear crossfades of up to `fade` samples at each join (shorter where a piece is too short; none at an edge of the audio).              |
| [`cut_points`](_autosummary/voxy.splice.html.md#voxy.splice.cut_points)(samples, sample_rate, words, ...)       | Where to cut (s): the quietest moment before `words[first]` and after `words[last]`, searched in the gap to the neighbouring word (up to `max_margin`) and at least `snap` past the ASR boundary. |
| [`edge_pauses`](_autosummary/voxy.splice.html.md#voxy.splice.edge_pauses)(samples, sample_rate, \*[, ...])       | Seconds of pause at the start and at the end of `samples`: frames at or below `quiet_db` when given (e.g. the recording's floor plus a margin), else more than `drop_db` below its loudest frame. |
| [`find_phrase`](_autosummary/voxy.splice.html.md#voxy.splice.find_phrase)(words, phrase, \*[, occurrence])       | Indices `(first, last)` of the `occurrence`-th run of ASR words saying `phrase`.                                                                                                                  |
| [`heard_check`](_autosummary/voxy.splice.html.md#voxy.splice.heard_check)(\*[, transcriber, context, heard_as])  | A check: are the new words transcribed where they were spliced in, and the old gone?                                                                                                              |
| [`match_loudness`](_autosummary/voxy.splice.html.md#voxy.splice.match_loudness)(samples, reference, ...[, ...])     | `samples` scaled to `reference`'s `level`, its peak capped at `peak`.                                                                                                                             |
| [`quiet_background`](_autosummary/voxy.splice.html.md#voxy.splice.quiet_background)(samples, sample_rate, length, \*) | `length` samples of the recording's background, or `None` when it has none quiet enough to trust.                                                                                                 |
| [`quietest`](_autosummary/voxy.splice.html.md#voxy.splice.quietest)(samples, sample_rate, lo, hi, \*[, ...])  | The time (s) of the quietest frame in `[lo, hi]`; of equally quiet frames (within `tolerance_db`), the one nearest the middle of the window.                                                      |
| [`recording_floor`](_autosummary/voxy.splice.html.md#voxy.splice.recording_floor)(samples, sample_rate)              | The level (dB) of a recording's background: a low percentile of its frames.                                                                                                                       |
| [`replace_words`](_autosummary/voxy.splice.html.md#voxy.splice.replace_words)(audio, old, new, \*[, voice, ...])   | Replace the spoken phrase `old` with `new`, rendered in `voice`.                                                                                                                                  |
| [`speech_level`](_autosummary/voxy.splice.html.md#voxy.splice.speech_level)(samples, sample_rate, \*[, ...])      | RMS of the loud frames (within `margin_db` of the loudest), so that pauses do not lower it; plain RMS when there is no full frame.                                                                |
| [`tts_render`](_autosummary/voxy.splice.html.md#voxy.splice.tts_render)([voice, backend, voices, ...])          | A `render` speaking the text with `voxy.text_to_speech` in `voice`.                                                                                                                               |
| [`voice_check`](_autosummary/voxy.splice.html.md#voxy.splice.voice_check)(\*[, embed, min_similarity, window])   | A check: does the new phrase sound like the rest of the recording's speaker?                                                                                                                      |

### Classes

| [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)(speech, old, new, start, end, ...)   | A corrected recording, where the new phrase is, and what the checks found.   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------|

### voxy.splice.DFLT_BACKGROUND_DROP_DB *= 20.0*

Those frames count as background only this far below the speech level, or further.

### voxy.splice.DFLT_BACKGROUND_SHARE *= 0.05*

Share of the recording’s frames, the quietest, that its background is built from.

### voxy.splice.DFLT_BACKGROUND_SPREAD_DB *= 6.0*

… and its quiet frames must be steady (within this spread), as noise is and
speech or music is not.

### voxy.splice.DFLT_CHECK_CONTEXT_S *= 1.0*

Audio heard around the splice when checking it (ASR needs some context).

### voxy.splice.DFLT_LOUD_MARGIN_DB *= 20.0*

Frames within this many dB of the loudest count as speech when matching levels.

### voxy.splice.DFLT_MAX_MARGIN_MS *= 250*

How far a cut may sit from the phrase when the neighbouring gap is wider.

### voxy.splice.DFLT_PAUSE_ABOVE_FLOOR_DB *= 10.0*

A frame within this much of the recording’s floor counts as pause when padding:
soft consonants (/f/, /s/, /h/, 25-35 dB below the vowel) stay speech.

### voxy.splice.DFLT_PAUSE_DROP_DB *= 25.0*

A frame this far below the loudest of a stretch counts as pause, not speech.

### voxy.splice.DFLT_QUIET_TOLERANCE_DB *= 1.0*

Frames within this many dB of the quietest count as equally quiet.

### voxy.splice.DFLT_RENDER_FORMATS *= {'elevenlabs': 'pcm_24000'}*

ElevenLabs returns mp3 by default; raw PCM decodes without ffmpeg.

### voxy.splice.DFLT_SNAP_MS *= 80*

How far past an ASR word boundary the cut may look for a quiet moment.

### voxy.splice.FLOOR_PERCENTILE *= 5*

this percentile of its frame levels.

* **Type:**
  The recording’s floor

### *class* voxy.splice.Replacement(speech, old, new, start, end, replaced, checks=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A corrected recording, where the new phrase is, and what the checks found.

#### *property* audio *: [bytes](https://docs.python.org/3/builtins/stdtypes.html#bytes)*

The WAV bytes.

#### *property* passed *: [bool](https://docs.python.org/3/builtins/functions.html#bool) | [None](https://docs.python.org/3/builtins/constants.html#None)*

True if every check passed; None when no check ran.

#### save(path)

Write the WAV to `path`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.splice.cap_peak(samples, peak=0.99)

`samples`, scaled down if needed so that no sample exceeds `peak`.

```pycon
>>> cap_peak(np.array([0.5, -2.0]), 1.0).tolist()
[0.25, -1.0]
```

* **Return type:**
  `ndarray`

### voxy.splice.crossfade_join(head, middle, tail, `*`, fade)

`(head + middle + tail, where middle starts in it)`, with linear crossfades
of up to `fade` samples at each join (shorter where a piece is too short; none
at an edge of the audio).

```pycon
>>> joined, at = crossfade_join(np.ones(10), np.ones(6), np.ones(10), fade=2)
>>> len(joined), at
(22, 8)
>>> joined, at = crossfade_join(np.ones(0), np.ones(6), np.ones(10), fade=2)
>>> len(joined), at
(14, 0)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.splice.cut_points(samples, sample_rate, words, first, last, `*`, max_margin=0.25, snap=0.08)

Where to cut (s): the quietest moment before `words[first]` and after
`words[last]`, searched in the gap to the neighbouring word (up to
`max_margin`) and at least `snap` past the ASR boundary. A phrase at an
edge of the audio is cut at that edge.

```pycon
>>> sr, tone = 8000, np.ones(8000)
>>> x = np.concatenate([tone, np.zeros(1600), tone, np.zeros(8000), tone])
>>> ws = [{"start": 0, "end": 1}, {"start": 1.2, "end": 2.2}, {"start": 3.2, "end": 4.2}]
>>> cut_points(x, sr, ws, 1, 1), cut_points(x, sr, ws, 0, 0)[0], cut_points(x, sr, ws, 2, 2)[1]
((1.095, 2.325), 0.0, 4.2)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### voxy.splice.edge_pauses(samples, sample_rate, `*`, quiet_db=None, drop_db=25.0)

Seconds of pause at the start and at the end of `samples`: frames at or below
`quiet_db` when given (e.g. the recording’s floor plus a margin), else more than
`drop_db` below its loudest frame.

```pycon
>>> x = np.concatenate([np.zeros(800), 0.5 * np.ones(1600), np.zeros(2400)])
>>> edge_pauses(x, 8000)
(0.1, 0.3)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### voxy.splice.find_phrase(words, phrase, `*`, occurrence=0)

Indices `(first, last)` of the `occurrence`-th run of ASR words saying `phrase`.

```pycon
>>> ws = [{"text": " Anna"}, {"text": " Smyth,"}, {"text": " Anna"}, {"text": " Smyth."}]
>>> find_phrase(ws, "anna smyth"), find_phrase(ws, "Anna … Smyth", occurrence=1)
((0, 1), (2, 3))
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.splice.heard_check(`*`, transcriber=None, context=1.0, heard_as=None)

A check: are the new words transcribed where they were spliced in, and the old gone?

`transcriber(wav_path) -> segments` (default `voxy.refprep.transcribe`) runs
on the splice plus `context` seconds each side. `heard_as` is the new phrase
as ASR writes it, when that differs from the text rendered (“Dr. Patterson”
for “Doctor Patterson”); default: the replacement’s `new`. The old phrase
counts as heard only as a whole run of its words (“anna jones”, not “anna”),
and not at all when the new phrase contains it.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.splice.match_loudness(samples, reference, sample_rate, \*, level=<function speech_level>, peak=0.99)

`samples` scaled to `reference`’s `level`, its peak capped at `peak`.

```pycon
>>> x = match_loudness(0.1 * np.ones(160), np.r_[0.5 * np.ones(160), np.zeros(800)], 8000)
>>> round(float(x.max()), 3)
0.5
```

* **Return type:**
  `ndarray`

### voxy.splice.quiet_background(samples, sample_rate, length, `*`, share=0.05, drop_db=20.0, spread_db=6.0)

`length` samples of the recording’s background, or `None` when it has none
quiet enough to trust.

The background is made of the quietest `share` of its 10 ms frames, in time
order, overlap-added (`_overlap_add`) and cycled to `length`. It is used only
when every one of those frames is at least `drop_db` below `speech_level` and
they are steady (within `spread_db` of each other): otherwise they would carry
speech (a recording with no pause) or music (wall-to-wall audio), and nothing is
better than that under the new words.
O(len(samples)).

```pycon
>>> rng = np.random.default_rng(0)
>>> x = np.concatenate([np.full(4000, 0.5), 0.005 * rng.standard_normal(2400)])
>>> bg = quiet_background(x, 8000, 5000)
>>> len(bg), round(float(np.sqrt(np.mean(bg**2))), 4)  # the floor's quietest frames
(5000, 0.0044)
>>> print(quiet_background(np.full(8000, 0.5), 8000, 5000))  # wall-to-wall
None
```

* **Return type:**
  `ndarray` | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.splice.quietest(samples, sample_rate, lo, hi, `*`, tolerance_db=1.0, fallback=None)

The time (s) of the quietest frame in `[lo, hi]`; of equally quiet frames
(within `tolerance_db`), the one nearest the middle of the window. When no
frame lies there (an empty window, or one past the last full frame):
`fallback`, default `lo`.

```pycon
>>> x = np.concatenate([np.ones(800), np.zeros(800), np.ones(800)])
>>> quietest(x, 8000, 0.0, 0.3)
0.145
>>> quietest(x, 8000, 0.3, 0.3), quietest(x, 8000, 0.3, 0.35, fallback=0.31)
(0.3, 0.31)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.splice.recording_floor(samples, sample_rate)

The level (dB) of a recording’s background: a low percentile of its frames.

```pycon
>>> rng = np.random.default_rng(0)
>>> x = np.concatenate([0.5 * np.ones(8000), 0.01 * rng.standard_normal(8000)])
>>> round(recording_floor(x, 8000))
-41
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.splice.replace_words(audio, old, new, \*, voice=None, render=None, words=None, transcriber=None, sample_rate=None, occurrence=0, crossfade_ms=15, max_margin_ms=250, snap_ms=80, level=<function speech_level>, keep_pauses=True, background=<function quiet_background>, verify=None)

Replace the spoken phrase `old` with `new`, rendered in `voice`.

* **Parameters:**
  * **audio** – A WAV path or bytes (channels averaged), or raw mono samples (with
    `sample_rate=`; integer PCM is scaled to `[-1, 1)`).
  * **old** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The phrase as spoken (several words: see the module docstring).
  * **new** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – What it should say.
  * **voice** – The speaker’s voice, for the default `render` (a library name, a
    backend voice, a profile). `voice` or `render` is required.
  * **render** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `text -> (samples, sample_rate)`; default `tts_render(voice)`.
    A render that is silent raises `ValueError`.
  * **words** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Timed ASR words of `audio`; default `transcriber(audio)`.
  * **transcriber** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `wav_path -> segments` (default `voxy.refprep.transcribe`),
    for `words` and the default check.
  * **occurrence** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Which occurrence of `old` (0: the first).
  * **crossfade_ms** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Length of each crossfade.
  * **max_margin_ms** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – The furthest a cut may sit from the phrase, in a gap.
  * **snap_ms** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – How far past an ASR boundary a cut may look for quiet.
  * **level** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`float`](https://docs.python.org/3/builtins/functions.html#float)]) – `(samples, sample_rate) -> level` the render is matched on;
    default `speech_level` (e.g. `partial(speech_level, margin_db=10)`).
  * **keep_pauses** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Put back, around the render, the pauses at the edges of the
    cut (taken from the cut itself, background included), so the pauses
    keep their length; `False` for the tighter splice.
  * **background** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], `ndarray` | [`None`](https://docs.python.org/3/builtins/constants.html#None)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(samples, sample_rate, length) -> samples or None`: what to
    mix under the render (`None` from it: nothing); default
    `quiet_background`, which gives nothing for audio with no quiet
    frames (wall-to-wall speech or music); `None` for no background.
  * **verify** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)] | [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A check or checks (`(samples, sample_rate, replacement) -> dict`
    with a `passed` key); default `heard_check`; `()` for none.
* **Return type:**
  [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)

### voxy.splice.speech_level(samples, sample_rate, `*`, margin_db=20.0)

RMS of the loud frames (within `margin_db` of the loudest), so that pauses
do not lower it; plain RMS when there is no full frame.

```pycon
>>> x = np.concatenate([0.5 * np.ones(800), np.zeros(8000)])
>>> round(speech_level(x, 8000), 3), round(float(np.sqrt(np.mean(x**2))), 3)
(0.5, 0.151)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### voxy.splice.tts_render(voice=None, `*`, backend=None, voices=None, use_library=True, model=None, \*\*tts_kwargs)

A `render` speaking the text with `voxy.text_to_speech` in `voice`.

The voice is resolved once, here (`voxy.facade.resolve_voice`, with
`voices`, `use_library` and `model`’s backend), and every render
synthesizes with what it resolved to. Backends whose default output is
compressed get a WAV/PCM format (`DFLT_RENDER_FORMATS`) unless
`output_format=` is given; other `tts_kwargs` go to `text_to_speech`.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### voxy.splice.voice_check(`*`, embed=None, min_similarity=None, window=None)

A check: does the new phrase sound like the rest of the recording’s speaker?

Cosine similarity of the voice print of the new phrase and of the rest
(`voxy.speakers.voice_print`, ECAPA in its own environment unless `embed`
is given). `min_similarity` defaults to `speakers.DFLT_MATCH_SIMILARITY`
(below it, a window counts as someone else); `window` (s) defaults to the
speakers’ window, shortened to the phrase. Fails, with a `reason`, when the
new phrase is the whole recording.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Replacement`](_autosummary/voxy.splice.html.md#voxy.splice.Replacement)], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]


# _autosummary/voxy.stores.html.md

# voxy.stores

Where voxy keeps its data: voice records and audio, as `MutableMapping` stores.

Layout under the data root (`$VOXY_DATA_DIR`, default `~/.local/share/voxy`
via `config2py`), one subfolder per kind of data:

> voices/{name}.json        voice records: aliases, consent, one profile per backend
> samples/{name}/{file}     prepared audio a clone is made from
> sources/{name}/{file}     raw source media the samples were cut from

Callers take a store as an argument (`voices=`, `samples=`) and never build
paths themselves, so moving the data elsewhere (another folder, S3, a database)
means passing a different `MutableMapping`. Folders are created on first write.

```pycon
>>> import tempfile
>>> root = tempfile.mkdtemp()
>>> voices = voices_store(rootdir=root)
>>> voices["ada"] = {"name": "ada"}
>>> list(voices), voices["ada"]
(['ada'], {'name': 'ada'})
>>> samples = samples_store("ada", rootdir=root)
>>> samples["clip.wav"] = b"RIFF"
>>> list(samples)
['clip.wav']
```

### Functions

| [`audio_store`](_autosummary/voxy.stores.html.md#voxy.stores.audio_store)(kind, voice, \*[, rootdir])   | Audio files of one voice and kind, `filename -> bytes`.                           |
|--------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`check_voice_name`](_autosummary/voxy.stores.html.md#voxy.stores.check_voice_name)(name)                    | Return `name` if it can name a voice (one path segment), else raise.              |
| [`kind_dir`](_autosummary/voxy.stores.html.md#voxy.stores.kind_dir)(kind, \*parts[, rootdir])        | The folder for one kind of data, optionally a subfolder (not created here).       |
| [`samples_store`](_autosummary/voxy.stores.html.md#voxy.stores.samples_store)(voice, \*[, rootdir])       | The prepared samples a clone of `voice` is made from.                             |
| [`sources_store`](_autosummary/voxy.stores.html.md#voxy.stores.sources_store)(voice, \*[, rootdir])       | The raw source media `voice`'s samples were cut from.                             |
| [`voices_store`](_autosummary/voxy.stores.html.md#voxy.stores.voices_store)(\*[, rootdir])               | Voice records, `name -> dict`, as `voices/{name}.json` (other files ignored).     |
| [`voxy_cache_dir`](_autosummary/voxy.stores.html.md#voxy.stores.voxy_cache_dir)(\*parts)                   | Intermediates (worker scratch audio, logs): `$VOXY_CACHE_DIR` or `~/.cache/voxy`. |
| [`voxy_data_dir`](_autosummary/voxy.stores.html.md#voxy.stores.voxy_data_dir)()                           | The data root: `$VOXY_DATA_DIR` if set, else the platform's app-data folder.      |

### voxy.stores.audio_store(kind, voice, `*`, rootdir=None)

Audio files of one voice and kind, `filename -> bytes`.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.stores.check_voice_name(name)

Return `name` if it can name a voice (one path segment), else raise.

```pycon
>>> check_voice_name("ada")
'ada'
>>> check_voice_name("../x")
Traceback (most recent call last):
  ...
ValueError: Invalid voice name '../x': use one non-empty segment without '/', '\' or '..'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.stores.kind_dir(kind, \*parts, rootdir=None)

The folder for one kind of data, optionally a subfolder (not created here).

```pycon
>>> import tempfile
>>> root = tempfile.mkdtemp()
>>> kind_dir("samples", "ada", rootdir=root).relative_to(root).as_posix()
'samples/ada'
```

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.stores.samples_store(voice, `*`, rootdir=None)

The prepared samples a clone of `voice` is made from.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.stores.sources_store(voice, `*`, rootdir=None)

The raw source media `voice`’s samples were cut from.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.stores.voices_store(`*`, rootdir=None)

Voice records, `name -> dict`, as `voices/{name}.json` (other files ignored).

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.stores.voxy_cache_dir(\*parts)

Intermediates (worker scratch audio, logs): `$VOXY_CACHE_DIR` or `~/.cache/voxy`.

```pycon
>>> voxy_cache_dir("logs", "asr.log").name
'asr.log'
```

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### voxy.stores.voxy_data_dir()

The data root: `$VOXY_DATA_DIR` if set, else the platform’s app-data folder.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)


# _autosummary/voxy.takes.html.md

# voxy.takes

Takes: spoken clips kept for good, so a text said once in a voice is never paid for twice.

A *segment* is one text in one voice: the text, the backend, the voice, the model and
the synthesis settings. Its key is a hash of those, so the same line (“Round 2 of 5”,
“Breathe out on the swing”) reached from any document resolves to the same segment
and reuses its audio. A segment holds one or more *takes* (renders of it), each with
its metadata: backend, voice, model, settings, when it was made, its duration and its
character count (what a paid backend bills). A segment can pin the take renders use;
otherwise a chooser picks one (default: the latest).

Unlike [`voxy.speech_cache`](_autosummary/voxy.speech_cache.html.md#module-voxy.speech_cache) (one take per request, a disposable cache under
`~/.cache`), takes are kept data: they live under the data root
(`$VOXY_DATA_DIR/takes`, default `~/.local/share/voxy/takes`), in any
`MutableMapping` from relative path to bytes. The layout is flat keys, so the same
keys work on S3 or any other byte store:

```default
{key}/segment.json             text, backend, voice, model, settings, pin (written once)
{key}/{take_id}.json           one take's metadata (written after its audio)
{key}/{take_id}.{format}       the take's audio
```

A segment’s takes are the `{take_id}.json` files under its key: adding one writes only
new files, so two processes adding to the same segment never overwrite each other. (A
segment written by an older voxy also lists its take ids in `segment.json`; those
count too.) The key is made from the voice and model *as the backend sees them*
([`canonical_identity()`](_autosummary/voxy.takes.html.md#voxy.takes.canonical_identity)): a library name and the voice id it resolves to, or no
model and the backend’s default one, are the same segment. Segments kept under the key
of the arguments as given are still found.

```pycon
>>> import tempfile
>>> from voxy.base import Speech
>>> takes = Takes(rootdir=tempfile.mkdtemp(), voices={})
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

| [`KEY_VERSION`](_autosummary/voxy.takes.html.md#voxy.takes.KEY_VERSION)         | Bump when the meaning of a key changes, so old segments stop matching.                                                                          |
|----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| [`KEY_HEX_CHARS`](_autosummary/voxy.takes.html.md#voxy.takes.KEY_HEX_CHARS)       | no collision in any real library).                                                                                                              |
| [`CHARACTER_HEX_CHARS`](_autosummary/voxy.takes.html.md#voxy.takes.CHARACTER_HEX_CHARS) | Hex characters of the hash of a character's direction and options, in its key's voice.                                                          |
| [`DEFAULT_MODELS`](_autosummary/voxy.takes.html.md#voxy.takes.DEFAULT_MODELS)      | The model a backend uses when none is asked for, by backend; extend for another backend (data, so building a key never creates a model object). |

### Functions

| [`canonical_identity`](_autosummary/voxy.takes.html.md#voxy.takes.canonical_identity)(backend, voice, model, \*)   | `(backend, voice, model)` as the backend sees them, so equal audio has one key.    |
|--------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`first`](_autosummary/voxy.takes.html.md#voxy.takes.first)(takes)                                    | The oldest take.                                                                   |
| [`latest`](_autosummary/voxy.takes.html.md#voxy.takes.latest)(takes)                                   | The most recent take (the default chooser).                                        |
| [`segment_key`](_autosummary/voxy.takes.html.md#voxy.takes.segment_key)(text, \*, backend, voice[, ...])    | The segment's key: a hash of everything that reaches the audio.                    |
| [`takes_store`](_autosummary/voxy.takes.html.md#voxy.takes.takes_store)(\*[, rootdir])                      | The default byte store: `takes/` under the voxy data root (folders made on write). |

### Classes

| [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)(key, take_id, text, backend, voice, model)   | One render of a segment (metadata only; the audio is `Takes.audio(take)`).   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`Takes`](_autosummary/voxy.takes.html.md#voxy.takes.Takes)([store, rootdir, choose, clock, ...])       | Segments and their takes over a byte store.                                  |

### voxy.takes.CHARACTER_HEX_CHARS *= 12*

Hex characters of the hash of a character’s direction and options, in its key’s voice.

### voxy.takes.DEFAULT_MODELS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[], [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)]]* *= {'elevenlabs': <function <lambda>>}*

The model a backend uses when none is asked for, by backend; extend for another
backend (data, so building a key never creates a model object).

### voxy.takes.KEY_HEX_CHARS *= 20*

no collision in any real library).

* **Type:**
  Hex characters kept of the segment hash (80 bits

### voxy.takes.KEY_VERSION *= 1*

Bump when the meaning of a key changes, so old segments stop matching.

### *class* voxy.takes.Take(key, take_id, text, backend, voice, model, settings=dict(), format='mp3', created='', duration=None, characters=0, sample_rate=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One render of a segment (metadata only; the audio is `Takes.audio(take)`).

### *class* voxy.takes.Takes(store=None, \*, rootdir=None, choose=<function latest>, clock=<function \_utc_now>, synthesize=None, canonical=<function canonical_identity>, voices=None, list_prefix=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Segments and their takes over a byte store.

* **Parameters:**
  * **store** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `MutableMapping` from relative path to bytes (default
    [`takes_store()`](_autosummary/voxy.takes.html.md#voxy.takes.takes_store), a folder under the data root).
  * **rootdir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Data root for the default store (tests pass a temporary folder).
  * **choose** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)]], [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)]) – Picks the take to use among a segment’s takes when none is pinned
    (default [`latest()`](_autosummary/voxy.takes.html.md#voxy.takes.latest)).
  * **clock** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[], [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]) – `() -> datetime`, for the `created` stamp.
  * **synthesize** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, voice, **options) -> Speech` used by [`speak()`](_autosummary/voxy.takes.html.md#voxy.takes.Takes.speak)
    when the call gives none (default voxy’s `text_to_speech`).
  * **canonical** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(backend, voice, model) -> (backend, voice, model)` that
    the key is made from (default [`canonical_identity()`](_autosummary/voxy.takes.html.md#voxy.takes.canonical_identity), with
    `voices`); `None` keys the arguments as given.
  * **voices** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The voice library the default `canonical` resolves names in
    (default the user’s).
  * **list_prefix** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `prefix -> keys under it`, to list one segment’s takes without
    scanning the whole store (an S3 prefix listing, say). It must return every
    such key, in full: a missing one reads as no take, and is rendered again.

A new `segment.json` is created only if absent: atomically in the default
store, else through `store.setdefault` (atomic too if the outermost store
overrides it with a conditional put).

#### add(speech, `*`, text, backend, voice, model=None, settings=None, duration=None)

Keep `speech` as a new take of its segment (made if new); return it.

* **Return type:**
  [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)

#### chosen(key)

The take renders use: the pinned one, else `choose(takes)`; None if none.

* **Return type:**
  [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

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

#### keys_for(text, `*`, backend, voice, model=None, settings=None)

The segment’s key, then the key of the arguments as given if it differs (older segments).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### missing(texts, `*`, backend, voice, model=None, settings=None)

The texts with no take yet: what [`speak()`](_autosummary/voxy.takes.html.md#voxy.takes.Takes.speak) would render (and bill).

```pycon
>>> import tempfile
>>> Takes(rootdir=tempfile.mkdtemp(), voices={}).missing(["a", "bb"], backend="x", voice="v")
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
(voxy’s [`text_to_speech()`](_autosummary/voxy.facade.html.md#voxy.facade.text_to_speech)), called with `backend`,
`model` and `settings`; it is the only thing here that can spend money.

* **Return type:**
  [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)

#### speech(take)

The take as a [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech) (`cached=True`: no spend).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)

#### takes(key)

The segment’s takes, oldest first (empty if the segment is unknown).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)]

### voxy.takes.canonical_identity(backend, voice, model, `*`, voices=None)

`(backend, voice, model)` as the backend sees them, so equal audio has one key.

The backend’s registry name, the voice a library name or alias resolves to (its
id at that backend) and the backend’s default model when none is given
([`DEFAULT_MODELS`](_autosummary/voxy.takes.html.md#voxy.takes.DEFAULT_MODELS)). A character (`voxy.add_character`) is its stock voice id
plus a hash of its direction and options, so renaming or re-spelling it keeps its
takes, and editing its direction does not serve the old ones; anything that cannot
be resolved stays as given. The key follows the library as it is now (add an alias
or edit a voice and a segment may be rendered again).

```pycon
>>> lib = {"ada": {"name": "ada", "profiles": {"elevenlabs": {
...     "segment": "v-ada", "speaker_id": 1, "model_type": "elevenlabs", "sample_rate": 24000}}}}
>>> canonical_identity("ElevenLabs", "ada", "m1", voices=lib)
('elevenlabs', 'v-ada', 'm1')
>>> canonical_identity("elevenlabs", "v-ada", "m1", voices=lib)
('elevenlabs', 'v-ada', 'm1')
>>> canonical_identity("no-such-backend", "v", None, voices={})
('no-such-backend', 'v', None)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)]

### voxy.takes.first(takes)

The oldest take.

* **Return type:**
  [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)

### voxy.takes.latest(takes)

The most recent take (the default chooser).

* **Return type:**
  [`Take`](_autosummary/voxy.takes.html.md#voxy.takes.Take)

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


# _autosummary/voxy.textsplit.html.md

# voxy.textsplit

Split long text (a chapter) into chunks a speech model can say in one breath.

Local cloning models drift, rush or hallucinate past roughly 20-40 seconds of
speech, so long text is spoken chunk by chunk and the audio joined with
controlled pauses. Paragraphs are kept apart (they get a longer pause); inside a
paragraph, whole sentences are packed into chunks of at most `max_chars`, and
only a sentence longer than that is cut, at a clause break if it has one.

```pycon
>>> split_text("One. Two!\n\nThree is a longer sentence, with a clause.", max_chars=20)
[['One. Two!'], ['Three is a longer', 'sentence,', 'with a clause.']]
```

### Module Attributes

| [`ABBREVIATIONS`](_autosummary/voxy.textsplit.html.md#voxy.textsplit.ABBREVIATIONS)   | Words ending in a period that don't end a sentence ("Mr.   |
|------------------------------------------------------------------|------------------------------------------------------------|

### Functions

| [`split_sentences`](_autosummary/voxy.textsplit.html.md#voxy.textsplit.split_sentences)(paragraph)        | The sentences of `paragraph` (whitespace normalised).                        |
|------------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`split_text`](_autosummary/voxy.textsplit.html.md#voxy.textsplit.split_text)(text, \*[, max_chars]) | Paragraphs of chunks: `[[chunk, ...], ...]`, each chunk at most `max_chars`. |

### voxy.textsplit.ABBREVIATIONS *= frozenset({'capt', 'ch', 'col', 'dr', 'etc', 'fig', 'gen', 'jr', 'lt', 'mr', 'mrs', 'ms', 'mt', 'no', 'prof', 'rev', 'sgt', 'sr', 'st', 'vol', 'vs'})*

Words ending in a period that don’t end a sentence (“Mr. Darcy”).

### voxy.textsplit.split_sentences(paragraph)

The sentences of `paragraph` (whitespace normalised).

```pycon
>>> split_sentences('He said "Go." Then   Mr. Darcy left.')
['He said "Go."', 'Then Mr. Darcy left.']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.textsplit.split_text(text, `*`, max_chars=300)

Paragraphs of chunks: `[[chunk, ...], ...]`, each chunk at most `max_chars`.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]


# _autosummary/voxy.voiceprints.html.md

# voxy.voiceprints

Voice prints of known people, keyed by their acquaint id, behind a consent gate.

This module stores voice prints and names the voices of a diarized recording that
match one; [`voxy.speakers`](_autosummary/voxy.speakers.html.md#module-voxy.speakers) stays the embedding math it builds on, and never
imports this module. It imports scribed only for [`who_said_what()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.who_said_what).

A voice print used to recognise someone is **biometric data** in the GDPR’s sense
(Art. 4(14): “personal data resulting from specific technical processing relating to
the physical, physiological or behavioural characteristics of a natural person, which
allow or confirm the unique identification of that natural person”), and processing
it to identify a person is a special category (Art. 9(1)). Outside purely personal or
household use, it needs a lawful basis under Art. 6 *and* an Art. 9(2) condition,
here explicit consent (Art. 9(2)(a)). Two steps process it:

- **Enrolment** stores a person’s print. The gate here: the owner of this machine
  (acquaint’s operator, the `self` anchor in acquaint’s local config, or the one
  record marked `operator: true`) enrols their own voice freely, and that basis is
  checked again against the current owner at every enrolment; anyone else is refused
  unless a `consent` record is given (free text, the same shape as a voice record’s
  `consent`: who agreed, to what, when, how). [`forget()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.forget) erases a print (Art. 17).
- **Identification** ([`identifier()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.identifier), `voxy who-said-what`) computes a print of
  *every* voice in a recording to compare it with the enrolled ones, including the
  voices of people never enrolled. Those prints stay in memory and are not stored,
  and by default nothing is written about an unmatched voice beyond its letter
  (`keep_best=True` adds its nearest enrolled person, for debugging). Running it on
  other people’s recordings still needs a lawful basis and notice to those recorded;
  this module cannot check that for you.

Naming a speaker in *one* transcript (scribed’s `labels=`) stores nothing and needs
no enrolment.

A record, `voiceprints/{person}.json` under voxy’s data root:

```default
{"person": "ada", "name": "Ada", "model": "...ecapa-voxceleb",
 "basis": "consent", "consent": "...", "vector": [...], "seconds": 412.0,
 "sources": {"<source id>#<cluster>": {"vector": [...], "seconds": 412.0, "added": "..."}}}
```

`basis` is `"owner"` (with `owner`: whose machine enrolled it) or `"consent"`;
only a print with a consent record, or the current owner’s, is used to identify.
`vector` is the seconds-weighted mean of the sources’ prints, so enrolling from
another meeting refines it, and enrolling the same source again replaces that
source’s contribution instead of counting it twice.

```pycon
>>> import tempfile, numpy as np
>>> store = voiceprints_store(rootdir=tempfile.mkdtemp())
>>> _ = enrol("ada", np.eye(3)[0], 10, source="m1", registry=store, owner="ada")
>>> _ = enrol("ada", np.eye(3)[1], 10, source="m2", registry=store, owner="ada")
>>> np.round(enrolled_vectors(store, owner="ada")["ada"], 3).tolist(), store["ada"]["seconds"]
([0.707, 0.707, 0.0], 20.0)
>>> try:
...     enrol("carl", np.eye(3)[2], 5, source="m1", registry=store, owner="ada")
... except ConsentRequired as e:
...     print(str(e)[:41])
Enrolling 'carl' stores a biometric voice
```

### Module Attributes

| [`WHO_INSTALL_HINT`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.WHO_INSTALL_HINT)   | What to install for who-said-what (diarization and the people registry).   |
|---------------------------------------------------------------------|----------------------------------------------------------------------------|

### Functions

| [`check_consent`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.check_consent)(person, consent, \*, owner)         | The basis for enrolling `person`: `"owner"` or `"consent"`, else raise.                                                       |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| [`check_person_id`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.check_person_id)(person)                           | `person` if it is a valid id: a voice name in lower case (one file per person, whatever the file system's case rules).        |
| [`clusters_named`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.clusters_named)(turns_or_result, cluster)          | The turns and the cluster ids `cluster` names: a cluster id, or a label.                                                      |
| [`enrol`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.enrol)(person, vector, seconds, \*, source[, ...]) | Add (or replace) `source`'s voice print of `person` and return the record.                                                    |
| [`enrol_from_turns`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.enrol_from_turns)(person, audio, turns, ...)       | Enrol `person` from where `cluster` speaks in a diarized recording.                                                           |
| [`enrolled_vectors`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.enrolled_vectors)([registry, model, owner])        | `{person: unit vector}` of every print that may identify someone ([`usable()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.usable)). |
| [`forget`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.forget)(person, \*[, registry])                    | Erase `person`'s voice print (GDPR Art.                                                                                       |
| [`identifier`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.identifier)([registry, threshold, keep_best, ...]) | scribed's `identify` step: name the clusters whose voice matches an enrolled print.                                           |
| [`owner_id`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.owner_id)()                                        | The owner's acquaint id (acquaint's operator), or None when acquaint names no one.                                            |
| [`person_name`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.person_name)(person)                               | The display name acquaint has for `person` (an id), or None.                                                                  |
| [`source_id`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.source_id)(path, \*[, chunk])                      | A stable id for a recording's content (a hash of its first MiB and its size).                                                 |
| [`usable`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.usable)(record, \*, owner)                         | Whether `record` may be used to identify someone: it carries a consent record, or it is the current owner's own print.        |
| [`voiceprints_store`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.voiceprints_store)(\*[, rootdir])                  | Voice-print records, `person id -> dict`, as `voiceprints/{id}.json`.                                                         |
| [`who_said_what`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.who_said_what)(audio, \*[, threshold, ...])        | scribed's `who_said_what` with the enrolled voices named (needs `voxy[who]`).                                                 |

### Exceptions

| [`ConsentRequired`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.ConsentRequired)   | Enrolling someone other than the owner without a consent record.   |
|--------------------------------------------------------------------|--------------------------------------------------------------------|

### *exception* voxy.voiceprints.ConsentRequired

Bases: [`PermissionError`](https://docs.python.org/3/builtins/exceptions.html#PermissionError)

Enrolling someone other than the owner without a consent record.

### voxy.voiceprints.WHO_INSTALL_HINT *= "pip install 'voxy[who]'"*

What to install for who-said-what (diarization and the people registry).

### voxy.voiceprints.check_consent(person, consent, `*`, owner)

The basis for enrolling `person`: `"owner"` or `"consent"`, else raise.

```pycon
>>> check_consent("ada", None, owner="ada"), check_consent("carl", "said yes", owner="ada")
('owner', 'consent')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.voiceprints.check_person_id(person)

`person` if it is a valid id: a voice name in lower case (one file per person,
whatever the file system’s case rules).

```pycon
>>> check_person_id("ada")
'ada'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.voiceprints.clusters_named(turns_or_result, cluster)

The turns and the cluster ids `cluster` names: a cluster id, or a label.

`turns_or_result` is a list of turns, or a who-said-what JSON (`{"turns",
"identities"}`), whose labels then name clusters too; a label given to several
clusters (a voice the diarizer split) names them all.

```pycon
>>> clusters_named({"turns": [[0, 1, "S0"]], "identities": {
...     "S0": {"label": "Ada"}, "S2": {"label": "Ada"}}}, "Ada")
([[0, 1, 'S0']], ['S0', 'S2'])
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### voxy.voiceprints.enrol(person, vector, seconds, `*`, source, consent=None, name=None, registry=None, owner=None, model='speechbrain/spkrec-ecapa-voxceleb', replaces=None)

Add (or replace) `source`’s voice print of `person` and return the record.

* **Parameters:**
  * **person** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The person’s acquaint id (e.g. `ada`).
  * **vector** (`ndarray`) – A voice print (e.g. a `speakers.ClusterPrint.vector`).
  * **seconds** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – How much voice it was made from (its weight in the combined print).
  * **source** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Which recording (and cluster) it came from.
  * **consent** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The person’s consent record; required for anyone but the owner (a
    consent given at an earlier enrolment counts).
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Display name (default: acquaint’s, else the id).
  * **registry** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The store (default [`voiceprints_store()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.voiceprints_store)).
  * **owner** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The owner’s acquaint id (default [`owner_id()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.owner_id)).
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The embedding model the print was made with (prints of different
    models never mix).
  * **replaces** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Drop the sources whose key starts with this first (a recording
    enrolled again, whatever its clusters were called then).
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.voiceprints.enrol_from_turns(person, audio, turns, cluster, `*`, consent=None, registry=None, owner=None, model='speechbrain/spkrec-ecapa-voxceleb', \*\*embed_kwargs)

Enrol `person` from where `cluster` speaks in a diarized recording.

`turns` are the recording’s diarization turns (scribed’s `Turn` s or
`(start, end, cluster)` rows) or a who-said-what JSON; `cluster` is a cluster id
or, with a who-said-what JSON, a label (every cluster with that label is
enrolled, each as its own source). The print is made from where the cluster
speaks alone. The consent check runs before any audio is processed.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### voxy.voiceprints.enrolled_vectors(registry=None, `*`, model=None, owner=None)

`{person: unit vector}` of every print that may identify someone ([`usable()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.usable)).

Only `model`’s prints, if given. `owner` defaults to [`owner_id()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.owner_id).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `ndarray`]

### voxy.voiceprints.forget(person, `*`, registry=None)

Erase `person`’s voice print (GDPR Art. 17); True if there was one.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.voiceprints.identifier(registry=None, `*`, threshold=0.5, keep_best=False, model='speechbrain/spkrec-ecapa-voxceleb', owner=None, embed=None, \*\*embed_kwargs)

scribed’s `identify` step: name the clusters whose voice matches an enrolled print.

Returns `(wav_path, turns) -> {cluster: {"label", "confidence", "person",
"seconds"}}` for the matched clusters only (`label` the person’s name,
`person` their acquaint id, `confidence` the cosine similarity); scribed
letters the others. `keep_best=True` also returns each unmatched cluster’s
nearest enrolled person and similarity (`{"best": ...}`, no label), for
debugging: that guess at an unidentified voice is then written wherever the
result goes. Only prints of `model` that may identify someone are compared: a
consented print, or the current owner’s (`owner`, default [`owner_id()`](_autosummary/voxy.voiceprints.html.md#voxy.voiceprints.owner_id)).

```pycon
>>> import scribed
>>> t = scribed.who_said_what("meeting.m4a", identify=identifier())
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### voxy.voiceprints.owner_id()

The owner’s acquaint id (acquaint’s operator), or None when acquaint names no one.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.voiceprints.person_name(person)

The display name acquaint has for `person` (an id), or None.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.voiceprints.source_id(path, `*`, chunk=1048576)

A stable id for a recording’s content (a hash of its first MiB and its size).

A renamed or moved file keeps its id, so enrolling from it again replaces its
contribution instead of counting it twice.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### voxy.voiceprints.usable(record, `*`, owner)

Whether `record` may be used to identify someone: it carries a consent record,
or it is the current owner’s own print.

```pycon
>>> usable({"person": "ada", "basis": "owner"}, owner="ada"), usable({"person": "ada"}, owner="carl")
(True, False)
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### voxy.voiceprints.voiceprints_store(`*`, rootdir=None)

Voice-print records, `person id -> dict`, as `voiceprints/{id}.json`.

* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

### voxy.voiceprints.who_said_what(audio, `*`, threshold=0.5, keep_best=False, registry=None, \*\*options)

scribed’s `who_said_what` with the enrolled voices named (needs `voxy[who]`).

`options` go to `scribed.diarize.who_said_what` (`transcript=`, `turns=`,
`labels=`, speaker hints, transcription options).


# _autosummary/voxy.voicestudio_model.html.md

# voxy.voicestudio_model

Local description-prompted speech through VoiceStudio (Parler-TTS and friends).

A voice here is a *text description* (“a warm, low female voice, close to the
microphone”), not a recording: `voice` may be that string or a `VoiceProfile`
made by `design_voice`. Nothing is uploaded; weights run locally (CPU works,
slowly) and are fetched from Hugging Face on first use (`model_id=`; the default
is several GB, so `pip install 'voxy[voicestudio]'` does not download them).

The model call is a seam: `generate(text, description) -> (waveform, sample_rate)`
is injectable, so tests (and other VoiceStudio architectures) never load weights.

```pycon
>>> model = VoiceStudioSpeechModel(generate=lambda text, description: ([0.0] * 8, 8000))
>>> model.synthesize("Hi", "a calm voice").format
'wav'
```

### Classes

| [`VoiceStudioSpeechModel`](_autosummary/voxy.voicestudio_model.html.md#voxy.voicestudio_model.VoiceStudioSpeechModel)(\*[, model_id, ...])   | VoiceStudio (description-prompted TTS) as a voxy backend.   |
|------------------------------------------------------------------------------------------------|-------------------------------------------------------------|

### *class* voxy.voicestudio_model.VoiceStudioSpeechModel(`*`, model_id='parler-tts/parler-tts-mini-v1', device='cpu', generate=None)

Bases: [`SpeechModel`](_autosummary/voxy.base.html.md#voxy.base.SpeechModel)

VoiceStudio (description-prompted TTS) as a voxy backend.

* **Parameters:**
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Hugging Face id of the base model (default Parler-TTS mini).
  * **device** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Torch device for the default `generate`.
  * **generate** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `(text, description) -> (waveform, sample_rate)` (tests inject a fake).

#### design_voice(description, `*`, speaker_id=0, \*\*\_)

A profile for a voice described in words (no model call, nothing stored remotely).

* **Return type:**
  [`VoiceProfile`](_autosummary/voxy.base.html.md#voxy.base.VoiceProfile)

#### dflt_voice *: [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None)* *= 'A clear, natural voice speaking at a moderate pace with very clean audio.'*

the caller must).

* **Type:**
  Voice used when the caller names none (`None`

#### name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'voicestudio'*

Registry name of the backend (also each profile’s `model_type`).

#### synthesize(text, voice=None, \*\*kwargs)

Speech in the voice described by `voice` (a description or a profile).

* **Return type:**
  [`Speech`](_autosummary/voxy.base.html.md#voxy.base.Speech)


# _autosummary/voxy.wavutil.html.md

# voxy.wavutil

Mono PCM WAV in and out as float arrays, plus the few edits narration needs.

Every local backend and the reference-prep step exchange 16-bit PCM WAV files;
this module turns them into `float32` arrays in `[-1, 1]` and back, trims
silence, and joins pieces with pauses, using only numpy and the standard library.

```pycon
>>> import numpy as np
>>> data = write_wav(np.array([0.0, 0.5, -0.5], dtype=np.float32), 8000)
>>> samples, sr = read_wav(data)
>>> sr, np.round(samples, 3).tolist()
(8000, [0.0, 0.5, -0.5])
```

### Module Attributes

| [`WAVE_FORMAT_PCM`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.WAVE_FORMAT_PCM)        | integer PCM, IEEE float, and the extensible wrapper.                                                                                                   |
|-------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`WAVE_FORMAT_FLOAT`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.WAVE_FORMAT_FLOAT)      | integer PCM, IEEE float, and the extensible wrapper.                                                                                                   |
| [`WAVE_FORMAT_EXTENSIBLE`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.WAVE_FORMAT_EXTENSIBLE) | integer PCM, IEEE float, and the extensible wrapper.                                                                                                   |
| [`DFLT_LOSSY_BITRATE`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.DFLT_LOSSY_BITRATE)     | Bitrate when a render is encoded to a lossy format (mp3, aac, opus) and none is given.                                                                 |
| [`LOSSY_FORMATS`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.LOSSY_FORMATS)          | Formats whose encoder takes a bitrate (`-b:a`).                                                                                                        |
| [`SEEKABLE_FORMATS`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.SEEKABLE_FORMATS)       | Formats that state no duration at all unless the muxer can seek back and write it in the header, which a pipe does not allow.                          |
| [`RAW_FORMATS`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.RAW_FORMATS)            | Raw (headerless) formats voxy backends return, and ffmpeg's names for them.                                                                            |
| [`FFMPEG_MUXERS`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.FFMPEG_MUXERS)          | Audio formats ffmpeg_decode / ffmpeg_encode handle, with the muxer ffmpeg calls each one when that is not its own name.                                |
| [`DFLT_LOWPASS_TAPS`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.DFLT_LOWPASS_TAPS)      | Taps of the anti-aliasing filter applied before downsampling (odd).                                                                                    |
| [`DFLT_LOWPASS_SHARE`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.DFLT_LOWPASS_SHARE)     | The filter's cutoff, as a share of the target rate's Nyquist frequency.                                                                                |
| [`UPSAMPLE_EDGE`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.UPSAMPLE_EDGE)          | Samples mirrored at each edge before band-limited interpolation, so the FFT does not wrap the end of the signal onto its start (a click at both ends). |

### Functions

| [`check_audio_format`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.check_audio_format)(audio_format)                | Raise `ValueError` (before any paid work) for a format ffmpeg_\* can't do.                                                                                                                                                                                                                                   |
|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ffmpeg_decode`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.ffmpeg_decode)(audio, \*[, audio_format, ...])   | `(samples, sample_rate)` of audio in any format ffmpeg reads (mp3, ...), channels averaged, like [`read_wav()`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav).                                                                                                                                                |
| [`ffmpeg_encode`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.ffmpeg_encode)(samples, sample_rate, ...[, ...]) | `samples` (floats in `[-1, 1]`) as `audio_format` bytes ('mp3', 'flac', ...).                                                                                                                                                                                                                                |
| [`frame_db`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.frame_db)(samples, sample_rate, \*[, frame_ms])  | RMS level (dBFS) of consecutive `frame_ms` frames.                                                                                                                                                                                                                                                           |
| [`lowpass`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.lowpass)(samples, cutoff_hz, sample_rate, \*)    | `samples` with what lies above `cutoff_hz` removed (windowed-sinc FIR, Blackman window, zero phase: same length, no delay).                                                                                                                                                                                  |
| [`pcm_to_float`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.pcm_to_float)(raw[, width])                      | Little-endian PCM samples of `width` bytes as floats in about `[-1, 1]` (the most negative sample is a hair below -1).                                                                                                                                                                                       |
| [`read_wav`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav)(source)                                | `(samples, sample_rate)` of a WAV (path or bytes), channels averaged; reads what [`read_wav_channels()`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav_channels) reads.                                                                                                                                                 |
| [`read_wav_channels`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav_channels)(source)                       | `(samples (frames, channels), sample_rate)` of a WAV (path or bytes).                                                                                                                                                                                                                                        |
| [`resample`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.resample)(samples, from_rate, to_rate)           | Resampling for joining pieces (use ffmpeg or soxr for masters): band-limited interpolation when upsampling (a 24 kHz render put into a 48 kHz narration gets no images above 12 kHz); when downsampling, low-passed below the target's Nyquist frequency (so it does not alias), then linearly interpolated. |
| [`silence`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.silence)(ms, sample_rate)                        | `ms` milliseconds of silence.                                                                                                                                                                                                                                                                                |
| [`trim_silence`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.trim_silence)(samples, sample_rate, \*[, ...])   | Drop leading and trailing frames quieter than `threshold_db` (keeping `keep_ms`).                                                                                                                                                                                                                            |
| [`write_wav`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.write_wav)(samples, sample_rate)                 | Mono 16-bit PCM WAV bytes from floats in `[-1, 1]` (clipped).                                                                                                                                                                                                                                                |
| [`write_wav_channels`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.write_wav_channels)(samples, sample_rate)        | 32-bit float WAV bytes of `samples` `(frames, channels)` (or 1-D: mono), lossless, for handing audio to another process.                                                                                                                                                                                     |

### voxy.wavutil.DFLT_LOSSY_BITRATE *= '192k'*

Bitrate when a render is encoded to a lossy format (mp3, aac, opus) and none is given.

### voxy.wavutil.DFLT_LOWPASS_SHARE *= 0.95*

The filter’s cutoff, as a share of the target rate’s Nyquist frequency.

### voxy.wavutil.DFLT_LOWPASS_TAPS *= 255*

Taps of the anti-aliasing filter applied before downsampling (odd).

### voxy.wavutil.FFMPEG_MUXERS *= {'aac': 'adts', 'alaw': 'alaw', 'flac': 'flac', 'mp3': 'mp3', 'ogg': 'ogg', 'opus': 'opus', 'pcm': 's16le', 'ulaw': 'mulaw'}*

Audio formats ffmpeg_decode / ffmpeg_encode handle, with the muxer ffmpeg
calls each one when that is not its own name.

### voxy.wavutil.LOSSY_FORMATS *= frozenset({'aac', 'mp3', 'ogg', 'opus'})*

Formats whose encoder takes a bitrate (`-b:a`).

### voxy.wavutil.RAW_FORMATS *= {'alaw': 'alaw', 'pcm': 's16le', 'ulaw': 'mulaw'}*

Raw (headerless) formats voxy backends return, and ffmpeg’s names for them.

### voxy.wavutil.SEEKABLE_FORMATS *= frozenset({'flac'})*

Formats that state no duration at all unless the muxer can seek back and write it
in the header, which a pipe does not allow.

### voxy.wavutil.UPSAMPLE_EDGE *= 1024*

Samples mirrored at each edge before band-limited interpolation, so the FFT does not
wrap the end of the signal onto its start (a click at both ends).

### voxy.wavutil.WAVE_FORMAT_EXTENSIBLE *= 65534*

integer PCM, IEEE float, and the extensible wrapper.

* **Type:**
  WAV `fmt` format tags

### voxy.wavutil.WAVE_FORMAT_FLOAT *= 3*

integer PCM, IEEE float, and the extensible wrapper.

* **Type:**
  WAV `fmt` format tags

### voxy.wavutil.WAVE_FORMAT_PCM *= 1*

integer PCM, IEEE float, and the extensible wrapper.

* **Type:**
  WAV `fmt` format tags

### voxy.wavutil.check_audio_format(audio_format)

Raise `ValueError` (before any paid work) for a format ffmpeg_\* can’t do.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### voxy.wavutil.ffmpeg_decode(audio, `*`, audio_format=None, sample_rate=None, ffmpeg=None, timeout=None)

`(samples, sample_rate)` of audio in any format ffmpeg reads (mp3, …),
channels averaged, like [`read_wav()`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav).

A raw format (`RAW_FORMATS`: pcm, ulaw, alaw) has no header, so it needs
`audio_format` and `sample_rate`. Raises `RuntimeError` (naming the
remedy) when ffmpeg is not installed.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.wavutil.ffmpeg_encode(samples, sample_rate, audio_format, `*`, bitrate='192k', ffmpeg=None, timeout=None)

`samples` (floats in `[-1, 1]`) as `audio_format` bytes (‘mp3’, ‘flac’, …).

`bitrate` applies to the lossy formats (`LOSSY_FORMATS`); `None` leaves
the encoder’s default; `timeout` (seconds) kills a stuck ffmpeg.
libvorbis (‘ogg’) refuses a bitrate too high for the sample rate: the value
`DFLT_LOSSY_BITRATE`, passed or not, is then left to the encoder, any other
is an error.

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

### voxy.wavutil.frame_db(samples, sample_rate, `*`, frame_ms=10)

RMS level (dBFS) of consecutive `frame_ms` frames.

```pycon
>>> frame_db(np.zeros(160), 8000).round().tolist()
[-100.0, -100.0]
```

### voxy.wavutil.lowpass(samples, cutoff_hz, sample_rate, `*`, taps=255)

`samples` with what lies above `cutoff_hz` removed (windowed-sinc FIR,
Blackman window, zero phase: same length, no delay).

```pycon
>>> sr = 48000; t = np.arange(sr) / sr
>>> hiss = lowpass(np.sin(2 * np.pi * 12000 * t), 4000, sr)
>>> bool(np.abs(hiss[1000:-1000]).max() < 0.01)
True
```

* **Return type:**
  `ndarray`

### voxy.wavutil.pcm_to_float(raw, width=2)

Little-endian PCM samples of `width` bytes as floats in about `[-1, 1]`
(the most negative sample is a hair below -1).

8-bit PCM is unsigned (silence is 128); a trailing partial sample (a stream cut
mid-sample) is dropped.

```pycon
>>> pcm_to_float(b"\x00\x00\xff\x7f\x01").tolist()
[0.0, 1.0]
>>> pcm_to_float(bytes([0, 128, 255]), 1).tolist()
[-1.0, 0.0, 0.9921875]
>>> pcm_to_float(bytes([0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80]), 3).tolist()
[1.0, -1.0000001192092896]
```

* **Return type:**
  `ndarray`

### voxy.wavutil.read_wav(source)

`(samples, sample_rate)` of a WAV (path or bytes), channels averaged; reads
what [`read_wav_channels()`](_autosummary/voxy.wavutil.html.md#voxy.wavutil.read_wav_channels) reads.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.wavutil.read_wav_channels(source)

`(samples (frames, channels), sample_rate)` of a WAV (path or bytes).

Integer PCM (8, 16, 24, 32 bit) and 32-bit float, plain or extensible headers,
and streamed files whose header carries a placeholder size (the audio then ends
at a trailing chunk such as `LIST`, or at the end of the file).

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### voxy.wavutil.resample(samples, from_rate, to_rate)

Resampling for joining pieces (use ffmpeg or soxr for masters): band-limited
interpolation when upsampling (a 24 kHz render put into a 48 kHz narration gets no
images above 12 kHz); when downsampling, low-passed below the target’s Nyquist
frequency (so it does not alias), then linearly interpolated. The whole clip is
held in memory (about 1 GB to take 10 minutes from 24 to 48 kHz): fine for
rendered words and lines; use ffmpeg or soxr for long recordings.

```pycon
>>> len(resample(np.zeros(100), 8000, 16000)), len(resample(np.zeros(100), 16000, 8000))
(200, 50)
```

* **Return type:**
  `ndarray`

### voxy.wavutil.silence(ms, sample_rate)

`ms` milliseconds of silence.

```pycon
>>> len(silence(250, 8000))
2000
```

* **Return type:**
  `ndarray`

### voxy.wavutil.trim_silence(samples, sample_rate, `*`, threshold_db=-45.0, keep_ms=60)

Drop leading and trailing frames quieter than `threshold_db` (keeping `keep_ms`).

```pycon
>>> x = np.concatenate([np.zeros(800), 0.5 * np.ones(800), np.zeros(800)])
>>> len(trim_silence(x, 8000, keep_ms=0))
800
```

* **Return type:**
  `ndarray`

### voxy.wavutil.write_wav(samples, sample_rate)

Mono 16-bit PCM WAV bytes from floats in `[-1, 1]` (clipped).

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)

### voxy.wavutil.write_wav_channels(samples, sample_rate)

32-bit float WAV bytes of `samples` `(frames, channels)` (or 1-D: mono),
lossless, for handing audio to another process.

```pycon
>>> import numpy as np
>>> x = np.array([[0.25, -0.5], [1.5, 0.0]], dtype=np.float32)
>>> back, sr = read_wav_channels(write_wav_channels(x, 8000))
>>> sr, back.tolist()
(8000, [[0.25, -0.5], [1.5, 0.0]])
```

* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)


# _autosummary/voxy.weights.html.md

# voxy.weights

Where the local backends’ model weights come from: the Hugging Face Hub, or your own copy.

By default a worker downloads its weights from the Hub on first use, into `models/`
(`voxy.envs.models_dir`). If you keep a copy of that folder in an S3 bucket (weights
get withdrawn, and an unpinned model can change under you), say so in the stores file
(`$APPDATA_STORES`, default `~/.config/appdata/stores.toml`):

```default
[voxy.models]
backend = "s3"
bucket = "my-bucket"
tenant = "me"
profile = "my-aws-profile"     # optional
```

Then `voxy.worker.env_worker` calls [`ensure_weights()`](_autosummary/voxy.weights.html.md#voxy.weights.ensure_weights) before it starts a
worker: the files the backend needs that are not in `models/` are downloaded from
`s3://{bucket}/{tenant}/voxy/models/` and checked against the sha256 of the manifest
`s3://{bucket}/_meta/{tenant}/voxy/models.json` (made by `s3dol.tree_manifest`;
it also holds the symbolic links a Hugging Face cache is made of). Needs `voxy[s3]`.

The copy is a convenience, never a dependency: if it can’t be read, or doesn’t hold a
model, there is a warning or nothing, and the Hub serves as it does without it. With
`$VOXY_DATA_DIR` or `rootdir=` set, only that folder is used.

```pycon
>>> weights_of("f5tts")
['hf/hub/models--SWivid--F5-TTS', 'hf/hub/models--charactr--vocos-mel-24khz']
>>> weights_of("chatterbox", {"variant": "turbo"})
['hf/hub/models--ResembleAI--chatterbox-turbo']
>>> weights_of("no-such-environment")
[]
```

### Module Attributes

| [`STAGING`](_autosummary/voxy.weights.html.md#voxy.weights.STAGING)   | where downloads from the copy are completed.                                           |
|------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`HUB_FILES`](_autosummary/voxy.weights.html.md#voxy.weights.HUB_FILES) | The files that make `hub/blobs` a store shared between models, for the hub's own code. |
| [`WEIGHTS`](_autosummary/voxy.weights.html.md#voxy.weights.WEIGHTS)   | Environment name -> `init` -> what its worker reads, relative to `models/`.            |

### Functions

| [`ensure_weights`](_autosummary/voxy.weights.html.md#voxy.weights.ensure_weights)(env_name[, init, rootdir, ...])   | Bring what the worker of `env_name` reads from the configured copy, if any.      |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`weights_of`](_autosummary/voxy.weights.html.md#voxy.weights.weights_of)(env_name[, init])                     | What the worker of environment `env_name` reads under `models/` ([] if unknown). |
| [`weights_source`](_autosummary/voxy.weights.html.md#voxy.weights.weights_source)()                                 | The `[voxy.models]` entry of the stores file, if it names an S3 copy.            |

### Exceptions

| [`WeightsWarning`](_autosummary/voxy.weights.html.md#voxy.weights.WeightsWarning)   | The configured copy of the weights could not be used; the Hub will be.   |
|-------------------------------------------------------------------|--------------------------------------------------------------------------|

### voxy.weights.HUB_FILES *= ('hf/hub/blobs/.huggingface-shared-blobs',)*

The files that make `hub/blobs` a store shared between models, for the hub’s own code.

### voxy.weights.STAGING *= '.from-copy'*

where downloads from the copy are completed.

* **Type:**
  Under `models/`

### voxy.weights.WEIGHTS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)], [list](https://docs.python.org/3/builtins/stdtypes.html#list)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]]]* *= {'asr': <function \_asr>, 'chatterbox': <function \_chatterbox>, 'f5tts': <function <lambda>>, 'phonemes': <function <lambda>>, 'qwen3tts': <function \_qwen3tts>, 'speaker': <function <lambda>>, 'voxcpm': <function <lambda>>, 'xtts': <function <lambda>>}*

Environment name -> `init` -> what its worker reads, relative to `models/`.

### *exception* voxy.weights.WeightsWarning

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

The configured copy of the weights could not be used; the Hub will be.

### voxy.weights.ensure_weights(env_name, init=None, \*, rootdir=None, make_store=<function \_s3_store>, log=<built-in function print>)

Bring what the worker of `env_name` reads from the configured copy, if any.

Returns the files and links created under `models/`. `make_store(entry, prefix)`
gives the store that reads the bucket under a prefix.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.weights.weights_of(env_name, init=None)

What the worker of environment `env_name` reads under `models/` ([] if unknown).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.weights.weights_source()

The `[voxy.models]` entry of the stores file, if it names an S3 copy.

* **Return type:**
  [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/voxy.worker.html.md

# voxy.worker

Talk to a model running in another Python environment, as if it were local.

The worker itself is `ps.isolated.Worker` (`Worker` here, which also takes the
former `log_path=`; `WorkerError` is ps’s):
it starts an adapter file (`voxy/workers/<name>_adapter.py`) with an environment’s
interpreter, keeps it alive (weights load once), and turns each call into one JSON
line each way. This module adds what is voxy’s: `env_worker`, the one place an
environment and an adapter become a worker (voxy’s thread cap, weights folders and
log file), and `WorkerPool`, workers shared across threads.

```pycon
>>> import sys, tempfile, pathlib
>>> adapter = pathlib.Path(tempfile.mkdtemp()) / "echo_adapter.py"
>>> _ = adapter.write_text("def load(**kw): return kw\ndef echo(state, **kw): return {**state, **kw}")
>>> with Worker(sys.executable, adapter, init={"a": 1}) as w:
...     w.call("echo", b=2)
{'a': 1, 'b': 2}
```

### Functions

| [`env_worker`](_autosummary/voxy.worker.html.md#voxy.worker.env_worker)(spec, adapter, \*[, model, init, ...])   | A worker for adapter `adapter` in `spec`'s environment, its log `logs/<adapter>.log` under voxy's cache: the one place an environment and an adapter become a worker.   |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

### Classes

| [`Worker`](_autosummary/voxy.worker.html.md#voxy.worker.Worker)(python, adapter, \*[, log_path])   | `ps.isolated.Worker`, still accepting voxy's former `log_path=` (now `stderr=`).                                                                                                                                                                |
|--------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`WorkerPool`](_autosummary/voxy.worker.html.md#voxy.worker.WorkerPool)(spec, adapter, \*[, make])     | Shared workers of one adapter, one per `(model, threads, rootdir, init)`, each made once even when threads ask for it at the same time (so its environment is never built twice at once): `ps.isolated.WorkerPool` with voxy's `get` signature. |

### Exceptions

| [`WorkerError`](_autosummary/voxy.worker.html.md#voxy.worker.WorkerError)   | The worker failed a request (its traceback is in the message) or died (its log tail is).   |
|----------------------------------------------------------------|--------------------------------------------------------------------------------------------|

### *class* voxy.worker.Worker(python, adapter, `*`, log_path=None, \*\*kwargs)

Bases: `Worker`

`ps.isolated.Worker`, still accepting voxy’s former `log_path=` (now `stderr=`).

### *exception* voxy.worker.WorkerError

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

The worker failed a request (its traceback is in the message) or died (its log tail is).

### *class* voxy.worker.WorkerPool(spec, adapter, \*, make=<function env_worker>)

Bases: `WorkerPool`

Shared workers of one adapter, one per `(model, threads, rootdir, init)`, each made
once even when threads ask for it at the same time (so its environment is never
built twice at once): `ps.isolated.WorkerPool` with voxy’s `get` signature.

* **Parameters:**
  * **spec** ([`EnvSpec`](_autosummary/voxy.envs.html.md#voxy.envs.EnvSpec)) – The environment the adapter runs in (an `voxy.envs.EnvSpec`).
  * **adapter** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The adapter’s name (`workers/<adapter>_adapter.py`).
  * **make** – `(spec, adapter, *, model, threads, rootdir[, init]) -> Worker`; default
    `env_worker` (`init` is passed only when `get` was given one).

#### get(model, threads=None, rootdir=None, `*`, init=None)

The worker for this model, threads, data root and load options (made on first use).

`init` is more keyword arguments of the adapter’s `load` (`{"device": "mps"}`);
a worker is shared only by callers asking for the same ones.

* **Return type:**
  [`Worker`](_autosummary/voxy.worker.html.md#voxy.worker.Worker)

### voxy.worker.env_worker(spec, adapter, `*`, model=None, init=None, threads=None, rootdir=None, env_vars=None, auto_setup=True)

A worker for adapter `adapter` in `spec`’s environment, its log
`logs/<adapter>.log` under voxy’s cache: the one place an environment and an
adapter become a worker.

* **Parameters:**
  * **spec** ([`EnvSpec`](_autosummary/voxy.envs.html.md#voxy.envs.EnvSpec)) – The environment (built here if missing, unless `auto_setup` is False).
  * **adapter** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The adapter’s name (`workers/<adapter>_adapter.py`).
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Shorthand for `init={"model": model}`.
  * **init** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Keyword arguments of the adapter’s `load`.
  * **threads** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As `voxy.envs.worker_environ`.
  * **rootdir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – As `voxy.envs.worker_environ`.
  * **env_vars** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Extra environment variables of the worker.
  * **auto_setup** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Build a missing environment (else raise, naming the setup command).
* **Return type:**
  [`Worker`](_autosummary/voxy.worker.html.md#voxy.worker.Worker)


# _autosummary/voxy.workers.html.md

# voxy.workers

Backend adapters run by `voxy.worker` inside each backend’s own environment.

Each `*_adapter.py` wraps one model library with `load(**init)` and operations
such as `synthesize(state, *, text, ref_audio, ref_text, out_path, **params)`;
`ps.isolated.Worker` serves it. These files are executed by other interpreters,
so they import nothing from voxy; this folder is on their `sys.path`, so they
share helpers by plain import (`from _worker_threads import cap_torch_threads`).

### Functions

| [`adapter_path`](_autosummary/voxy.workers.html.md#voxy.workers.adapter_path)(name)   | The adapter file for `name` (e.g. 'f5tts' -> `f5tts_adapter.py`).   |
|-----------------------------------------------------------------------|---------------------------------------------------------------------|

### voxy.workers.adapter_path(name)

The adapter file for `name` (e.g. ‘f5tts’ -> `f5tts_adapter.py`).

```pycon
>>> adapter_path("f5tts").name
'f5tts_adapter.py'
```

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### Modules

| [`align_adapter`](_autosummary/voxy.workers.align_adapter.html.md#module-voxy.workers.align_adapter)           | Forced alignment with torchaudio's `MMS_FA` bundle (Meta's multilingual CTC aligner): character spans of words already known to be in the audio.            |
|------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`asr_adapter`](_autosummary/voxy.workers.asr_adapter.html.md#module-voxy.workers.asr_adapter)               | Speech recognition with timed words (scribed's faster-whisper backend), for reference prep.                                                                 |
| [`chatterbox_adapter`](_autosummary/voxy.workers.chatterbox_adapter.html.md#module-voxy.workers.chatterbox_adapter) | Chatterbox (Resemble AI): 'original' (emotion exaggeration, CFG), 'turbo' (faster), or 'multilingual' (23 languages; pass `language`, e.g. 'fr').           |
| [`demucs_adapter`](_autosummary/voxy.workers.demucs_adapter.html.md#module-voxy.workers.demucs_adapter)         | Demucs (Meta, MIT): split a recording into a voice stem and the rest (music, noise).                                                                        |
| [`f5tts_adapter`](_autosummary/voxy.workers.f5tts_adapter.html.md#module-voxy.workers.f5tts_adapter)           | F5-TTS (flow matching, zero-shot cloning from a reference clip and its text).                                                                               |
| [`kokoro_adapter`](_autosummary/voxy.workers.kokoro_adapter.html.md#module-voxy.workers.kokoro_adapter)         | Kokoro-82M through kokoro-onnx: stock voices on CPU, no torch, no reference clip.                                                                           |
| [`phonemes_adapter`](_autosummary/voxy.workers.phonemes_adapter.html.md#module-voxy.workers.phonemes_adapter)     | Phoneme recognition (wav2vec2 espeak CTC): frame-wise log-probabilities of a crop, and espeak phonemization.                                                |
| [`qwen3tts_adapter`](_autosummary/voxy.workers.qwen3tts_adapter.html.md#module-voxy.workers.qwen3tts_adapter)     | Qwen3-TTS (Alibaba Qwen): Base voice cloning from a clip and its text (ICL mode), and VoiceDesign (a voice from a description).                             |
| [`soulx_adapter`](_autosummary/voxy.workers.soulx_adapter.html.md#module-voxy.workers.soulx_adapter)           | SoulX-Singer (Soul AI Lab; code and weights Apache-2.0): zero-shot singing voice synthesis (notes and lyrics to a sung vocal) and singing voice conversion. |
| [`speaker_adapter`](_autosummary/voxy.workers.speaker_adapter.html.md#module-voxy.workers.speaker_adapter)       | Speaker embeddings (SpeechBrain ECAPA-TDNN) of sliding windows, for speaker filtering.                                                                      |
| [`voxcpm_adapter`](_autosummary/voxy.workers.voxcpm_adapter.html.md#module-voxy.workers.voxcpm_adapter)         | VoxCPM2 (OpenBMB): tokenizer-free diffusion-autoregressive cloning, 48 kHz output.                                                                          |
| [`xtts_adapter`](_autosummary/voxy.workers.xtts_adapter.html.md#module-voxy.workers.xtts_adapter)             | XTTS-v2 (Coqui, maintained by idiap as coqui-tts): GPT-style cloning from a short clip.                                                                     |


# _autosummary/voxy.workers.align_adapter.html.md

# voxy.workers.align_adapter

Forced alignment with torchaudio’s `MMS_FA` bundle (Meta’s multilingual CTC
aligner): character spans of words already known to be in the audio.

Run by `voxy.worker` in its own environment; audio is read with soundfile. The
aligner’s weights come from Meta’s MMS release, under a non-commercial licence
(CC-BY-NC-4.0, as far as the MMS release states; check before commercial use).

### Module Attributes

| [`LIGATURES`](_autosummary/voxy.workers.align_adapter.html.md#voxy.workers.align_adapter.LIGATURES)        | Letters NFKD leaves whole, spelled with the aligner's letters (French œ, ...).   |
|-------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`STAR`](_autosummary/voxy.workers.align_adapter.html.md#voxy.workers.align_adapter.STAR)             | The aligner's token for a word it has no letters for (a number, a symbol).       |
| [`MIN_CROP_SECONDS`](_autosummary/voxy.workers.align_adapter.html.md#voxy.workers.align_adapter.MIN_CROP_SECONDS) | The shortest stretch the aligner's convolutions take.                            |

### Functions

| [`align`](_autosummary/voxy.workers.align_adapter.html.md#voxy.workers.align_adapter.align)(state, \*, audio, words[, start, end, ...])   | `{"words": [{"start", "end", "score", "chars": [...]}, ...]}` for `words` (in order) in `audio`, or in its `start`-`end` stretch (s; times stay on the recording's clock); a word with no letter (a number) is placed as the star token.   |
|------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `load`(\*[, model, device])                                                                          |                                                                                                                                                                                                                                            |
| [`score`](_autosummary/voxy.workers.align_adapter.html.md#voxy.workers.align_adapter.score)(state, \*, audio, texts[, start, end, ...])   | `{"scores": [...]}`: for each of `texts`, the log-likelihood the aligner gives it over `audio` (cropped to `start`-`end` seconds when given), i.e. minus the CTC loss; `-inf` for a text too long for the crop.                            |

### voxy.workers.align_adapter.LIGATURES *= {'ß': 'ss', 'æ': 'ae', 'ø': 'o', 'ł': 'l', 'œ': 'oe', 'ʼ': "'", '’': "'"}*

Letters NFKD leaves whole, spelled with the aligner’s letters (French œ, …).

### voxy.workers.align_adapter.MIN_CROP_SECONDS *= 0.1*

The shortest stretch the aligner’s convolutions take.

### voxy.workers.align_adapter.STAR *= '\*'*

The aligner’s token for a word it has no letters for (a number, a symbol).

### voxy.workers.align_adapter.align(state, `*`, audio, words, start=None, end=None, max_seconds=30.0)

`{"words": [{"start", "end", "score", "chars": [...]}, ...]}` for `words`
(in order) in `audio`, or in its `start`-`end` stretch (s; times stay on the
recording’s clock); a word with no letter (a number) is placed as the star
token. A stretch longer than `max_seconds` is refused (memory grows fast: 150 s
took about 6 GB): align it in stretches.

### voxy.workers.align_adapter.score(state, `*`, audio, texts, start=None, end=None, max_seconds=30.0)

`{"scores": [...]}`: for each of `texts`, the log-likelihood the aligner
gives it over `audio` (cropped to `start`-`end` seconds when given), i.e.
minus the CTC loss; `-inf` for a text too long for the crop. Higher is more
likely; compare texts on the same crop only.

Every candidate must be spelled in letters: a number or a symbol would become the
“any sound” token, which fits any audio and would always win.


# _autosummary/voxy.workers.asr_adapter.html.md

# voxy.workers.asr_adapter

Speech recognition with timed words (scribed’s faster-whisper backend), for reference prep.

### Functions

| `load`(\*[, model, compute_type, device])   |    |
|---------------------------------------------|----|
| `transcribe`(state, \*, audio[, language])  |    |


# _autosummary/voxy.workers.chatterbox_adapter.html.md

# voxy.workers.chatterbox_adapter

Chatterbox (Resemble AI): ‘original’ (emotion exaggeration, CFG), ‘turbo’ (faster), or
‘multilingual’ (23 languages; pass `language`, e.g. ‘fr’).

### Functions

| `load`(\*[, variant, device])                        |    |
|------------------------------------------------------|----|
| `synthesize`(state, \*, text, ref_audio, ...[, ...]) |    |


# _autosummary/voxy.workers.demucs_adapter.html.md

# voxy.workers.demucs_adapter

Demucs (Meta, MIT): split a recording into a voice stem and the rest (music, noise).

Audio is read and written with soundfile; channels are matched and the rate converted
with Demucs’s own `convert_audio` (`julius.resample_frac`), so torchaudio’s I/O
backends play no part. `TORCH_HOME` (set by voxy) keeps the weights under voxy’s
models folder.

`rest` is the input minus the voice, so the two stems add back up to the input; a
model’s other stems never enter it. When the model is a bag in which one sub-model
alone makes the wanted stem (`htdemucs_ft`: one fine-tuned model per stem), only that
sub-model runs.

### Module Attributes

| [`CLIP_MODE`](_autosummary/voxy.workers.demucs_adapter.html.md#voxy.workers.demucs_adapter.CLIP_MODE)   | divide every stem by one common factor.   |
|--------------------------------------------------------------|-------------------------------------------|

### Functions

| `load`(\*[, model, device])                                                                       |                                                                               |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`separate`](_autosummary/voxy.workers.demucs_adapter.html.md#voxy.workers.demucs_adapter.separate)(state, \*, audio, out_dir[, stem, ...]) | Write `<stem>.wav` and `rest.wav` (the input minus the voice) into `out_dir`. |
| [`stem_model`](_autosummary/voxy.workers.demucs_adapter.html.md#voxy.workers.demucs_adapter.stem_model)(model, index)                         | The one sub-model of a bag that alone makes source `index`, else `model`.     |

### voxy.workers.demucs_adapter.CLIP_MODE *= 'rescale'*

divide every stem by one common factor.

* **Type:**
  Demucs’s guard against clipping

### voxy.workers.demucs_adapter.separate(state, `*`, audio, out_dir, stem='vocals', sample_rate=None, shifts=1, overlap=0.25, clip_mode='rescale', subtype='PCM_16')

Write `<stem>.wav` and `rest.wav` (the input minus the voice) into `out_dir`.

Both are WAV (`subtype`, default 16-bit PCM) with the model’s channels, at
`sample_rate` (default: the model’s rate). With `clip_mode="rescale"` (the
default), if either stem would clip both are scaled by one common factor, so
`voice + rest` is the input times that factor; `clip_mode=None` with
`subtype="FLOAT"` keeps the level exactly (values may exceed 1).

### voxy.workers.demucs_adapter.stem_model(model, index)

The one sub-model of a bag that alone makes source `index`, else `model`.

A bag weighs each sub-model’s estimate of each source; when a single sub-model
has a non-zero weight for a source, the bag’s estimate of it is that sub-model’s.


# _autosummary/voxy.workers.f5tts_adapter.html.md

# voxy.workers.f5tts_adapter

F5-TTS (flow matching, zero-shot cloning from a reference clip and its text).

### Functions

| `load`(\*[, model, ckpt_file, vocab_file, device])   |    |
|------------------------------------------------------|----|
| `synthesize`(state, \*, text, ref_audio, ...[, ...]) |    |


# _autosummary/voxy.workers.kokoro_adapter.html.md

# voxy.workers.kokoro_adapter

Kokoro-82M through kokoro-onnx: stock voices on CPU, no torch, no reference clip.

The model files come from the Hugging Face hub (`hf_hub_download`, cached under
`$HF_HOME`, which voxy sets for every worker); which repo, revision and files is
the caller’s `init` (`voxy.kokoro_model.KOKORO`). onnxruntime ignores
`OMP_NUM_THREADS`, so its thread pool is capped here from `$VOXY_NUM_THREADS`.

### Functions

| `load`(\*, repo_id, revision, model_file, ...)       |    |
|------------------------------------------------------|----|
| `synthesize`(state, \*, text, voice, out_path, lang) |    |


# _autosummary/voxy.workers.phonemes_adapter.html.md

# voxy.workers.phonemes_adapter

Phoneme recognition (wav2vec2 espeak CTC): frame-wise log-probabilities of a crop, and espeak phonemization.

### Module Attributes

| [`BLANK_SYMBOL`](_autosummary/voxy.workers.phonemes_adapter.html.md#voxy.workers.phonemes_adapter.BLANK_SYMBOL)   | the recogniser's padding symbol.   |
|-----------------------------------------------------------------|------------------------------------|

### Functions

| `emissions`(state, \*, audio[, start, end, ...])                                         |                                                                                         |
|------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| `load`(\*[, model, device])                                                              |                                                                                         |
| [`phonemize`](_autosummary/voxy.workers.phonemes_adapter.html.md#voxy.workers.phonemes_adapter.phonemize)(state, \*, texts[, language]) | espeak IPA of each text (the symbols the recogniser was trained on), stress marks kept. |

### voxy.workers.phonemes_adapter.BLANK_SYMBOL *= '<pad>'*

the recogniser’s padding symbol.

* **Type:**
  The CTC blank

### voxy.workers.phonemes_adapter.phonemize(state, `*`, texts, language='fr-fr')

espeak IPA of each text (the symbols the recogniser was trained on), stress marks kept.


# _autosummary/voxy.workers.qwen3tts_adapter.html.md

# voxy.workers.qwen3tts_adapter

Qwen3-TTS (Alibaba Qwen): Base voice cloning from a clip and its text (ICL mode), and VoiceDesign (a voice from a description).

The VoiceDesign model is loaded on the first `design` call, apart from Base.

### Functions

| [`design`](_autosummary/voxy.workers.qwen3tts_adapter.html.md#voxy.workers.qwen3tts_adapter.design)(state, \*, text, instruct, out_path[, ...])   | Speak `text` in a voice described by `instruct` (a new voice per seed).   |
|-------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| `load`(\*[, model_id, design_model_id, device, ...])                                                  |                                                                           |
| `synthesize`(state, \*, text, ref_audio, ...[, ...])                                                  |                                                                           |

### voxy.workers.qwen3tts_adapter.design(state, `*`, text, instruct, out_path, seed=None, language='English', non_streaming_mode=True, \*\*params)

Speak `text` in a voice described by `instruct` (a new voice per seed).


# _autosummary/voxy.workers.soulx_adapter.html.md

# voxy.workers.soulx_adapter

SoulX-Singer (Soul AI Lab; code and weights Apache-2.0): zero-shot singing voice
synthesis (notes and lyrics to a sung vocal) and singing voice conversion.

Runs in the `soulx` environment, with no voxy imports. SoulX-Singer is not
pip-installable, so `load` puts its checkout (`repo_dir`, fetched by voxy at a
pinned commit) on `sys.path`. Weights come from the Hugging Face Hub at pinned
revisions (into `HF_HOME`), unless `weights_dir` / `preprocess_dir` point at
local copies.

Operations:

- `sing(state, *, meta, prompt_audio, prompt_meta, out_path, ...)`: SVS. `meta`
  and `prompt_meta` are SoulX metadata (lists of segments); `prompt_audio` is a
  sung clip whose notes and words `prompt_meta` describes. Empty `phoneme`
  fields are filled here (English, with g2p_en).
- `convert(state, *, audio, prompt_audio, out_path, ...)`: SVC, audio to audio;
  F0 is extracted with RMVPE.
- `f0(state, *, audio, out_path=None)`: the RMVPE F0 of a clip (50 frames a second).
- `unload(state, *, component)`: free one model (‘svs’, ‘svc’ or ‘rmvpe’).

The SVS and SVC checkpoints are 2.8 GB each; each loads on first use (`preload`
loads them at start). On Apple Silicon the models run on MPS except the vocoder,
which runs on the CPU: its ISTFT head multiplies complex tensors, which torch 2.2’s
MPS backend rejects (an internal assert in BinaryKernel.mm). Output is written as
16-bit WAV, scaled down if it peaks above `peak`.

Usage disclaimer (upstream README): do not impersonate anyone without authorisation
or make deceptive audio; respect intellectual property, privacy and consent.

### Module Attributes

| [`WORD_JOINER`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.WORD_JOINER)    | Joins the words sung on one note (an elision) in a `text` token; voxy.soulx writes it (its `WORD_JOINER`).   |
|-----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| [`DFLT_FADE_S`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.DFLT_FADE_S)    | Fade-out and fade-in length where segments meet (they are rendered separately and added, not overlapped).    |
| [`SINGERS`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.SINGERS)        | The two singers; loading one frees the other (2.8 GB each, about 6 GB in use).                               |
| [`NOTE_FIELDS`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.NOTE_FIELDS)    | Per-note fields of a segment, which must all have one token per note.                                        |
| [`NLTK_RESOURCES`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.NLTK_RESOURCES) | g2p_en's NLTK resources (nltk 3.9 tags with the `_eng` tagger).                                              |

### Functions

| [`convert`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.convert)(state, \*, audio, prompt_audio, out_path)   | SVC: re-voice the sung `audio` with the timbre of `prompt_audio`.              |
|------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`f0`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.f0)(state, \*, audio[, out_path])                    | RMVPE F0 of `audio` on SoulX's 20 ms grid (Hz, 0 when unvoiced).               |
| [`fill_phonemes`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.fill_phonemes)(state, meta)                          | `meta` with each empty `phoneme` field filled from its `text` (English).       |
| [`load`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.load)(\*, repo_dir[, weights, preprocess, ...])      | Get ready to sing (models load on first use, or now for those in `preload`).   |
| [`phonemize_en`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.phonemize_en)(word, g2p)                             | SoulX's token for an English word: `en_` and its ARPAbet phones joined by '-'. |
| [`sing`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.sing)(state, \*, meta, prompt_audio, ...[, ...])     | SVS: sing `meta` in the voice of `prompt_audio`, into `out_path`.              |
| [`unload`](_autosummary/voxy.workers.soulx_adapter.html.md#voxy.workers.soulx_adapter.unload)(state, \*, component)                        | Free one component's weights; returns what stays loaded.                       |

### voxy.workers.soulx_adapter.DFLT_FADE_S *= 0.02*

Fade-out and fade-in length where segments meet (they are rendered separately
and added, not overlapped).

### voxy.workers.soulx_adapter.NLTK_RESOURCES *= {'corpora/cmudict': 'cmudict', 'taggers/averaged_perceptron_tagger_eng': 'averaged_perceptron_tagger_eng'}*

g2p_en’s NLTK resources (nltk 3.9 tags with the `_eng` tagger).

### voxy.workers.soulx_adapter.NOTE_FIELDS *= ('duration', 'text', 'phoneme', 'note_pitch', 'note_type')*

Per-note fields of a segment, which must all have one token per note.

### voxy.workers.soulx_adapter.SINGERS *= ('svs', 'svc')*

The two singers; loading one frees the other (2.8 GB each, about 6 GB in use).

### voxy.workers.soulx_adapter.WORD_JOINER *= '+'*

Joins the words sung on one note (an elision) in a `text` token; voxy.soulx
writes it (its `WORD_JOINER`).

### voxy.workers.soulx_adapter.convert(state, `*`, audio, prompt_audio, out_path, auto_shift=True, pitch_shift=0, n_steps=None, cfg=None, seed=None, peak=0.95)

SVC: re-voice the sung `audio` with the timbre of `prompt_audio`.

`auto_shift` moves the melody into the prompt voice’s register (the shift
used is returned); `pitch_shift` sets it in semitones instead.

### voxy.workers.soulx_adapter.f0(state, `*`, audio, out_path=None)

RMVPE F0 of `audio` on SoulX’s 20 ms grid (Hz, 0 when unvoiced).

### voxy.workers.soulx_adapter.fill_phonemes(state, meta)

`meta` with each empty `phoneme` field filled from its `text` (English).

### voxy.workers.soulx_adapter.load(`*`, repo_dir, weights=None, preprocess=None, weights_dir=None, preprocess_dir=None, device='auto', preload=())

Get ready to sing (models load on first use, or now for those in `preload`).

* **Parameters:**
  * **repo_dir** – The SoulX-Singer checkout.
  * **weights** – `{"repo_id", "revision"}` of the SVS/SVC weights on the Hub.
  * **preprocess** – `{"repo_id", "revision"}` of the repo holding RMVPE.
  * **weights_dir** – Local folders with the same files, instead.
  * **preprocess_dir** – Local folders with the same files, instead.
  * **device** – ‘auto’ (MPS when available, else CPU), ‘cpu’, ‘mps’ or ‘cuda’.
  * **preload** – Components to load now (‘svs’, ‘svc’, ‘rmvpe’).

### voxy.workers.soulx_adapter.phonemize_en(word, g2p)

SoulX’s token for an English word: `en_` and its ARPAbet phones joined by ‘-‘.

The words of an elision (`me+and`, sung on one note) are phonemized one by
one and their phones joined into the one token.

### voxy.workers.soulx_adapter.sing(state, `*`, meta, prompt_audio, prompt_meta, out_path, control='score', auto_shift=False, pitch_shift=0, n_steps=None, cfg=None, seed=None, peak=0.95, fade_s=0.02)

SVS: sing `meta` in the voice of `prompt_audio`, into `out_path`.

`control='score'` follows the notes; `'melody'` follows each segment’s
`f0`. `pitch_shift` transposes by that many semitones; `auto_shift`
(upstream’s median rule, recomputed for each segment) is best left off for a
score of several segments. Each segment is placed at its `time[0]`, with
`fade_s` fades where segments meet.

### voxy.workers.soulx_adapter.unload(state, `*`, component)

Free one component’s weights; returns what stays loaded.


# _autosummary/voxy.workers.speaker_adapter.html.md

# voxy.workers.speaker_adapter

Speaker embeddings (SpeechBrain ECAPA-TDNN) of sliding windows, for speaker filtering.

### Functions

| [`embed`](_autosummary/voxy.workers.speaker_adapter.html.md#voxy.workers.speaker_adapter.embed)(state, \*, audio, out_path[, spans, ...])   | Embed windows of `window` s every `hop` s inside `spans` (default: all).   |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `load`(\*[, model, device])                                                                        |                                                                            |

### voxy.workers.speaker_adapter.embed(state, `*`, audio, out_path, spans=None, window=1.0, hop=0.1, batch=64)

Embed windows of `window` s every `hop` s inside `spans` (default: all).

Saves `times` (n, 2) and unit `vectors` (n, d) to the `.npz` `out_path`.
A span shorter than `window` gets one window, its own length.


# _autosummary/voxy.workers.voxcpm_adapter.html.md

# voxy.workers.voxcpm_adapter

VoxCPM2 (OpenBMB): tokenizer-free diffusion-autoregressive cloning, 48 kHz output.

### Functions

| `load`(\*[, model_id, device, optimize, ...])                                                       |                                                                                                               |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| [`synthesize`](_autosummary/voxy.workers.voxcpm_adapter.html.md#voxy.workers.voxcpm_adapter.synthesize)(state, \*, text, ref_audio, ...[, ...]) | `prompt_mode`: 'continuation' (clip + its text: closest match), 'reference' (clip only, isolated), or 'both'. |

### voxy.workers.voxcpm_adapter.synthesize(state, `*`, text, ref_audio, ref_text, out_path, seed=None, prompt_mode='continuation', \*\*params)

`prompt_mode`: ‘continuation’ (clip + its text: closest match), ‘reference’
(clip only, isolated), or ‘both’.


# _autosummary/voxy.workers.xtts_adapter.html.md

# voxy.workers.xtts_adapter

XTTS-v2 (Coqui, maintained by idiap as coqui-tts): GPT-style cloning from a short clip.

### Functions

| `load`(\*[, model_name, model_path, ...])            |    |
|------------------------------------------------------|----|
| `synthesize`(state, \*, text, ref_audio, ...[, ...]) |    |


# ai-agents.html.md

# For AI agents

`voxy` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `voxy`

Read first whenever spoken voice must be generated - “use voice X to…”, “use a cloned voice for…”, “have X narrate…”, “say/read this in X’s voice”, voice-over, dubbing, giving characters voices, text-to-speech, which voices we have, cloning or designing a voice - and when making a video, animation, podcast or demo where a character or narrator speaks. voxy is the fleet’s voice-generation facade; never call a TTS SDK directly.

```bash
gh skill install thorwhalen/voxy voxy --agent claude-code
```

Source: [`voxy/data/skills/voxy`](https://github.com/thorwhalen/voxy/tree/HEAD/voxy/data/skills/voxy) (bundled with the pip package).

The bundled skills are also on disk after `pip install voxy`, under the package’s `data/skills/` directory; link them into an agent without network access with `skill link-skills <that directory>`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/voxy/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/voxy/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`voxy.md`](https://thorwhalen.github.io/voxy/voxy.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/voxy/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-28 09:48 UTC** from commit 00267b8 on branch main, for **voxy 0.0.107** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.107) is behind the latest release on PyPI (0.0.108): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 00267b8ed1b62e348a5498b86f4f81e937ef8f3a |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 52269084197                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 00267b8ed1b62e348a5498b86f4f81e937ef8f3a (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #00658b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.108, newer than the documented version (0.0.107).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 00267b8ed1b62e348a5498b86f4f81e937ef8f3a
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


