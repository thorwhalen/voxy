"""
Local voice cloning: speak any text in a voice learned from a short reference clip.

Each backend here (F5-TTS, Chatterbox, XTTS-v2, ...) is a model that runs on your
own machine, CPU included. A *voice* is a reference: a clean clip of the speaker
plus its transcript, as a ``VoiceProfile`` whose segment is plain data
(``{"ref_audio": path, "ref_text": text}``), so it can be saved in the voice
library and reused by every local backend.

    >>> import voxy                                                     # doctest: +SKIP
    >>> model = voxy.create_speech_model("f5tts")                      # doctest: +SKIP
    >>> voice = model.clone_voice("ref.wav", "What the clip says.")     # doctest: +SKIP
    >>> model.synthesize(chapter_text, voice, nfe_step=32).save("ch1.wav")  # doctest: +SKIP

Long text is split into paragraphs and sentence-packed chunks (``voxy.textsplit``),
each chunk is synthesized, trimmed of edge silence, and joined with ``gap_ms`` of
pause (``paragraph_gap_ms`` between paragraphs).

``LocalSpeechModel`` holds what every local model shares (chunking, joining, the
worker); ``LocalCloneSpeechModel`` adds reference voices. A local model with stock
voices (``voxy.kokoro_model``) subclasses ``LocalSpeechModel`` directly.

Seams (keyword arguments of every model):

- ``generate(text, **voice_request, **params) -> (samples, sample_rate)``: the
  model call (``voice_request`` is ``ref_audio``/``ref_text`` for a cloner, ``voice``
  for kokoro). Default: a ``voxy.worker.Worker`` running the backend's adapter in its
  own environment (built on first use under ``$VOXY_DATA_DIR/envs``). Tests inject a fake.
- ``chunker(text) -> [[chunk, ...], ...]``: default ``split_text`` at the backend's
  ``max_chars``.

>>> import numpy as np
>>> fake = lambda text, **kw: (np.full(800, 0.1, dtype=np.float32), 8000)
>>> model = LocalCloneSpeechModel("f5tts", generate=fake)
>>> voice = reference_profile("ref.wav", "Hello there.", backend="f5tts")
>>> speech = model.synthesize("One. Two.\\n\\nThree.", voice)
>>> speech.format, speech.sample_rate, speech.backend
('wav', 8000, 'f5tts')
"""

import os
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from voxy.base import Speech, SpeechModel, VoiceProfile, _resolve_text_input
from voxy.envs import EnvSpec

# VOXY_CACHE_DIR_ENVVAR is re-exported for compatibility (it moved to voxy.stores);
# remove it after the next release.
from voxy.stores import VOXY_CACHE_DIR_ENVVAR, voxy_cache_dir  # noqa: F401
from voxy.textsplit import split_text
from voxy.wavutil import read_wav, silence, trim_silence, write_wav
from voxy.worker import Worker, env_worker

DFLT_GAP_MS = 250
DFLT_PARAGRAPH_GAP_MS = 700
REFERENCE_SPEAKER_ID = 0
DFLT_REFERENCE_SAMPLE_RATE = 24000
DFLT_DESIGN_SEEDS = (0, 1, 2)
DFLT_DESIGN_PREVIEW_TEXT = (
    "The morning light crossed the water, and for a moment nothing else moved."
)
DESIGN_CLIP_NAME = "design.wav"


@dataclass(frozen=True)
class LocalBackend:
    """What voxy knows about one local model (a cloner, or one with stock voices).

    Args:
        name: Registry name (also the adapter's name, ``workers/{name}_adapter.py``).
        env: The environment it runs in.
        init: Default keyword arguments of the adapter's ``load`` (model variant,
            checkpoint, device); override per model with ``init=`` or ``**init``.
        params: Documented synthesis parameters and their defaults (pass any of
            them to ``synthesize``; the diagnosis grid sweeps them).
        max_chars: Chunk size for long text.
        licence: Code and weights licences (flag non-commercial ones).
        notes: One line on strengths and caveats.
        clones: True for a model whose voices are reference clips; False for one
            with stock voices (kokoro).
    """

    name: str
    env: EnvSpec
    init: Mapping = field(default_factory=dict)
    params: Mapping = field(default_factory=dict)
    max_chars: int = 300
    licence: str = ""
    notes: str = ""
    clones: bool = True


#: The old name of ``LocalBackend``; kept for compatibility, remove after the next release.
LocalCloneBackend = LocalBackend

#: Every local model, by name; private: read it through ``local_backends()``, which
#: registers the built-in ones that live in their own modules first.
_LOCAL_BACKENDS: dict[str, LocalBackend] = {}
#: Modules that register a built-in local backend when imported.
BUILTIN_BACKEND_MODULES = ("voxy.kokoro_model",)


def register_local_backend(
    backend: LocalBackend, *, replace: bool = True
) -> LocalBackend:
    """Add a local backend description (``replace=False``: keep one already there,
    as built-in modules do, so a user's own registration under that name wins)."""
    if replace or backend.name not in _LOCAL_BACKENDS:
        _LOCAL_BACKENDS[backend.name] = backend
    return backend


#: The old name of ``register_local_backend``; remove after the next release.
register_local_clone_backend = register_local_backend


def local_backends() -> dict[str, LocalBackend]:
    """Every local backend (cloners and stock-voice models), by name."""
    import importlib

    for module in BUILTIN_BACKEND_MODULES:
        importlib.import_module(module)
    return _LOCAL_BACKENDS


class _Cloners(Mapping):
    """``LOCAL_CLONE_BACKENDS``: the local backends whose voices are reference clips."""

    def _items(self) -> dict[str, LocalBackend]:
        return {n: b for n, b in local_backends().items() if b.clones}

    def __getitem__(self, name: str) -> LocalBackend:
        return self._items()[name]

    def __iter__(self):
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def __repr__(self) -> str:
        return repr(self._items())


LOCAL_CLONE_BACKENDS: Mapping[str, LocalBackend] = _Cloners()


register_local_backend(
    LocalBackend(
        "f5tts",
        EnvSpec("f5tts", ("f5-tts==1.1.22", "soundfile")),
        init={"model": "F5TTS_v1_Base"},
        params={
            "nfe_step": 32,
            "cfg_strength": 2.0,
            "sway_sampling_coef": -1.0,
            "speed": 1.0,
            "cross_fade_duration": 0.15,
            "seed": None,
        },
        max_chars=250,
        licence="code MIT; weights CC-BY-NC-4.0 (non-commercial)",
        notes="Flow matching; strong similarity; needs an accurate ref_text.",
    )
)
register_local_backend(
    LocalBackend(
        "chatterbox",
        EnvSpec(
            "chatterbox",
            # setuptools<81: the watermarker still imports pkg_resources
            ("chatterbox-tts==0.1.7", "soundfile", "setuptools<81"),
        ),
        init={"variant": "original"},
        params={
            "exaggeration": 0.5,
            "cfg_weight": 0.5,
            "temperature": 0.8,
            "repetition_penalty": 1.2,
            "min_p": 0.05,
            "top_p": 1.0,
            "language": "en",
            "seed": None,
        },
        max_chars=300,
        licence="code and weights MIT (outputs carry a Perth watermark)",
        notes=(
            "Natural prosody; 'exaggeration' sets expressiveness; variant='turbo' is faster;"
            " variant='multilingual' speaks 23 languages (params language='fr', ...)."
        ),
    )
)
register_local_backend(
    LocalBackend(
        "xtts",
        EnvSpec(
            "xtts",
            (
                "coqui-tts==0.27.5",
                "transformers<4.58",
                "torch",
                "torchaudio",
                "torchcodec",
                "soundfile",
            ),
            env_vars={"TTS_HOME": "{models}"},
        ),
        init={},
        params={
            "temperature": 0.75,
            "length_penalty": 1.0,
            "repetition_penalty": 5.0,
            "top_k": 50,
            "top_p": 0.85,
            "speed": 1.0,
            "language": "en",
            "seed": None,
        },
        max_chars=240,
        licence="code MPL-2.0; weights Coqui Public Model Licence (non-commercial)",
        notes="Mature fine-tuning recipe; several reference clips can be given at once.",
    )
)


register_local_backend(
    LocalBackend(
        "voxcpm",
        EnvSpec("voxcpm", ("voxcpm==2.0.3", "soundfile")),
        init={"model_id": "openbmb/VoxCPM2"},
        params={
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "prompt_mode": "continuation",
            "retry_badcase": True,
            "seed": None,
        },
        max_chars=220,
        licence="code and weights Apache-2.0",
        notes="Best similarity among permissive models with a CPU path; 48 kHz; "
        "distorts past ~300 characters, so chunks stay short.",
    )
)
register_local_backend(
    LocalBackend(
        "qwen3tts",
        EnvSpec("qwen3tts", ("qwen-tts==0.1.1", "soundfile")),
        init={"model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "dtype": "float32"},
        params={
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.05,
            "non_streaming_mode": True,
            "language": "English",
            "seed": None,
        },
        max_chars=300,
        licence="code and weights Apache-2.0",
        notes="Most stable permissive cloner (lowest word errors); "
        "model_id ...-0.6B-Base for speed.",
    )
)

#: The backends as voxy ships them, whatever is registered under their names later.
_SHIPPED_BACKENDS: dict[str, LocalBackend] = {
    name: replace(backend, init=dict(backend.init))
    for name, backend in _LOCAL_BACKENDS.items()
}


def _loader_settings(init: Mapping) -> dict:
    """The loader's arguments that reach the audio: all but the device."""
    return {k: v for k, v in init.items() if k != "device"}



def reference_profile(
    ref_audio: str | os.PathLike | list,
    ref_text: str,
    *,
    backend: str = "f5tts",
    sample_rate: int = DFLT_REFERENCE_SAMPLE_RATE,
    **metadata,
) -> VoiceProfile:
    """A voice for local backends: a reference clip (or clips) and what it says.

    >>> reference_profile("ref.wav", "Hi.", backend="xtts").segment
    {'ref_audio': 'ref.wav', 'ref_text': 'Hi.'}
    """
    audio = (
        [str(a) for a in ref_audio] if isinstance(ref_audio, list) else str(ref_audio)
    )
    return VoiceProfile(
        {"ref_audio": audio, "ref_text": ref_text},
        REFERENCE_SPEAKER_ID,
        backend,
        sample_rate,
        metadata or None,
    )


def _reference(voice) -> dict:
    """``{"ref_audio", "ref_text"}`` from a profile or a plain mapping."""
    segment = getattr(voice, "segment", voice)
    if not isinstance(segment, Mapping) or "ref_audio" not in segment:
        raise ValueError(
            "A local cloning backend needs a reference voice: "
            "reference_profile(ref_audio, ref_text) or model.clone_voice(...)"
        )
    return {"ref_audio": segment["ref_audio"], "ref_text": segment.get("ref_text", "")}


class WorkerGenerate:
    """The default ``generate``: the backend's adapter in its own environment.

    Builds the environment on first call (``auto_setup``), starts one worker,
    keeps it (and the weights) alive until ``close()``.
    """

    def __init__(
        self,
        backend: LocalBackend,
        *,
        init: Mapping | None = None,
        threads: int | None = None,
        rootdir: str | os.PathLike | None = None,
        env_vars: Mapping[str, str] | None = None,
        auto_setup: bool = True,
    ):
        self.backend = backend
        self.init = {**backend.init, **(init or {})}
        self.threads, self.rootdir = threads, rootdir
        self.env_vars = dict(env_vars or {})
        self.auto_setup = auto_setup
        self._worker = None
        self._lock = threading.Lock()  # one worker even when called from threads

    def _make_worker(self) -> Worker:
        return env_worker(
            self.backend.env,
            self.backend.name,
            init=self.init,
            threads=self.threads,
            rootdir=self.rootdir,
            env_vars=self.env_vars,
            auto_setup=self.auto_setup,
        )

    def _run(self, op: str, **request):
        """One worker operation that writes a WAV: ``(samples, sample_rate)``."""
        worker = self._get_worker()
        scratch = voxy_cache_dir("tmp")
        scratch.mkdir(parents=True, exist_ok=True)
        out_path = scratch / f"{self.backend.name}-{uuid.uuid4().hex}.wav"
        try:
            worker.call(op, out_path=str(out_path), **request)
            return read_wav(out_path)
        finally:
            out_path.unlink(missing_ok=True)

    def __call__(self, text: str, **request):
        """The adapter's ``synthesize``: ``(samples, sample_rate)``."""
        return self._run("synthesize", text=text, **request)

    def design(self, text: str, *, instruct: str, **params):
        """The adapter's ``design`` operation (backends that can design voices)."""
        return self._run("design", text=text, instruct=instruct, **params)

    def _get_worker(self) -> Worker:
        """The worker, made (and its environment built) once, on first use.

        The lock is held while the environment builds (minutes, the first time), so
        a ``close()`` from another thread waits rather than leave a half-built worker.
        """
        with self._lock:
            if self._worker is None:
                self._worker = self._make_worker()
            return self._worker

    def close(self) -> None:
        """Stop the worker and free its memory."""
        with self._lock:
            worker, self._worker = self._worker, None
        if worker is not None:
            worker.close()


class LocalSpeechModel(SpeechModel):
    """A model running on this machine, in its own environment, as a voxy backend.

    Speaks text of any length: chunks it, calls ``generate`` per chunk, trims and
    joins the pieces. Subclasses say what a voice is with ``_voice_request``.

    Args:
        backend: A ``LocalBackend``, or the name of a registered local backend
            (subclasses fix it).
        generate: The model call (see the module docstring); default: worker.
        chunker: ``text -> [[chunk, ...], ...]``; default ``split_text``.
        text_prep: ``text -> text`` applied before chunking (e.g.
            ``lambda t: prepare_speech_text(t, ...).speech``, see ``voxy.speechtext``).
        gap_ms: Pause between chunks of a paragraph.
        paragraph_gap_ms: Pause between paragraphs.
        trim: Trim each chunk's leading and trailing silence before joining.
        threads: Threads of the worker's model (default ``$VOXY_NUM_THREADS`` or 8).
        rootdir: Data root for environments and weights (default ``$VOXY_DATA_DIR``).
        auto_setup: Build the environment on first use (else raise if missing).
        env_vars: Extra environment variables for the worker.
        init: Keyword arguments of the model's loader (e.g. ``variant='turbo'``).
    """

    backend_name: str = ""

    # For a subclass that skips ``__init__``.
    backend: LocalBackend | None = None
    init: Mapping = {}
    chunker = _dflt_chunker = text_prep = None
    gap_ms, paragraph_gap_ms, trim = DFLT_GAP_MS, DFLT_PARAGRAPH_GAP_MS, True

    def __init__(
        self,
        backend: LocalBackend | str | None = None,
        *,
        generate: Callable | None = None,
        chunker: Callable | None = None,
        text_prep: Callable[[str], str] | None = None,
        gap_ms: float = DFLT_GAP_MS,
        paragraph_gap_ms: float = DFLT_PARAGRAPH_GAP_MS,
        trim: bool = True,
        threads: int | None = None,
        rootdir: str | os.PathLike | None = None,
        auto_setup: bool = True,
        env_vars: Mapping[str, str] | None = None,
        device: str = "cpu",
        init: Mapping | None = None,
        **init_kwargs,
    ):
        super().__init__(device=device)
        backend = backend or self.backend_name
        self.backend = (
            local_backends()[backend] if isinstance(backend, str) else backend
        )
        self.name = self.backend.name
        self.init = {**(init or {}), **init_kwargs}
        if device != "cpu":
            self.init.setdefault("device", device)
        self._generate = generate or WorkerGenerate(
            self.backend,
            init=self.init,
            threads=threads,
            rootdir=rootdir,
            env_vars=env_vars,
            auto_setup=auto_setup,
        )
        self._dflt_chunker = partial(split_text, max_chars=self.backend.max_chars)
        self.chunker = chunker or self._dflt_chunker
        self.text_prep = text_prep
        self.gap_ms, self.paragraph_gap_ms, self.trim = gap_ms, paragraph_gap_ms, trim

    @property
    def default_cache_settings(self) -> dict:
        """The usual pauses, and what voxy ships for this backend: one of your own, or a
        shipped one that was changed, has all its settings in the key."""
        settings = {
            "gap_ms": DFLT_GAP_MS,
            "paragraph_gap_ms": DFLT_PARAGRAPH_GAP_MS,
            "trim": True,
        }
        if shipped := _SHIPPED_BACKENDS.get(self.name):
            settings["init"] = _loader_settings(shipped.init)
            settings["max_chars"] = shipped.max_chars
            settings["requirements"] = list(shipped.env.requirements)
        return settings

    def cache_settings(self, text, **synth_kwargs) -> dict:
        """The loader's arguments, the packages its environment asks for, the pauses, the
        trimming and the size of the chunks; for a ``text_prep`` or ``chunker``, the chunks
        they make of ``text``.

        Not the ``generate`` function, ``env_vars``, nor an environment of your own: use
        another cache for another one. The chunks are made at each lookup, and left out
        for a text that can be read only once.
        """
        settings = {
            "gap_ms": self.gap_ms,
            "paragraph_gap_ms": self.paragraph_gap_ms,
            "trim": self.trim,
        }
        if isinstance(self.backend, LocalBackend):
            settings["init"] = _loader_settings({**self.backend.init, **self.init})
            settings["max_chars"] = self.backend.max_chars
            settings["requirements"] = list(self.backend.env.requirements)
        own_chunks = self.text_prep or self.chunker is not self._dflt_chunker
        if own_chunks and isinstance(text, (str, bytes)):
            text = _resolve_text_input(text)
            spoken = self.text_prep(text) if self.text_prep else text
            settings["chunks"] = [list(paragraph) for paragraph in self.chunker(spoken)]
        return settings

    def _voice_request(self, voice) -> tuple[dict, str]:
        """``(generate's voice keywords, the voice's label in Speech)`` for ``voice``."""
        raise NotImplementedError

    def synthesize(self, text, voice=None, **params) -> Speech:
        """Speak ``text`` (any length) in ``voice``.

        ``params`` go to the model (see ``self.backend.params`` for the knobs); they
        can't override the voice's own keywords (e.g. a cloner's ``ref_audio``).
        """
        text = _resolve_text_input(text)
        if self.text_prep is not None:
            text = self.text_prep(text)
        request, label = self._voice_request(voice)
        if clash := sorted(request.keys() & params.keys()):
            raise TypeError(f"{clash} come from the voice, not from params")
        request = {**request, **params}
        pieces, sample_rate = [], None
        for paragraph in self.chunker(text):
            for c, chunk in enumerate(paragraph):
                samples, sr = self._generate(chunk, **request)
                samples = np.asarray(samples, dtype=np.float32).reshape(-1)
                if self.trim:
                    samples = trim_silence(samples, sr)
                sample_rate = sample_rate or sr
                if pieces:
                    gap = self.gap_ms if c else self.paragraph_gap_ms
                    pieces.append(silence(gap, sample_rate))
                pieces.append(samples)
        if sample_rate is None:
            raise ValueError("Nothing to say: the text is empty")
        return Speech(
            write_wav(np.concatenate(pieces), sample_rate),
            format="wav",
            backend=self.name,
            voice=label,
            sample_rate=sample_rate,
            text=text,
        )

    def close(self) -> None:
        """Free the model's memory (the next call reloads it)."""
        close = getattr(self._generate, "close", None)
        if close:
            close()


class LocalCloneSpeechModel(LocalSpeechModel):
    """A local voice-cloning model: its voices are reference clips (``clone_voice``)."""

    def _voice_request(self, voice) -> tuple[dict, str]:
        reference = _reference(voice)
        return reference, str(reference["ref_audio"])

    def clone_voice(
        self,
        audio_input,
        transcript: str | None = None,
        speaker_id: int = REFERENCE_SPEAKER_ID,
        **metadata,
    ) -> VoiceProfile:
        """A reference voice from a clip (path, or WAV bytes) and its transcript.

        Without ``transcript`` the clip is transcribed locally (``voxy.refprep``).
        """
        if isinstance(audio_input, bytes):
            folder = voxy_cache_dir("references")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"ref-{uuid.uuid4().hex}.wav"
            path.write_bytes(audio_input)
            audio_input = path
        if transcript is None:
            from voxy.refprep import transcribe_text

            transcript = transcribe_text(audio_input)
        return reference_profile(audio_input, transcript, backend=self.name, **metadata)


class F5TTSSpeechModel(LocalCloneSpeechModel):
    """F5-TTS: flow-matching zero-shot cloning (``params``: nfe_step, cfg_strength, speed...)."""

    backend_name = "f5tts"


class ChatterboxSpeechModel(LocalCloneSpeechModel):
    """Chatterbox: expressive zero-shot cloning (``variant='original'|'turbo'``)."""

    backend_name = "chatterbox"


class VoxCPMSpeechModel(LocalCloneSpeechModel):
    """VoxCPM2: high-similarity cloning (``params``: cfg_value, inference_timesteps, prompt_mode)."""

    backend_name = "voxcpm"


@dataclass
class DesignPreview:
    """One candidate voice from ``design_voice_previews``: listen, then pick."""

    seed: int
    audio: bytes  # WAV of ``text`` spoken in the candidate voice
    text: str
    sample_rate: int
    description: str

    def save(self, path) -> str:
        """Write the clip to ``path`` (to audition it)."""
        return Speech(self.audio, format="wav").save(str(path))


class Qwen3TTSSpeechModel(LocalCloneSpeechModel):
    """Qwen3-TTS: stable cloning (``init``: model_id 1.7B or 0.6B) and local voice design.

    Designing follows Qwen's design-then-clone recipe: ``design_voice_previews``
    speaks a sample text in voices made from a description (one per seed, no real
    person involved); ``design_voice`` keeps the chosen sample as a reference
    profile, so long texts render through Base cloning with one stable voice.

    Args (beyond ``LocalCloneSpeechModel``):
        design: ``(text, *, instruct, **params) -> (samples, sample_rate)``, the
            VoiceDesign model call. Default: the worker's ``design`` operation.
    """

    backend_name = "qwen3tts"

    def __init__(self, *args, design: Callable | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._design = design or getattr(self._generate, "design", None)

    def design_voice_previews(
        self,
        description: str,
        *,
        text: str = DFLT_DESIGN_PREVIEW_TEXT,
        seeds: Sequence[int] = DFLT_DESIGN_SEEDS,
        language: str = "English",
        **params,
    ) -> list[DesignPreview]:
        """Candidate voices for ``description``, each speaking ``text`` (one per seed)."""
        if self._design is None:
            raise NotImplementedError("This Qwen3TTS model has no design function")
        previews = []
        for seed in seeds:
            samples, sr = self._design(
                text, instruct=description, seed=seed, language=language, **params
            )
            audio = write_wav(np.asarray(samples, dtype=np.float32).reshape(-1), sr)
            previews.append(DesignPreview(seed, audio, text, sr, description))
        return previews

    def design_voice(
        self,
        description: str,
        *,
        name: str,
        preview: DesignPreview | None = None,
        rootdir: str | os.PathLike | None = None,
        **preview_kwargs,
    ) -> VoiceProfile:
        """A reference profile from the chosen ``preview`` (default: the first generated).

        The clip is kept at ``samples/{name}/design.wav`` under the data root, and
        the profile points at it, so the voice survives like a cloned one.
        """
        from voxy import stores

        if preview is None:
            preview = self.design_voice_previews(description, **preview_kwargs)[0]
        elif preview_kwargs:
            raise TypeError(
                "pass preview options to design_voice_previews, not with a chosen preview"
            )
        stores.audio_store(stores.SAMPLES_KIND, name, rootdir=rootdir)[
            DESIGN_CLIP_NAME
        ] = preview.audio
        path = (
            stores.kind_dir(stores.SAMPLES_KIND, name, rootdir=rootdir)
            / DESIGN_CLIP_NAME
        )
        return reference_profile(
            path,
            preview.text,
            backend=self.name,
            sample_rate=preview.sample_rate,
            designed_from=description,
            seed=preview.seed,
        )


class XTTSSpeechModel(LocalCloneSpeechModel):
    """XTTS-v2 through coqui-tts (weights under the non-commercial Coqui licence).

    The weights' licence must be accepted once: ``accept_licence=True`` or
    ``$VOXY_ACCEPT_COQUI_CPML=1`` (else loading would stop to ask on a terminal).
    """

    backend_name = "xtts"
    LICENCE_ENVVAR = "VOXY_ACCEPT_COQUI_CPML"

    def __init__(self, *args, accept_licence: bool | None = None, **kwargs):
        if accept_licence is None:
            accept_licence = os.environ.get(self.LICENCE_ENVVAR) == "1"
        env_vars = dict(kwargs.pop("env_vars", None) or {})
        if accept_licence:
            env_vars["COQUI_TOS_AGREED"] = "1"
        super().__init__(*args, env_vars=env_vars, **kwargs)
        self.accept_licence = accept_licence

    def synthesize(self, text, voice=None, **params) -> Speech:
        """As ``LocalCloneSpeechModel.synthesize``, once the licence is accepted."""
        if not self.accept_licence and not self.init.get("model_path"):
            raise PermissionError(
                "XTTS-v2 weights are under the Coqui Public Model Licence "
                "(non-commercial, https://coqui.ai/cpml). Accept it with "
                f"accept_licence=True or {self.LICENCE_ENVVAR}=1."
            )
        return super().synthesize(text, voice, **params)
