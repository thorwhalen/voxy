"""
A content-addressed cache of synthesized speech, so re-rendering unchanged text is free.

The key covers what the caller asked for: the backend, its model settings (each model class
says which, in :meth:`voxy.base.SpeechModel.cache_settings`), the voice, the text and the
synthesis options. It does not cover what a service decides later (the model behind a name
or a quality, a default in its own configuration): use another cache when that changes. A
store is any ``MutableMapping`` from key to
:class:`~voxy.base.Speech`; :class:`SpeechCache` is the default, a folder of audio files
with a small JSON record each.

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
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, fields, replace
from pathlib import Path
from uuid import uuid4
from collections.abc import Callable, Iterator, MutableMapping

from voxy.base import Speech

SPEECH_CACHE_ENVVAR = "VOXY_SPEECH_CACHE_DIR"
#: Bump when the meaning of a key changes, so old entries stop matching.
KEY_VERSION = 1
_MODEL_ATTRS = ("model_id", "model", "quality")


def default_speech_cache_dir() -> Path:
    """``$VOXY_SPEECH_CACHE_DIR``, else ``$XDG_CACHE_HOME/voxy/speech``, else ``~/.cache/voxy/speech``."""
    if os.environ.get(SPEECH_CACHE_ENVVAR):
        return Path(os.environ[SPEECH_CACHE_ENVVAR]).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(base).expanduser() / "voxy" / "speech"


def _settings(model, text, options: dict) -> tuple[dict, dict]:
    """``model``'s settings that reach the audio: all, and those not at their default."""
    settings = getattr(model, "cache_settings", None)
    settings = dict(settings(text, **options)) if callable(settings) else {}
    dflt = getattr(model, "default_cache_settings", {})
    return settings, _not_default(settings, dflt)


def _not_default(settings: dict, dflt) -> dict:
    return {k: v for k, v in settings.items() if k not in dflt or dflt[k] != v}


def _voice_or_default(model, voice):
    if voice is None or (isinstance(voice, str) and not voice):
        return getattr(model, "dflt_voice", None) or voice
    return voice


def _voice_id(voice) -> str | None:
    voice_id = getattr(voice, "segment", None) or getattr(voice, "name", None) or voice
    return str(voice_id) if voice_id is not None else None


def speech_key(
    model, text: str, voice, options: dict, *, settings: dict | None = None
) -> str:
    """The cache key: a SHA-256 over backend, model settings, voice, text and options.

    ``settings`` are the model's settings that are not at their default. If not given, they
    are read from the ``model``, and its default voice stands for no ``voice``. For a given
    voice and no such settings, the key is the one of voxy up to 0.0.101, which left them
    out, so what was paid for before is still found.
    """
    if settings is None:
        _, settings = _settings(model, text, options)
        voice = _voice_or_default(model, voice)
    model_settings = {a: getattr(model, a, None) for a in _MODEL_ATTRS}
    payload = {
        "v": KEY_VERSION,
        "backend": getattr(model, "name", type(model).__name__),
        "model": model_settings,
        "voice": _voice_id(voice),
        "text": text,
        "options": options,
    }
    if settings:
        payload["settings"] = settings
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _get(cache: MutableMapping, key: str) -> Speech | None:
    try:  # not ``in``, which reads the recording once more
        return cache[key]
    except KeyError:
        return None


_RECORDED = frozenset(f.name for f in fields(Speech))


def _said_otherwise(speech: Speech, settings: dict) -> dict:
    """What ``speech`` says of itself that is not so in ``settings``."""
    said = {name: getattr(speech, name) for name in settings if name in _RECORDED}
    return {
        k: v for k, v in said.items() if v is not None and not _same(v, settings[k])
    }


def _same(one, other) -> bool:
    """Whether two settings are equal, in any case of the letters (``MP3`` is ``mp3``)."""
    if isinstance(one, str) and isinstance(other, str):
        return one.casefold() == other.casefold()
    return one == other


class _Request:
    """One request to a model, and where its recording is in the cache.

    Up to voxy 0.0.101 the settings were not in the key, so a recording under it may have
    been made with others. It is taken only if it does not say otherwise itself (its
    format, its sample rate, its voice); where only it can tell, it must say so. So an old
    recording of a model whose answers say otherwise than its settings is made once more:
    nothing tells it from another model's.
    """

    def __init__(self, cache: MutableMapping, model, text, voice, options: dict):
        self.cache = cache
        self.settings, self.changed = _settings(model, text, options)
        self._dflt = getattr(model, "default_cache_settings", {})
        asked_voice = _voice_or_default(model, voice)
        self._key_of = lambda settings: speech_key(
            model, text, asked_voice, options, settings=settings
        )
        self.key = self._key_of(self.changed)
        self._old_key = speech_key(model, text, voice, options, settings={})
        self._dflt_voice = _voice_id(asked_voice) if asked_voice is not voice else None
        self._class = f"{type(model).__module__}.{type(model).__qualname__}"

    @property
    def _as_answered_key(self) -> str:
        """For a recording made now that says otherwise: this is how the model answers.

        The class is in it: another one with the same name and settings may answer as asked.
        """
        return self._key_of({**self.changed, "as_answered": self._class})

    def find(self) -> Speech | None:
        speech = _get(
            self.cache, self._as_answered_key
        )  # first: it is this class's own
        if speech is not None:
            return speech
        speech = _get(self.cache, self.key)
        if speech is not None and not _said_otherwise(speech, self.settings):
            return speech
        if self._old_key == self.key:
            return None
        if not self.changed.keys() <= _RECORDED:
            return None
        speech = _get(self.cache, self._old_key)
        if speech is None or _said_otherwise(speech, self.settings):
            return None
        if any(
            not _same(getattr(speech, name), value)
            for name, value in self.changed.items()
        ):
            return None
        if self._dflt_voice is not None and speech.voice is not None:
            if str(speech.voice) != self._dflt_voice:
                return None
        return speech

    def keep(self, speech: Speech) -> None:
        """File a new recording, and lose none that is there."""
        if _said_otherwise(speech, self.settings):
            self.cache[self._as_answered_key] = speech
            return
        earlier = _get(self.cache, self.key)
        if earlier is not None:
            its = {**self.settings, **_said_otherwise(earlier, self.settings)}
            its_key = self._key_of(_not_default(its, self._dflt))
            if _get(self.cache, its_key) is None:
                self.cache[its_key] = earlier
        self.cache[self.key] = speech


class SpeechCache(MutableMapping):
    """Speech on disk: ``<key>.<format>`` audio plus ``<key>.json`` (everything else)."""

    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root).expanduser() if root else default_speech_cache_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    def _meta(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def __getitem__(self, key: str) -> Speech:
        try:
            meta = json.loads(self._meta(key).read_text())
            audio = (self.root / f"{key}.{meta['format']}").read_bytes()
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            raise KeyError(key) from None
        return Speech(audio=audio, **{k: v for k, v in meta.items() if k != "cached"})

    def __setitem__(self, key: str, speech: Speech) -> None:
        try:
            earlier = json.loads(self._meta(key).read_text())["format"]
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            earlier = speech.format
        meta = {k: v for k, v in asdict(speech).items() if k not in ("audio", "cached")}
        self._write(self.root / f"{key}.{speech.format}", speech.audio)
        # Written last: its presence means complete.
        self._write(self._meta(key), json.dumps(meta).encode())
        if not _same(earlier, speech.format):  # else one file, where case is ignored
            (self.root / f"{key}.{earlier}").unlink(missing_ok=True)

    @staticmethod
    def _write(path: Path, content: bytes) -> None:
        """Write a file so that a stop leaves the earlier one, not a part of this one."""
        new = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        try:
            new.write_bytes(content)
            os.replace(new, path)
        finally:
            new.unlink(missing_ok=True)

    def __delitem__(self, key: str) -> None:
        meta = self[key]
        (self.root / f"{key}.{meta.format}").unlink(missing_ok=True)
        self._meta(key).unlink(missing_ok=True)

    def __iter__(self) -> Iterator[str]:
        return (p.stem for p in self.root.glob("*.json"))

    def __len__(self) -> int:
        return sum(1 for _ in self)


def resolve_cache(cache) -> MutableMapping | None:
    """``None``/``False``: no cache; ``True``: the default folder; a path: that folder;
    a mapping: used as is."""
    if cache is None or cache is False:
        return None
    if cache is True:
        return SpeechCache()
    if isinstance(cache, (str, os.PathLike)):
        return SpeechCache(cache)
    return cache


class TakeRejected(RuntimeError):
    """An engine kept returning takes that failed validation (never cached)."""


#: Speaking-rate bounds (characters per second) for a take of a long text. Speech
#: runs about 12-17 chars/s; a take far slower is noise, breath or silence (seen: a
#: 177-character request answered with 29 s of breathing), far faster is a truncation.
MIN_CHARS_PER_S, MAX_CHARS_PER_S, MIN_CHECKED_CHARS = 7.0, 30.0, 60


def speaking_rate_check(
    speech: Speech,
    text: str,
    *,
    min_chars_per_s: float = MIN_CHARS_PER_S,
    max_chars_per_s: float = MAX_CHARS_PER_S,
    min_chars: int = MIN_CHECKED_CHARS,
) -> str | None:
    """A problem description if ``speech`` cannot be ``text`` spoken, else ``None``.

    Only texts of ``min_chars`` or more are judged (a short line's lead-in and
    tail dominate its duration). Needs no model: the duration comes from the audio.
    """
    if len(text) < min_chars:
        return None
    from voxy.pauses import decode_speech

    samples, rate = decode_speech(speech)
    seconds = len(samples) / rate if rate else 0.0
    cps = len(text) / seconds if seconds else float("inf")
    if cps < min_chars_per_s:
        return f"{seconds:.1f}s for {len(text)} chars ({cps:.1f}/s): too slow to be this text (noise, breath, silence?)"
    if cps > max_chars_per_s:
        return (
            f"{seconds:.1f}s for {len(text)} chars ({cps:.1f}/s): too fast (truncated?)"
        )
    return None


def validated(
    synthesize: Callable[..., Speech], validate, *, retries: int = 2
) -> Callable[..., Speech]:
    """``synthesize`` that re-asks (up to ``retries`` times) while ``validate(speech, text)``
    reports a problem, then raises :class:`TakeRejected`."""

    def synth(text, voice=None, **options) -> Speech:
        problems = []
        for _ in range(retries + 1):
            speech = synthesize(text, voice, **options)
            problem = validate(speech, text)
            if problem is None:
                return speech
            problems.append(problem)
        raise TakeRejected(
            f"{len(problems)} takes of {text[:60]!r} rejected: {problems}"
        )

    return synth


def cached_synthesizer(
    model, cache: MutableMapping, *, validate=None, retries: int = 2
) -> Callable[..., Speech]:
    """``model.synthesize``, served from ``cache`` when the same request was made before.

    A served result has ``cached=True``, so callers can tell spend from reuse.
    ``validate(speech, text) -> problem | None`` (e.g. :func:`speaking_rate_check`)
    runs on every new take before it is cached: a bad take is re-asked up to
    ``retries`` times and never stored, so a cache cannot freeze a broken take.
    """
    fresh = (
        validated(model.synthesize, validate, retries=retries)
        if validate
        else model.synthesize
    )

    def synthesize(text, voice=None, **options) -> Speech:
        request = _Request(cache, model, text, voice, options)
        speech = request.find()
        if speech is not None:
            return replace(speech, cached=True)
        speech = fresh(text, voice, **options)
        request.keep(speech)
        return speech

    return synthesize
