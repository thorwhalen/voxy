"""
A persistent voice library: clone a voice once, then use it by name.

A voice record (one per person, in ``voxy.stores.voices_store``) holds what voxy
knows about a voice, plus one saved profile per backend:

    {"name": "ada", "aliases": [...], "consent": "...",
     "profiles": {"elevenlabs": {"segment": "<voice_id>", "model_type": "elevenlabs", ...}}}

Only profiles whose ``segment`` is plain data (an id, as for ElevenLabs) can be
saved; a local model's in-memory segment (CSM) cannot.

>>> import tempfile
>>> from voxy.base import VoiceProfile
>>> voices = voices_store(rootdir=tempfile.mkdtemp())
>>> _ = save_voice("ada", VoiceProfile("v1", 999, "elevenlabs", 24000), voices=voices,
...                aliases=["Ada"])
>>> load_voice("ada", voices=voices).segment
'v1'
>>> voices["ada"]["aliases"]
['Ada']
"""

import io
import json
from collections.abc import Mapping, MutableMapping
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from voxy import stores
from voxy.base import SpeechModel, VoiceProfile, create_speech_model
from voxy.stores import AUDIO_EXTS, voices_store

RESERVED_RECORD_FIELDS = frozenset({"name", "profiles"})

DFLT_LIBRARY_MODEL_TYPE = "elevenlabs"


def profile_to_dict(profile: VoiceProfile) -> dict:
    """A JSON-ready dict of ``profile``; refuses segments that aren't plain data."""
    record = asdict(profile)
    try:
        json.dumps(record)
    except TypeError as e:
        raise TypeError(
            f"A {profile.model_type!r} profile holds an in-memory segment and can't "
            "be saved to the voice library; only id-based (remote) profiles can."
        ) from e
    return record


def save_voice(
    name: str,
    profile: VoiceProfile,
    *,
    voices: MutableMapping | None = None,
    **record_fields: Any,
) -> dict:
    """Save ``profile`` under ``name`` (merged into any existing record) and return the record.

    ``record_fields`` (e.g. ``aliases=``, ``description=``, ``consent=``) are set on
    the record itself. Aliases must not already name another voice.
    """
    reserved = RESERVED_RECORD_FIELDS & set(record_fields)
    if reserved:
        raise ValueError(f"Record fields {sorted(reserved)} are managed by voxy")
    voices = stores.voices_store() if voices is None else voices
    _check_aliases_free(name, record_fields.get("aliases"), voices)
    record = dict(voices[name]) if name in voices else {"name": name}
    record.update(record_fields)
    entry = profile_to_dict(profile)
    entry["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record["profiles"] = {**record.get("profiles", {}), profile.model_type: entry}
    voices[name] = record
    return record


def add_character(
    name: str,
    *,
    voice: str,
    backend: str,
    direction: str | None = None,
    model: str | None = None,
    options: Mapping[str, Any] | None = None,
    voices: MutableMapping | None = None,
    **record_fields: Any,
) -> dict:
    """Save a character: a backend's stock ``voice`` plus the acting ``direction`` that
    makes it someone, so ``text_to_speech(text, voice=name)`` applies both.

    For an instruction model (OpenAI's ``gpt-4o-mini-tts``, Seed Speech) the direction
    is most of the character: accent, era, temperament. It is the call's standing
    ``instruction`` (a call's own ``instruction=`` replaces it); ``model`` is the
    backend's model id to speak with and ``options`` any other synthesis options, both
    under the call's own. Name a model that takes an instruction (on aix,
    ``gpt-4o-mini-tts``): on one that takes none the direction is dropped, with a
    warning, and it is not sent at all with ``directions="keep"`` or ``"strip"``. Saved
    as the record's ``backend`` profile, like any voice, so aliases and the other
    record fields work as for :func:`save_voice`; a name already used by a voice that
    is not a character is refused.

    >>> import tempfile
    >>> voices = voices_store(rootdir=tempfile.mkdtemp())
    >>> _ = add_character("sarah-bernhardt", voice="shimmer", backend="aix",
    ...     direction="Light French accent, theatrical, Paris 1882.",
    ...     model="gpt-4o-mini-tts", voices=voices)
    >>> p = load_voice("sarah-bernhardt", model_type="aix", voices=voices)
    >>> p.segment, p.metadata["direction"][:19], p.metadata["options"]
    ('shimmer', 'Light French accent', {'model_id': 'gpt-4o-mini-tts'})
    """
    from voxy.base import canonical_backend, speech_model_factories

    stores.check_voice_name(name)
    backend = canonical_backend(backend)
    if backend not in speech_model_factories:
        raise ValueError(
            f"Unknown backend {backend!r} (registered: {', '.join(sorted(speech_model_factories))})"
        )
    voices = stores.voices_store() if voices is None else voices
    existing = find_voice(name, voices=voices)
    if existing is not None and voices[existing].get("kind") != "character":
        raise ValueError(
            f"{existing!r} is already a voice in the library (not a character); "
            "pick another name"
        )
    settings = {**dict(options or {}), **({"model_id": model} if model else {})}
    metadata = {"character": True, "direction": direction, "options": settings}
    # A stock voice of a service has no sample rate of its own: 0 means unknown.
    profile = VoiceProfile(voice, 0, backend, 0, metadata=metadata)
    record_fields.setdefault("kind", "character")
    return save_voice(name, profile, voices=voices, **record_fields)


def find_voice(name: str, *, voices: Mapping | None = None) -> str | None:
    """The library key of the voice called ``name`` (case-insensitive, aliases too).

    >>> lib = {"ada": {"aliases": ["Ada", "Addie"]}, "grace": {"aliases": ["Gracie"]}}
    >>> find_voice("addie", voices=lib), find_voice("Grace", voices=lib), find_voice("x", voices=lib)
    ('ada', 'grace', None)
    """
    voices = stores.voices_store() if voices is None else voices
    if not isinstance(name, str):
        return None
    keys = list(voices)  # the stored spelling, even on case-insensitive disks
    wanted = name.casefold()
    for match in (lambda k: k == name, lambda k: k.casefold() == wanted):
        if found := next((k for k in keys if match(k)), None):
            return found
    for key in keys:
        if any(
            isinstance(a, str) and a.casefold() == wanted
            for a in voices[key].get("aliases", [])
        ):
            return key
    return None


def _check_aliases_free(name: str, aliases, voices: Mapping) -> None:
    """Refuse aliases that already name, or alias, another voice."""
    for alias in aliases or []:
        owner = find_voice(alias, voices=voices)
        if owner is not None and owner.casefold() != name.casefold():
            raise ValueError(f"Alias {alias!r} already refers to voice {owner!r}")


def profile_from_record(
    record: Mapping, model_type: str | None = None, *, prefer: str | None = None
) -> VoiceProfile:
    """The record's saved ``model_type`` profile.

    With ``model_type=None``: the ``prefer`` profile if the record has one, else
    the record's ``default_backend``, else its first.
    """
    profiles = record.get("profiles", {})
    if not profiles:
        raise KeyError(f"Voice {record.get('name')!r} has no saved profiles")
    if model_type is None:
        model_type = next(
            (b for b in (prefer, record.get("default_backend")) if b in profiles),
            next(iter(profiles)),
        )
    if model_type not in profiles:
        raise KeyError(
            f"Voice {record.get('name')!r} has no {model_type!r} profile "
            f"(has: {', '.join(profiles)})"
        )
    fields = {
        k: v
        for k, v in profiles[model_type].items()
        if k in VoiceProfile.__annotations__
    }
    try:
        return VoiceProfile(**fields)
    except TypeError as e:  # missing fields: name the voice instead of a bare TypeError
        raise ValueError(
            f"Voice {record.get('name')!r}: its {model_type!r} profile is incomplete ({e})"
        ) from None


def load_voice(
    name: str,
    *,
    model_type: str | None = DFLT_LIBRARY_MODEL_TYPE,
    voices: Mapping | None = None,
) -> VoiceProfile:
    """The saved ``model_type`` profile of the voice called ``name`` (or an alias).

    ``model_type=None`` takes the voice's first saved profile.
    """
    voices = stores.voices_store() if voices is None else voices
    key = find_voice(name, voices=voices)
    if key is None:
        raise KeyError(f"No voice named {name!r} (have: {', '.join(voices)})")
    return profile_from_record(voices[key], model_type)


def _refuse_existing(name, voices, backend: str, overwrite: bool) -> None:
    """Refuse to replace a saved ``backend`` profile of ``name`` unless asked to."""
    if overwrite:
        return
    voices = stores.voices_store() if voices is None else voices
    key = find_voice(name, voices=voices)
    if key is not None and backend in voices[key].get("profiles", {}):
        raise ValueError(
            f"Voice {key!r} already has a {backend!r} profile; pass overwrite=True "
            "to replace it"
        )


def _is_sample_key(key: str) -> bool:
    """Top-level audio files only (no notes, no subfolders).

    >>> [k for k in ["a.wav", "b.MP3", "notes.txt", "sub/c.wav"] if _is_sample_key(k)]
    ['a.wav', 'b.MP3']
    """
    k = key.replace("\\", "/")
    return "/" not in k and k.lower().endswith(AUDIO_EXTS)


def _named_file(key: str, content: bytes) -> io.BytesIO:
    f = io.BytesIO(content)
    f.name = key.replace("\\", "/").rsplit("/", 1)[-1]
    return f


def clone_from_samples(
    name: str,
    *,
    model: SpeechModel | None = None,
    model_type: str = DFLT_LIBRARY_MODEL_TYPE,
    samples: Mapping[str, bytes] | None = None,
    voices: MutableMapping | None = None,
    record_fields: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    display_name: str | None = None,
    **clone_kwargs: Any,
) -> VoiceProfile:
    """Clone the voice ``name`` from its stored samples and save the profile.

    Args:
        name: Voice name: the key in the samples and voices stores.
        model: A speech model; defaults to ``create_speech_model(model_type)``.
        model_type: Backend used when ``model`` is not given.
        samples: ``filename -> bytes``; defaults to ``samples_store(name)``. Only
            its top-level audio files are uploaded.
        voices: Voice records store; defaults to ``voices_store()``.
        record_fields: Extra fields for the voice record (aliases, consent...).
        overwrite: Replace an existing profile of this backend for ``name``
            (otherwise refused before anything is uploaded).
        display_name: The voice's name in the backend (default ``name``).
        **clone_kwargs: Passed to ``model.clone_voice`` (e.g. ``labels=``,
            ``remove_background_noise=``).
    """
    _refuse_existing(
        name, voices, model_type if model is None else model.name, overwrite
    )
    samples = stores.samples_store(name) if samples is None else samples
    keys = sorted(k for k in samples if _is_sample_key(k))
    if not keys:
        raise ValueError(f"No audio samples stored for voice {name!r}")
    files = [_named_file(k, samples[k]) for k in keys]
    model = model or create_speech_model(model_type)
    profile = model.clone_voice(files, name=display_name or name, **clone_kwargs)
    save_voice(name, profile, voices=voices, **dict(record_fields or {}))
    return profile


def design_from_description(
    name: str,
    description: str,
    *,
    preview=None,
    model: SpeechModel | None = None,
    model_type: str = DFLT_LIBRARY_MODEL_TYPE,
    voices: MutableMapping | None = None,
    record_fields: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    **design_kwargs: Any,
) -> VoiceProfile:
    """Design a new voice from a text ``description`` and save it as ``name``.

    Args:
        name: Library name for the voice.
        description: What it sounds like (age, accent, tone, pace, character).
        preview: The chosen preview (or its id) from the model's
            ``design_voice_previews``; if omitted, the first generated one.
        model: A speech model that can design voices (default: ``model_type``'s).
        record_fields: Extra fields for the voice record (aliases...).
        overwrite: Replace an existing profile of this backend for ``name``
            (otherwise refused before any paid call).
        **design_kwargs: Passed to ``model.design_voice`` (``labels=``, ``seed=``...).
    """
    stores.check_voice_name(name)
    _refuse_existing(
        name, voices, model_type if model is None else model.name, overwrite
    )
    model = model or create_speech_model(model_type)
    design_kwargs.setdefault("name", name)
    profile = model.design_voice(description, preview=preview, **design_kwargs)
    fields = {"description": description, **dict(record_fields or {})}
    save_voice(name, profile, voices=voices, **fields)
    return profile
