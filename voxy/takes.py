"""
Takes: spoken clips kept for good, so a text said once in a voice is never paid for twice.

A *segment* is one text in one voice: the text, the backend, the voice, the model and
the synthesis settings. Its key is a hash of those, so the same line ("Round 2 of 5",
"Breathe out on the swing") reached from any document resolves to the same segment
and reuses its audio. A segment holds one or more *takes* (renders of it), each with
its metadata: backend, voice, model, settings, when it was made, its duration and its
character count (what a paid backend bills). A segment can pin the take renders use;
otherwise a chooser picks one (default: the latest).

Unlike :mod:`voxy.speech_cache` (one take per request, a disposable cache under
``~/.cache``), takes are kept data: they live under the data root
(``$VOXY_DATA_DIR/takes``, default ``~/.local/share/voxy/takes``), in any
``MutableMapping`` from relative path to bytes. The layout is flat keys, so the same
keys work on S3 or any other byte store::

    {key}/segment.json             text, backend, voice, model, settings, pin (written once)
    {key}/{take_id}.json           one take's metadata (written after its audio)
    {key}/{take_id}.{format}       the take's audio

A segment's takes are the ``{take_id}.json`` files under its key: adding one writes only
new files, so two processes adding to the same segment never overwrite each other. (A
segment written by an older voxy also lists its take ids in ``segment.json``; those
count too.) The key is made from the voice and model *as the backend sees them*
(:func:`canonical_identity`): a library name and the voice id it resolves to, or no
model and the backend's default one, are the same segment. Segments kept under the key
of the arguments as given are still found.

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
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone

from voxy.base import Speech
from voxy.stores import kind_dir

TAKES_KIND = "takes"
SEGMENT_FILE = "segment.json"
#: Bump when the meaning of a key changes, so old segments stop matching.
KEY_VERSION = 1
#: Hex characters kept of the segment hash (80 bits: no collision in any real library).
KEY_HEX_CHARS = 20
#: Hex characters of the hash of a character's direction and options, in its key's voice.
CHARACTER_HEX_CHARS = 12
#: A take id: the clock to the microsecond, then a random suffix (see ``Takes.add``).
_TAKE_ID = re.compile(r"\d{8}T\d{12}-[0-9a-f]{6}")


def segment_key(
    text: str,
    *,
    backend: str,
    voice: str | None,
    model: str | None = None,
    settings: Mapping | None = None,
) -> str:
    """The segment's key: a hash of everything that reaches the audio.

    Whitespace runs in ``text`` count as one space, so reflowed text still matches.

    >>> k = segment_key("Go", backend="elevenlabs", voice="v1", model="m")
    >>> k == segment_key(" Go ", backend="elevenlabs", voice="v1", model="m"), len(k)
    (True, 20)
    >>> k == segment_key("Go", backend="elevenlabs", voice="v2", model="m")
    False
    """
    payload = {
        "v": KEY_VERSION,
        "text": " ".join(text.split()),
        "backend": backend,
        "voice": voice,
        "model": model,
        "settings": dict(settings or {}),
    }
    blob = json.dumps(payload, sort_keys=True, default=_stable, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:KEY_HEX_CHARS]


def _stable(obj):
    """``json`` fallback for key payloads: dataclasses by field, other objects by ``str``.

    An object whose ``str`` carries a memory address would key a segment on where it
    happens to live this run, so it is refused.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {"__class__": type(obj).__qualname__, **asdict(obj)}
    if isinstance(obj, (set, frozenset)):  # str() of a set depends on the hash seed
        return sorted(obj, key=str)
    text = str(obj)
    if re.search(r" at 0x[0-9a-fA-F]+>", text):
        raise TypeError(
            f"cannot key a segment on {type(obj).__name__}: its str() holds a memory address"
        )
    return text


#: The model a backend uses when none is asked for, by backend; extend for another
#: backend (data, so building a key never creates a model object).
DEFAULT_MODELS: dict[str, Callable[[], str | None]] = {
    "elevenlabs": lambda: (
        __import__("voxy.elevenlabs_model", fromlist=["x"]).DFLT_ELEVENLABS_MODEL_ID
    ),
}


def _default_model(backend: str) -> str | None:
    """The model id ``backend`` uses when none is given (None: not known)."""
    get = DEFAULT_MODELS.get(backend)
    return get() if get is not None else None


def canonical_identity(
    backend: str,
    voice: str | None,
    model: str | None,
    *,
    voices: Mapping | None = None,
) -> tuple[str, str | None, str | None]:
    """``(backend, voice, model)`` as the backend sees them, so equal audio has one key.

    The backend's registry name, the voice a library name or alias resolves to (its
    id at that backend) and the backend's default model when none is given
    (:data:`DEFAULT_MODELS`). A character (``voxy.add_character``) is its stock voice id
    plus a hash of its direction and options, so renaming or re-spelling it keeps its
    takes, and editing its direction does not serve the old ones; anything that cannot
    be resolved stays as given. The key follows the library as it is now (add an alias
    or edit a voice and a segment may be rendered again).

    >>> lib = {"ada": {"name": "ada", "profiles": {"elevenlabs": {
    ...     "segment": "v-ada", "speaker_id": 1, "model_type": "elevenlabs", "sample_rate": 24000}}}}
    >>> canonical_identity("ElevenLabs", "ada", "m1", voices=lib)
    ('elevenlabs', 'v-ada', 'm1')
    >>> canonical_identity("elevenlabs", "v-ada", "m1", voices=lib)
    ('elevenlabs', 'v-ada', 'm1')
    >>> canonical_identity("no-such-backend", "v", None, voices={})
    ('no-such-backend', 'v', None)
    """
    from voxy.base import canonical_backend
    from voxy.facade import _character_settings, resolve_voice

    try:
        backend_, resolved = resolve_voice(voice, backend=backend, voices=voices)
    except (KeyError, ValueError):  # an unknown voice or a mismatched backend: as given
        backend_, resolved = canonical_backend(backend), voice
    segment = getattr(resolved, "segment", resolved)
    voice_ = segment if isinstance(segment, str) else voice
    direction, options = _character_settings(resolved, None, {})
    if isinstance(segment, str) and (direction or options):
        # a character is its stock voice plus what it adds: its direction and options
        extra = json.dumps([direction, options], sort_keys=True, default=_stable)
        voice_ = f"{segment}#{hashlib.sha256(extra.encode()).hexdigest()[:CHARACTER_HEX_CHARS]}"
    return backend_, voice_, model if model is not None else _default_model(backend_)


def takes_store(*, rootdir: str | os.PathLike | None = None) -> MutableMapping:
    """The default byte store: ``takes/`` under the voxy data root (folders made on write)."""
    from dol import Files, mk_dirs_if_missing

    return mk_dirs_if_missing(
        Files(str(kind_dir(TAKES_KIND, rootdir=rootdir)) + os.sep)
    )


@dataclass(frozen=True)
class Take:
    """One render of a segment (metadata only; the audio is ``Takes.audio(take)``)."""

    key: str
    take_id: str
    text: str
    backend: str
    voice: str | None
    model: str | None
    settings: dict = field(default_factory=dict)
    format: str = "mp3"
    created: str = ""
    duration: float | None = None
    characters: int = 0
    sample_rate: int | None = None

    @property
    def audio_key(self) -> str:
        return f"{self.key}/{self.take_id}.{self.format}"


def latest(takes: Sequence[Take]) -> Take:
    """The most recent take (the default chooser)."""
    return max(takes, key=lambda t: (t.created, t.take_id))


def first(takes: Sequence[Take]) -> Take:
    """The oldest take."""
    return min(takes, key=lambda t: (t.created, t.take_id))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _seconds(speech: Speech) -> float | None:
    """The audio's length, or None when it can't be decoded here (no ffmpeg)."""
    try:
        from voxy.pauses import decode_speech

        samples, rate = decode_speech(speech)
        return round(len(samples) / rate, 3) if rate else None
    except Exception:  # noqa: BLE001 - a duration is a nicety, never a reason to fail
        return None


def _default_synthesize(text: str, voice, **options) -> Speech:
    from voxy.facade import text_to_speech

    return text_to_speech(text, voice, **options)


class Takes:
    """Segments and their takes over a byte store.

    Args:
        store: ``MutableMapping`` from relative path to bytes (default
            :func:`takes_store`, a folder under the data root).
        rootdir: Data root for the default store (tests pass a temporary folder).
        choose: Picks the take to use among a segment's takes when none is pinned
            (default :func:`latest`).
        clock: ``() -> datetime``, for the ``created`` stamp.
        synthesize: ``(text, voice, **options) -> Speech`` used by :meth:`speak`
            when the call gives none (default voxy's ``text_to_speech``).
        canonical: ``(backend, voice, model) -> (backend, voice, model)`` that
            the key is made from (default :func:`canonical_identity`, with
            ``voices``); ``None`` keys the arguments as given.
        voices: The voice library the default ``canonical`` resolves names in
            (default the user's).
        list_prefix: ``prefix -> keys under it``, to list one segment's takes without
            scanning the whole store (an S3 prefix listing, say). It must return every
            such key, in full: a missing one reads as no take, and is rendered again.

    A new ``segment.json`` is created only if absent: atomically in the default
    store, else through ``store.setdefault`` (atomic too if the outermost store
    overrides it with a conditional put).
    """

    def __init__(
        self,
        store: MutableMapping | None = None,
        *,
        rootdir: str | os.PathLike | None = None,
        choose: Callable[[Sequence[Take]], Take] = latest,
        clock: Callable[[], datetime] = _utc_now,
        synthesize: Callable[..., Speech] | None = None,
        canonical: Callable[..., tuple] | None = canonical_identity,
        voices: Mapping | None = None,
        list_prefix: Callable[[str], Iterable[str]] | None = None,
    ):
        self.list_prefix = list_prefix
        self.store = store if store is not None else takes_store(rootdir=rootdir)
        self._folder = (  # the default store's folder, listed directly (not scanned)
            str(kind_dir(TAKES_KIND, rootdir=rootdir)) if store is None else None
        )
        self.choose = choose
        self.clock = clock
        self.synthesize = synthesize or _default_synthesize
        self._canonical = (
            None
            if canonical is None
            else (
                (lambda b, v, m: canonical_identity(b, v, m, voices=voices))
                if canonical is canonical_identity
                else canonical
            )
        )

    def keys_for(
        self,
        text: str,
        *,
        backend: str,
        voice: str | None,
        model: str | None = None,
        settings: Mapping | None = None,
    ) -> list[str]:
        """The segment's key, then the key of the arguments as given if it differs (older segments)."""
        return self._keys(text, backend, voice, model, settings)[0]

    def _keys(self, text, backend, voice, model, settings) -> tuple[list[str], dict]:
        """:meth:`keys_for`, and the identity the first key was made from."""
        given = segment_key(
            text, backend=backend, voice=voice, model=model, settings=settings
        )
        b, v, m = backend, voice, model
        if self._canonical is not None:
            b, v, m = self._canonical(backend, voice, model)
        canon = segment_key(text, backend=b, voice=v, model=m, settings=settings)
        identity = {"backend": b, "voice": v, "model": m}
        return ([canon] if canon == given else [canon, given]), identity

    def _existing(self, keys: Sequence[str]) -> Take | None:
        """The chosen take of the first of ``keys`` that has one."""
        return next((t for k in keys if (t := self.chosen(k)) is not None), None)

    # ── reading ────────────────────────────────────────────────────────────

    key = staticmethod(segment_key)

    def __iter__(self) -> Iterator[str]:
        """Segment keys."""
        suffix = "/" + SEGMENT_FILE
        keys = (k.replace("\\", "/") for k in self.store)  # Files lists "\\" on Windows
        return (k[: -len(suffix)] for k in keys if k.endswith(suffix))

    def __contains__(self, key: str) -> bool:
        return f"{key}/{SEGMENT_FILE}" in self.store

    def segment(self, key: str) -> dict:
        """The segment record: text, backend, voice, model, settings, takes, pinned."""
        try:
            return json.loads(self.store[f"{key}/{SEGMENT_FILE}"])
        except KeyError:
            raise KeyError(f"no segment {key!r}") from None
        except ValueError as e:
            raise ValueError(
                f"segment {key!r} has an unreadable {SEGMENT_FILE} (an interrupted "
                "write?): its takes are still there, rewrite or remove that file"
            ) from e

    def takes(self, key: str) -> list[Take]:
        """The segment's takes, oldest first (empty if the segment is unknown)."""
        if key not in self:
            return []
        out = []
        for take_id in self._take_ids(key):
            try:
                out.append(Take(**json.loads(self.store[f"{key}/{take_id}.json"])))
            except (
                KeyError,
                ValueError,
                TypeError,
            ):  # missing, half-written or foreign: skip
                continue
        return sorted(out, key=lambda t: (t.created, t.take_id))

    def _names_in(self, key: str) -> list[str]:
        """File names directly under segment ``key``: ``list_prefix``, a folder listing, or a scan."""
        if self.list_prefix is None and self._folder is not None:
            try:
                return os.listdir(os.path.join(self._folder, key))
            except OSError:
                return []
        prefix = key + "/"
        keys = self.store if self.list_prefix is None else self.list_prefix(prefix)
        names = (k.replace("\\", "/") for k in keys)
        return [
            k[len(prefix) :]
            for k in names
            if k.startswith(prefix) and "/" not in k[len(prefix) :]
        ]

    def _take_ids(self, key: str) -> list[str]:
        """Take ids: the ``{key}/{take_id}.json`` files, plus those an older ``segment.json`` lists."""
        suffix = ".json"
        found = {
            n[: -len(suffix)]
            for n in self._names_in(key)
            if n.endswith(suffix) and _TAKE_ID.fullmatch(n[: -len(suffix)])
        }
        return sorted(found | set(self.segment(key).get("takes", [])))

    def chosen(self, key: str) -> Take | None:
        """The take renders use: the pinned one, else ``choose(takes)``; None if none."""
        takes = self.takes(key)
        if not takes:
            return None
        pinned = self.segment(key).get("pinned")
        for t in takes:
            if t.take_id == pinned:
                return t
        return self.choose(takes)

    def audio(self, take: Take) -> bytes:
        return self.store[take.audio_key]

    def speech(self, take: Take) -> Speech:
        """The take as a :class:`~voxy.base.Speech` (``cached=True``: no spend)."""
        return Speech(
            self.audio(take),
            format=take.format,
            backend=take.backend,
            voice=take.voice,
            sample_rate=take.sample_rate,
            text=take.text,
            cached=True,
        )

    # ── writing ────────────────────────────────────────────────────────────

    def add(
        self,
        speech: Speech,
        *,
        text: str,
        backend: str,
        voice: str | None,
        model: str | None = None,
        settings: Mapping | None = None,
        duration: float | None = None,
    ) -> Take:
        """Keep ``speech`` as a new take of its segment (made if new); return it."""
        settings = dict(settings or {})
        keys, identity = self._keys(text, backend, voice, model, settings)
        # an older voxy's segment (under the key of the arguments as given) keeps growing
        key = next((k for k in keys if k in self), keys[0])
        now = self.clock()
        take = Take(
            key=key,
            take_id=f"{now:%Y%m%dT%H%M%S%f}-{secrets.token_hex(3)}",
            text=" ".join(text.split()),
            backend=backend,
            voice=voice,
            model=model,
            settings=settings,
            format=speech.format,
            created=now.isoformat(timespec="microseconds"),
            duration=duration if duration is not None else _seconds(speech),
            characters=len(" ".join(text.split())),  # what the engine is sent
            sample_rate=speech.sample_rate,
        )
        # audio, then its metadata (which is what lists the take): each write makes the
        # previous one reachable, so an interrupted add leaves nothing half-listed, and
        # nothing is read back and rewritten, so concurrent adds never drop each other
        self.store[take.audio_key] = speech.audio
        self.store[f"{key}/{take.take_id}.json"] = _json_bytes(asdict(take))
        if key not in self:  # the segment's own record, written once
            record = {
                "text": take.text,
                "backend": backend,
                "voice": voice,
                "model": model,
                "settings": settings,
                "pinned": None,
            }
            if key != keys[-1]:  # what the key was made from: the library may change
                record["canonical"] = identity  # absent: the fields above made the key
            self._create(f"{key}/{SEGMENT_FILE}", _json_bytes(record))
        return take

    def _create(self, path: str, data: bytes) -> None:
        """Write ``data`` at ``path`` unless it exists, so a pin set meanwhile survives."""
        if self._folder is None:
            self.store.setdefault(path, data)
            return
        target = os.path.join(self._folder, *path.split("/"))
        with _temp_file(target, data) as temp:
            try:
                os.link(temp, target)  # atomic, and fails if the target exists
            except FileExistsError:
                pass
            except OSError:  # a filesystem without hard links: exclusive, not atomic
                try:
                    with open(target, "xb") as f:
                        f.write(data)
                except FileExistsError:
                    pass

    def _replace(self, path: str, data: bytes) -> None:
        """Rewrite ``path``; in the default store, readers never see a partial file."""
        if self._folder is None:
            self.store[path] = data
            return
        target = os.path.join(self._folder, *path.split("/"))
        with _temp_file(target, data) as temp:
            try:
                os.replace(temp, target)
            except PermissionError:  # Windows: the target is open elsewhere
                self.store[path] = data

    def pin(self, key: str, take_id: str | None) -> None:
        """Make renders use ``take_id`` for this segment (None: back to ``choose``)."""
        record = self.segment(key)
        if take_id is not None and take_id not in self._take_ids(key):
            raise KeyError(f"segment {key!r} has no take {take_id!r}")
        record["pinned"] = take_id
        self._replace(f"{key}/{SEGMENT_FILE}", _json_bytes(record))

    def speak(
        self,
        text: str,
        *,
        backend: str,
        voice: str | None,
        model: str | None = None,
        settings: Mapping | None = None,
        synthesize: Callable[..., Speech] | None = None,
        new_take: bool = False,
    ) -> Take:
        """The segment's chosen take, rendering (and keeping) one only if it has none.

        ``new_take=True`` renders another take even if some exist. ``synthesize``
        is ``(text, voice, **options) -> Speech``, default the store's own
        (voxy's :func:`~voxy.facade.text_to_speech`), called with ``backend``,
        ``model`` and ``settings``; it is the only thing here that can spend money.
        """
        settings = dict(settings or {})
        if not new_take and (
            take := self._existing(
                self.keys_for(
                    text, backend=backend, voice=voice, model=model, settings=settings
                )
            )
        ):
            return take
        synth = synthesize or self.synthesize
        options = {"backend": backend, **settings}
        if model is not None:
            options["model"] = model
        speech = synth(" ".join(text.split()), voice, **options)
        return self.add(
            speech,
            text=text,
            backend=backend,
            voice=voice,
            model=model,
            settings=settings,
        )

    def missing(
        self,
        texts: Iterator[str] | Sequence[str],
        *,
        backend: str,
        voice: str | None,
        model: str | None = None,
        settings: Mapping | None = None,
    ) -> list[str]:
        """The texts with no take yet: what :meth:`speak` would render (and bill).

        >>> import tempfile
        >>> Takes(rootdir=tempfile.mkdtemp(), voices={}).missing(["a", "bb"], backend="x", voice="v")
        ['a', 'bb']
        """
        out = []
        for text in texts:
            keys = self.keys_for(
                text, backend=backend, voice=voice, model=model, settings=settings
            )
            if self._existing(keys) is None:
                out.append(text)
        return out


@contextmanager
def _temp_file(target: str, data: bytes):
    """A file beside ``target`` holding ``data``, removed after the block if still there."""
    temp = f"{target}.{secrets.token_hex(4)}.tmp"
    try:
        with open(temp, "wb") as f:
            f.write(data)
        yield temp
    finally:
        try:
            os.unlink(temp)
        except OSError:  # gone (moved), or locked: the take is kept either way
            pass


def _json_bytes(obj) -> bytes:
    return (
        json.dumps(obj, indent=1, ensure_ascii=False, default=_stable) + "\n"
    ).encode("utf-8")
