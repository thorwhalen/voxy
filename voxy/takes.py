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

    {key}/segment.json             text, backend, voice, model, settings, take ids, pin
    {key}/{take_id}.json           one take's metadata (written after its audio)
    {key}/{take_id}.{format}       the take's audio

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
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from voxy.base import Speech
from voxy.stores import kind_dir

TAKES_KIND = "takes"
SEGMENT_FILE = "segment.json"
#: Bump when the meaning of a key changes, so old segments stop matching.
KEY_VERSION = 1
#: Hex characters kept of the segment hash (80 bits: no collision in any real library).
KEY_HEX_CHARS = 20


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
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:KEY_HEX_CHARS]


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
    """

    def __init__(
        self,
        store: MutableMapping | None = None,
        *,
        rootdir: str | os.PathLike | None = None,
        choose: Callable[[Sequence[Take]], Take] = latest,
        clock: Callable[[], datetime] = _utc_now,
        synthesize: Callable[..., Speech] | None = None,
    ):
        self.store = store if store is not None else takes_store(rootdir=rootdir)
        self.choose = choose
        self.clock = clock
        self.synthesize = synthesize or _default_synthesize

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
        for take_id in self.segment(key).get("takes", []):
            try:
                out.append(Take(**json.loads(self.store[f"{key}/{take_id}.json"])))
            except (KeyError, ValueError):  # metadata missing or half-written: skip
                continue
        return sorted(out, key=lambda t: (t.created, t.take_id))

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
        key = segment_key(
            text, backend=backend, voice=voice, model=model, settings=settings
        )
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
        # audio, then its metadata, then the segment's list: each write makes the
        # previous one reachable, so an interrupted add leaves nothing half-listed
        self.store[take.audio_key] = speech.audio
        self.store[f"{key}/{take.take_id}.json"] = _json_bytes(asdict(take))
        record = (
            self.segment(key)
            if key in self
            else {
                "text": take.text,
                "backend": backend,
                "voice": voice,
                "model": model,
                "settings": settings,
                "takes": [],
                "pinned": None,
            }
        )
        record["takes"] = [*record["takes"], take.take_id]
        self.store[f"{key}/{SEGMENT_FILE}"] = _json_bytes(record)
        return take

    def pin(self, key: str, take_id: str | None) -> None:
        """Make renders use ``take_id`` for this segment (None: back to ``choose``)."""
        record = self.segment(key)
        if take_id is not None and take_id not in record.get("takes", []):
            raise KeyError(f"segment {key!r} has no take {take_id!r}")
        record["pinned"] = take_id
        self.store[f"{key}/{SEGMENT_FILE}"] = _json_bytes(record)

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
        key = segment_key(
            text, backend=backend, voice=voice, model=model, settings=settings
        )
        if not new_take and (take := self.chosen(key)) is not None:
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
        >>> Takes(rootdir=tempfile.mkdtemp()).missing(["a", "bb"], backend="x", voice="v")
        ['a', 'bb']
        """
        out = []
        for text in texts:
            k = segment_key(
                text, backend=backend, voice=voice, model=model, settings=settings
            )
            if self.chosen(k) is None:
                out.append(text)
        return out


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
