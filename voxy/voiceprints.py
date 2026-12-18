"""
Voice prints of known people, keyed by their acquaint id, behind a consent gate.

This module stores voice prints and names the voices of a diarized recording that
match one; :mod:`voxy.speakers` stays the embedding math it builds on, and never
imports this module. It imports scribed only for :func:`who_said_what`.

A voice print used to recognise someone is **biometric data** in the GDPR's sense
(Art. 4(14): "personal data resulting from specific technical processing relating to
the physical, physiological or behavioural characteristics of a natural person, which
allow or confirm the unique identification of that natural person"), and processing
it to identify a person is a special category (Art. 9(1)). Outside purely personal or
household use, it needs a lawful basis under Art. 6 *and* an Art. 9(2) condition,
here explicit consent (Art. 9(2)(a)). Two steps process it:

- **Enrolment** stores a person's print. The gate here: the owner of this machine
  (acquaint's operator, the ``self`` anchor in acquaint's local config, or the one
  record marked ``operator: true``) enrols their own voice freely, and that basis is
  checked again against the current owner at every enrolment; anyone else is refused
  unless a ``consent`` record is given (free text, the same shape as a voice record's
  ``consent``: who agreed, to what, when, how). :func:`forget` erases a print (Art. 17).
- **Identification** (:func:`identifier`, ``voxy who-said-what``) computes a print of
  *every* voice in a recording to compare it with the enrolled ones, including the
  voices of people never enrolled. Those prints stay in memory and are not stored,
  and by default nothing is written about an unmatched voice beyond its letter
  (``keep_best=True`` adds its nearest enrolled person, for debugging). Running it on
  other people's recordings still needs a lawful basis and notice to those recorded;
  this module cannot check that for you.

Naming a speaker in *one* transcript (scribed's ``labels=``) stores nothing and needs
no enrolment.

A record, ``voiceprints/{person}.json`` under voxy's data root::

    {"person": "ada", "name": "Ada", "model": "...ecapa-voxceleb",
     "basis": "consent", "consent": "...", "vector": [...], "seconds": 412.0,
     "sources": {"<source id>#<cluster>": {"vector": [...], "seconds": 412.0, "added": "..."}}}

``basis`` is ``"owner"`` (with ``owner``: whose machine enrolled it) or ``"consent"``;
only a print with a consent record, or the current owner's, is used to identify.
``vector`` is the seconds-weighted mean of the sources' prints, so enrolling from
another meeting refines it, and enrolling the same source again replaces that
source's contribution instead of counting it twice.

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
"""

import hashlib
import math
import os
from collections.abc import Callable, Mapping, MutableMapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from voxy import speakers
from voxy.stores import check_voice_name, kind_dir

VOICEPRINTS_KIND = "voiceprints"
RECORD_EXT = ".json"
OWNER_BASIS = "owner"
CONSENT_BASIS = "consent"
#: What to install for who-said-what (diarization and the people registry).
WHO_INSTALL_HINT = "pip install 'voxy[who]'"


class ConsentRequired(PermissionError):
    """Enrolling someone other than the owner without a consent record."""


def voiceprints_store(*, rootdir: str | os.PathLike | None = None) -> MutableMapping:
    """Voice-print records, ``person id -> dict``, as ``voiceprints/{id}.json``."""
    from dol import JsonFiles, KeyCodecs, filt_iter, mk_dirs_if_missing, wrap_kvs

    store = mk_dirs_if_missing(
        JsonFiles(str(kind_dir(VOICEPRINTS_KIND, rootdir=rootdir)) + os.sep)
    )
    store = filt_iter(
        store, filt=lambda k: k.endswith(RECORD_EXT) and not any(c in k for c in "/\\")
    )
    return wrap_kvs(KeyCodecs.suffixed(RECORD_EXT)(store), key_encoder=check_person_id)


def check_person_id(person: str) -> str:
    """``person`` if it is a valid id: a voice name in lower case (one file per person,
    whatever the file system's case rules).

    >>> check_person_id("ada")
    'ada'
    """
    check_voice_name(person)
    if person != person.lower():
        raise ValueError(
            f"A person id is lower case (acquaint's slugs are): {person!r}"
        )
    return person


def owner_id() -> str | None:
    """The owner's acquaint id (acquaint's operator), or None when acquaint names no one."""
    try:
        from acquaint.store import AcquaintError, Store
    except ImportError:
        return None
    try:
        key = Store().operator_key()
    except AcquaintError:
        return None
    return key.split("/", 1)[-1]


def person_name(person: str) -> str | None:
    """The display name acquaint has for ``person`` (an id), or None."""
    try:
        from acquaint.store import Store
    except ImportError:
        return None
    store = Store()
    key = person if "/" in person else f"people/{person}"
    if key not in store:
        return None
    return store[key].meta.get("name")


def source_id(path: str | os.PathLike, *, chunk: int = 1 << 20) -> str:
    """A stable id for a recording's content (a hash of its first MiB and its size).

    A renamed or moved file keeps its id, so enrolling from it again replaces its
    contribution instead of counting it twice.
    """
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(chunk))
    h.update(str(path.stat().st_size).encode())
    return f"rec-{h.hexdigest()[:12]}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _combine(sources: Mapping[str, Mapping]) -> tuple[np.ndarray, float]:
    weights = np.array([s["seconds"] for s in sources.values()], dtype=float)
    vectors = np.array([s["vector"] for s in sources.values()], dtype=float)
    return speakers.unit((vectors * weights[:, None]).sum(axis=0)), float(weights.sum())


def _is_consent(consent) -> bool:
    return isinstance(consent, str) and bool(consent.strip())


def _stored_consent(record: Mapping) -> str | None:
    """A consent record kept from an earlier enrolment (an owner basis is not consent)."""
    consent = record.get("consent")
    return consent if _is_consent(consent) else None


def usable(record: Mapping, *, owner: str | None) -> bool:
    """Whether ``record`` may be used to identify someone: it carries a consent record,
    or it is the current owner's own print.

    >>> usable({"person": "ada", "basis": "owner"}, owner="ada"), usable({"person": "ada"}, owner="carl")
    (True, False)
    """
    return _is_consent(record.get("consent")) or (
        bool(owner) and record.get("person") == owner
    )


def check_consent(person: str, consent: str | None, *, owner: str | None) -> str:
    """The basis for enrolling ``person``: ``"owner"`` or ``"consent"``, else raise.

    >>> check_consent("ada", None, owner="ada"), check_consent("carl", "said yes", owner="ada")
    ('owner', 'consent')
    """
    if owner and person == owner:
        return OWNER_BASIS
    if _is_consent(consent):
        return CONSENT_BASIS
    raise ConsentRequired(
        f"Enrolling {person!r} stores a biometric voice print (GDPR Art. 4(14), "
        "Art. 9): give a consent record (who agreed, to what, when, how). Only the "
        f"owner ({owner!r}) enrols without one; naming a speaker in one transcript "
        "needs no enrolment."
    )


def enrol(
    person: str,
    vector: np.ndarray,
    seconds: float,
    *,
    source: str,
    consent: str | None = None,
    name: str | None = None,
    registry: MutableMapping | None = None,
    owner: str | None = None,
    model: str = speakers.DFLT_SPEAKER_MODEL,
    replaces: str | None = None,
) -> dict:
    """Add (or replace) ``source``'s voice print of ``person`` and return the record.

    Args:
        person: The person's acquaint id (e.g. ``ada``).
        vector: A voice print (e.g. a ``speakers.ClusterPrint.vector``).
        seconds: How much voice it was made from (its weight in the combined print).
        source: Which recording (and cluster) it came from.
        consent: The person's consent record; required for anyone but the owner (a
            consent given at an earlier enrolment counts).
        name: Display name (default: acquaint's, else the id).
        registry: The store (default :func:`voiceprints_store`).
        owner: The owner's acquaint id (default :func:`owner_id`).
        model: The embedding model the print was made with (prints of different
            models never mix).
        replaces: Drop the sources whose key starts with this first (a recording
            enrolled again, whatever its clusters were called then).
    """
    check_person_id(person)
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"seconds must be a positive number, got {seconds!r}")
    registry = voiceprints_store() if registry is None else registry
    owner = owner_id() if owner is None else owner
    record = dict(registry[person]) if person in registry else {"person": person}
    if record.get("person") != person:
        raise ValueError(
            f"The record stored as {person!r} is {record.get('person')!r}'s"
        )
    consent = consent or _stored_consent(record)
    basis = check_consent(person, consent, owner=owner)
    if record.get("model", model) != model:
        raise ValueError(
            f"{person!r} is enrolled with {record['model']!r}, not {model!r}: prints of "
            "different models do not compare"
        )
    sources = {
        k: v
        for k, v in record.get("sources", {}).items()
        if not (replaces and k.startswith(replaces))
    }
    sources[source] = {
        "vector": [round(float(x), 6) for x in speakers.unit(np.asarray(vector))],
        "seconds": round(float(seconds), 3),
        "added": _now(),
    }
    combined, total = _combine(sources)
    record.update(
        person=person,
        name=name or record.get("name") or person_name(person) or person,
        model=model,
        basis=basis,
        vector=[round(float(x), 6) for x in combined],
        seconds=round(total, 3),
        sources=sources,
        updated=_now(),
    )
    if consent:  # kept even for the owner: evidence if ownership ever changes
        record["consent"] = consent
    if basis == OWNER_BASIS:
        record["owner"] = owner
    else:
        record.pop("owner", None)
    registry[person] = record
    return record


def clusters_named(turns_or_result, cluster: str) -> tuple[list, list[str]]:
    """The turns and the cluster ids ``cluster`` names: a cluster id, or a label.

    ``turns_or_result`` is a list of turns, or a who-said-what JSON (``{"turns",
    "identities"}``), whose labels then name clusters too; a label given to several
    clusters (a voice the diarizer split) names them all.

    >>> clusters_named({"turns": [[0, 1, "S0"]], "identities": {
    ...     "S0": {"label": "Ada"}, "S2": {"label": "Ada"}}}, "Ada")
    ([[0, 1, 'S0']], ['S0', 'S2'])
    """
    if isinstance(turns_or_result, Mapping):
        turns = turns_or_result["turns"]
        identities = turns_or_result.get("identities") or {}
    else:
        turns, identities = turns_or_result, {}
    by_label = [c for c, i in identities.items() if i.get("label") == cluster]
    return turns, by_label or [cluster]


def enrol_from_turns(
    person: str,
    audio: str | os.PathLike,
    turns,
    cluster: str,
    *,
    consent: str | None = None,
    registry: MutableMapping | None = None,
    owner: str | None = None,
    model: str = speakers.DFLT_SPEAKER_MODEL,
    **embed_kwargs,
) -> dict:
    """Enrol ``person`` from where ``cluster`` speaks in a diarized recording.

    ``turns`` are the recording's diarization turns (scribed's ``Turn`` s or
    ``(start, end, cluster)`` rows) or a who-said-what JSON; ``cluster`` is a cluster id
    or, with a who-said-what JSON, a label (every cluster with that label is
    enrolled, each as its own source). The print is made from where the cluster
    speaks alone. The consent check runs before any audio is processed.
    """
    check_person_id(person)
    owner = owner_id() if owner is None else owner
    registry = voiceprints_store() if registry is None else registry
    known = _stored_consent(registry[person]) if person in registry else None
    check_consent(person, consent or known, owner=owner)  # before any audio is touched
    turns, clusters = clusters_named(turns, cluster)
    present = {c for _, _, c in speakers.turn_rows(turns)}
    missing = [c for c in clusters if c not in present]
    if missing:
        raise ValueError(
            f"No turn of {missing} in the turns given (clusters: {sorted(present)})"
        )
    prints = speakers.cluster_prints(audio, turns, model=model, **embed_kwargs)
    printable = [c for c in clusters if c in prints]
    if not printable:
        raise ValueError(f"{clusters} never speak alone long enough to print")
    source = source_id(audio)
    record = {}
    for i, c in enumerate(printable):
        record = enrol(
            person,
            prints[c].vector,
            prints[c].seconds,
            source=f"{source}#{c}",
            consent=consent,
            registry=registry,
            owner=owner,
            model=model,
            replaces=f"{source}#" if i == 0 else None,
        )
    return record


def enrolled_vectors(
    registry: Mapping | None = None,
    *,
    model: str | None = None,
    owner: str | None = None,
) -> dict[str, np.ndarray]:
    """``{person: unit vector}`` of every print that may identify someone (:func:`usable`).

    Only ``model``'s prints, if given. ``owner`` defaults to :func:`owner_id`.
    """
    registry = voiceprints_store() if registry is None else registry
    owner = owner_id() if owner is None else owner
    out = {}
    for k in registry:
        record = registry[k]
        if usable(record, owner=owner) and (
            model is None or record.get("model") == model
        ):
            out[k] = np.asarray(record["vector"], dtype=float)
    return out


def forget(person: str, *, registry: MutableMapping | None = None) -> bool:
    """Erase ``person``'s voice print (GDPR Art. 17); True if there was one."""
    check_person_id(person)
    registry = voiceprints_store() if registry is None else registry
    if person in registry:
        del registry[person]
        return True
    return False


def identifier(
    registry: Mapping | None = None,
    *,
    threshold: float = speakers.DFLT_IDENTIFY_SIMILARITY,
    keep_best: bool = False,
    model: str = speakers.DFLT_SPEAKER_MODEL,
    owner: str | None = None,
    embed: Callable | None = None,
    **embed_kwargs,
) -> Callable[..., dict]:
    """scribed's ``identify`` step: name the clusters whose voice matches an enrolled print.

    Returns ``(wav_path, turns) -> {cluster: {"label", "confidence", "person",
    "seconds"}}`` for the matched clusters only (``label`` the person's name,
    ``person`` their acquaint id, ``confidence`` the cosine similarity); scribed
    letters the others. ``keep_best=True`` also returns each unmatched cluster's
    nearest enrolled person and similarity (``{"best": ...}``, no label), for
    debugging: that guess at an unidentified voice is then written wherever the
    result goes. Only prints of ``model`` that may identify someone are compared: a
    consented print, or the current owner's (``owner``, default :func:`owner_id`).

        >>> import scribed                                          # doctest: +SKIP
        >>> t = scribed.who_said_what("meeting.m4a", identify=identifier())  # doctest: +SKIP
    """

    def identify(wav_path, turns) -> dict:
        store = voiceprints_store() if registry is None else registry
        enrolled = enrolled_vectors(store, model=model, owner=owner)
        prints = speakers.cluster_prints(
            wav_path, turns, embed=embed, model=model, **embed_kwargs
        )
        vectors = {c: p.vector for c, p in prints.items()}
        best = speakers.match_prints(vectors, enrolled, threshold=-1.0)
        out = {}
        for cluster, p in prints.items():
            match = best.get(cluster)
            if match and match["similarity"] >= threshold:
                out[cluster] = {
                    "label": store[match["person"]].get("name") or match["person"],
                    "confidence": match["similarity"],
                    "person": match["person"],
                    "seconds": p.seconds,
                }
            elif keep_best and match:
                out[cluster] = {"best": match, "seconds": p.seconds}
        return out

    return identify


def who_said_what(
    audio,
    *,
    threshold: float = speakers.DFLT_IDENTIFY_SIMILARITY,
    keep_best: bool = False,
    registry: Mapping | None = None,
    **options,
):
    """scribed's ``who_said_what`` with the enrolled voices named (needs ``voxy[who]``).

    ``options`` go to ``scribed.diarize.who_said_what`` (``transcript=``, ``turns=``,
    ``labels=``, speaker hints, transcription options).
    """
    try:
        from scribed import diarize as sd
    except ImportError as e:
        raise ImportError(f"who-said-what needs scribed: {WHO_INSTALL_HINT}") from e

    ident = identifier(registry, threshold=threshold, keep_best=keep_best)
    return sd.who_said_what(audio, identify=ident, **options)
