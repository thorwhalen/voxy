# voxy.voiceprints

Voice prints of known people, keyed by their acquaint id, behind a consent gate.

This module stores voice prints and names the voices of a diarized recording that
match one; [`voxy.speakers`](voxy.speakers.html.md#module-voxy.speakers) stays the embedding math it builds on, and never
imports this module. It imports scribed only for [`who_said_what()`](#voxy.voiceprints.who_said_what).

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
  `consent`: who agreed, to what, when, how). [`forget()`](#voxy.voiceprints.forget) erases a print (Art. 17).
- **Identification** ([`identifier()`](#voxy.voiceprints.identifier), `voxy who-said-what`) computes a print of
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

| [`WHO_INSTALL_HINT`](#voxy.voiceprints.WHO_INSTALL_HINT)   | What to install for who-said-what (diarization and the people registry).   |
|---------------------------------------------------------------------|----------------------------------------------------------------------------|

### Functions

| [`check_consent`](#voxy.voiceprints.check_consent)(person, consent, \*, owner)         | The basis for enrolling `person`: `"owner"` or `"consent"`, else raise.                                                       |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| [`check_person_id`](#voxy.voiceprints.check_person_id)(person)                           | `person` if it is a valid id: a voice name in lower case (one file per person, whatever the file system's case rules).        |
| [`clusters_named`](#voxy.voiceprints.clusters_named)(turns_or_result, cluster)          | The turns and the cluster ids `cluster` names: a cluster id, or a label.                                                      |
| [`enrol`](#voxy.voiceprints.enrol)(person, vector, seconds, \*, source[, ...]) | Add (or replace) `source`'s voice print of `person` and return the record.                                                    |
| [`enrol_from_turns`](#voxy.voiceprints.enrol_from_turns)(person, audio, turns, ...)       | Enrol `person` from where `cluster` speaks in a diarized recording.                                                           |
| [`enrolled_vectors`](#voxy.voiceprints.enrolled_vectors)([registry, model, owner])        | `{person: unit vector}` of every print that may identify someone ([`usable()`](#voxy.voiceprints.usable)). |
| [`forget`](#voxy.voiceprints.forget)(person, \*[, registry])                    | Erase `person`'s voice print (GDPR Art.                                                                                       |
| [`identifier`](#voxy.voiceprints.identifier)([registry, threshold, keep_best, ...]) | scribed's `identify` step: name the clusters whose voice matches an enrolled print.                                           |
| [`owner_id`](#voxy.voiceprints.owner_id)()                                        | The owner's acquaint id (acquaint's operator), or None when acquaint names no one.                                            |
| [`person_name`](#voxy.voiceprints.person_name)(person)                               | The display name acquaint has for `person` (an id), or None.                                                                  |
| [`source_id`](#voxy.voiceprints.source_id)(path, \*[, chunk])                      | A stable id for a recording's content (a hash of its first MiB and its size).                                                 |
| [`usable`](#voxy.voiceprints.usable)(record, \*, owner)                         | Whether `record` may be used to identify someone: it carries a consent record, or it is the current owner's own print.        |
| [`voiceprints_store`](#voxy.voiceprints.voiceprints_store)(\*[, rootdir])                  | Voice-print records, `person id -> dict`, as `voiceprints/{id}.json`.                                                         |
| [`who_said_what`](#voxy.voiceprints.who_said_what)(audio, \*[, threshold, ...])        | scribed's `who_said_what` with the enrolled voices named (needs `voxy[who]`).                                                 |

### Exceptions

| [`ConsentRequired`](#voxy.voiceprints.ConsentRequired)   | Enrolling someone other than the owner without a consent record.   |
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
  * **registry** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The store (default [`voiceprints_store()`](#voxy.voiceprints.voiceprints_store)).
  * **owner** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – The owner’s acquaint id (default [`owner_id()`](#voxy.voiceprints.owner_id)).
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

`{person: unit vector}` of every print that may identify someone ([`usable()`](#voxy.voiceprints.usable)).

Only `model`’s prints, if given. `owner` defaults to [`owner_id()`](#voxy.voiceprints.owner_id).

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
consented print, or the current owner’s (`owner`, default [`owner_id()`](#voxy.voiceprints.owner_id)).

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
