"""
Where the local backends' model weights come from: the Hugging Face Hub, or your own copy.

By default a worker downloads its weights from the Hub on first use, into ``models/``
(``voxy.envs.models_dir``). If you keep a copy of that folder in an S3 bucket (weights
get withdrawn, and an unpinned model can change under you), say so in the stores file
(``$APPDATA_STORES``, default ``~/.config/appdata/stores.toml``)::

    [voxy.models]
    backend = "s3"
    bucket = "my-bucket"
    tenant = "me"
    profile = "my-aws-profile"     # optional

Then ``voxy.worker.env_worker`` calls :func:`ensure_weights` before it starts a
worker: the files the backend needs that are not in ``models/`` are downloaded from
``s3://{bucket}/{tenant}/voxy/models/`` and checked against the sha256 of the manifest
``s3://{bucket}/_meta/{tenant}/voxy/models.json`` (made by ``s3dol.tree_manifest``;
it also holds the symbolic links a Hugging Face cache is made of). Needs ``voxy[s3]``.

The copy is a convenience, never a dependency: if it can't be read, or doesn't hold a
model, there is a warning or nothing, and the Hub serves as it does without it. With
``$VOXY_DATA_DIR`` or ``rootdir=`` set, only that folder is used.

>>> weights_of("f5tts")
['hf/hub/models--SWivid--F5-TTS', 'hf/hub/models--charactr--vocos-mel-24khz']
>>> weights_of("chatterbox", {"variant": "turbo"})
['hf/hub/models--ResembleAI--chatterbox-turbo']
>>> weights_of("no-such-environment")
[]
"""

import json
import os
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

from voxy.envs import HF_SUBDIR, MODELS_KIND, models_dir
from voxy.stores import APP_NAME, VOXY_DATA_DIR_ENVVAR

STORES_ENVVAR = "APPDATA_STORES"
DFLT_STORES_FILE = "~/.config/appdata/stores.toml"
S3_BACKEND = "s3"
#: Under ``models/``: where downloads from the copy are completed.
STAGING = ".from-copy"
#: The files that make ``hub/blobs`` a store shared between models, for the hub's own code.
HUB_FILES = (f"{HF_SUBDIR}/hub/blobs/.huggingface-shared-blobs",)


class WeightsWarning(UserWarning):
    """The configured copy of the weights could not be used; the Hub will be."""


def _hub(*repo_ids: str) -> list[str]:
    """The cache folders of Hub models, relative to ``models/``.

    >>> _hub("a/b")
    ['hf/hub/models--a--b']
    """
    return [f"{HF_SUBDIR}/hub/models--{r.replace('/', '--')}" for r in repo_ids]


def _chatterbox(init: Mapping) -> list[str]:
    turbo = init.get("variant") == "turbo"
    return _hub("ResembleAI/chatterbox-turbo" if turbo else "ResembleAI/chatterbox")


def _qwen3tts(init: Mapping) -> list[str]:
    model_id = init.get("model_id") or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    return _hub(model_id, "Qwen/Qwen3-TTS-Tokenizer-12Hz")


#: faster-whisper's own model names, and the Hub repo each one is.
_WHISPER_REPOS = {
    "small": "Systran/faster-whisper-small",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def _asr(init: Mapping) -> list[str]:
    repo = _WHISPER_REPOS.get(init.get("model") or "large-v3-turbo")
    return _hub(repo) if repo else []


#: Environment name -> ``init`` -> what its worker reads, relative to ``models/``.
WEIGHTS: dict[str, Callable[[Mapping], list[str]]] = {
    "f5tts": lambda init: _hub("SWivid/F5-TTS", "charactr/vocos-mel-24khz"),
    "chatterbox": _chatterbox,
    "xtts": lambda init: ["xtts"],
    "voxcpm": lambda init: _hub(init.get("model_id") or "openbmb/VoxCPM2"),
    "qwen3tts": _qwen3tts,
    "phonemes": lambda init: _hub("facebook/wav2vec2-lv-60-espeak-cv-ft"),
    "speaker": lambda init: ["speaker", *_hub("speechbrain/spkrec-ecapa-voxceleb")],
    "asr": _asr,
}


def weights_of(env_name: str, init: Mapping | None = None) -> list[str]:
    """What the worker of environment ``env_name`` reads under ``models/`` ([] if unknown)."""
    return WEIGHTS[env_name](init or {}) if env_name in WEIGHTS else []


def weights_source() -> Mapping | None:
    """The ``[voxy.models]`` entry of the stores file, if it names an S3 copy."""
    path = Path(os.environ.get(STORES_ENVVAR) or DFLT_STORES_FILE).expanduser()
    if os.environ.get(VOXY_DATA_DIR_ENVVAR) or not path.is_file():
        return None
    try:
        import tomllib
    except ImportError:  # Python 3.10
        try:
            import tomli as tomllib  # in the ``s3`` extra
        except ImportError:
            return None  # the extra is not installed: no copy was asked for

    entry = tomllib.loads(path.read_text()).get(APP_NAME, {}).get(MODELS_KIND, {})
    return entry if entry.get("backend") == S3_BACKEND else None


def _s3_store(entry: Mapping, prefix: str) -> Mapping:
    import s3dol

    return s3dol.s3_store(
        entry["bucket"], prefix=prefix, profile=entry.get("profile"), readonly=True
    )


def ensure_weights(
    env_name: str,
    init: Mapping | None = None,
    *,
    rootdir: str | os.PathLike | None = None,
    make_store: Callable[[Mapping, str], Mapping] = _s3_store,
    log=print,
) -> list[str]:
    """Bring what the worker of ``env_name`` reads from the configured copy, if any.

    Returns the files and links created under ``models/``. ``make_store(entry, prefix)``
    gives the store that reads the bucket under a prefix.
    """
    if rootdir:
        return []
    wanted = weights_of(env_name, init)
    if not wanted or all(_is_complete(models_dir(p)) for p in wanted):
        return []
    try:
        if not (entry := weights_source()):
            return []
        tenant = entry["tenant"]
        meta = make_store(entry, f"_meta/{tenant}/{APP_NAME}/")
        manifest = json.loads(meta[f"{MODELS_KIND}.json"])
        if manifest.get("status") != "complete":
            raise ValueError("its manifest says the upload was never verified")
        held = [*manifest["files"], *manifest["links"]]
        only = [
            p
            for p in (*wanted, *HUB_FILES)
            if any(k == p or k.startswith(p + "/") for k in held)
        ]
        store = make_store(entry, f"{tenant}/{APP_NAME}/{MODELS_KIND}/")
        return _pull(
            store, manifest, only, staging=models_dir(STAGING, env_name), log=log
        )
    except Exception as error:  # any failure of the copy: the Hub still has the weights
        warnings.warn(
            f"The S3 copy of the {env_name!r} weights could not be used "
            f"({type(error).__name__}: {error}); they will come from the Hub.",
            WeightsWarning,
            stacklevel=2,
        )
        return []


def _pull(
    store, manifest: Mapping, only: list[str], *, staging: Path, log
) -> list[str]:
    """Bring what is missing under ``models/``, each model whole or not at all.

    Files are completed in ``staging`` first. Half a model in place would pass for a
    whole one: coqui-tts, for one, only looks at a small file beside the weights before
    it decides there is nothing to download. An interrupted download is taken up again
    from there, and several processes may do this at once.
    """
    from s3dol import pull_tree

    files = manifest["files"]
    absent = [p for p in _files_under(manifest, only) if not models_dir(p).exists()]
    pull_tree(
        store,
        staging,
        {"files": {p: files[p] for p in absent}},
        check="sha256",
        differing="replace",
        log=log,
    )
    # The big files first: without the small ones, nothing takes a model for complete.
    for p in sorted(absent, key=lambda p: -files[p]["size"]):
        target = models_dir(p)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(staging / p, target)
        except FileNotFoundError:
            if not target.exists():  # else another process moved it
                raise
    links = pull_tree(
        store, models_dir(), manifest, only=only, differing="keep", log=log
    )
    return absent + links


def _files_under(manifest: Mapping, only: list[str]) -> list[str]:
    """The files under the paths ``only``, and those that links under them lead to.

    >>> m = {"files": {"b/w": {}, "x": {}}, "links": {"m/w": "b/w"}}
    >>> _files_under(m, ["m"])
    ['b/w']
    """
    links, seen, todo = manifest.get("links", {}), set(), list(only)
    while todo:
        path = todo.pop()
        under = {
            p
            for p in (*manifest["files"], *links)
            if p == path or p.startswith(path + "/")
        }
        todo += [links[p] for p in under - seen if p in links]
        seen |= under
    return sorted(seen & manifest["files"].keys())


def _is_complete(path: Path) -> bool:
    """True if ``path`` is there with no dangling link (its files were not removed)."""
    if path.name.startswith("models--"):
        path = path / "snapshots"  # without them, a Hub folder is only bookkeeping
    if not path.is_dir():
        return path.exists()
    entries = list(path.rglob("*"))
    return any(e.is_file() for e in entries) and all(e.exists() for e in entries)
