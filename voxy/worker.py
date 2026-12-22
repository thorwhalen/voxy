"""
Talk to a model running in another Python environment, as if it were local.

The worker itself is ``ps.isolated.Worker`` (``Worker`` here, which also takes the
former ``log_path=``; ``WorkerError`` is ps's):
it starts an adapter file (``voxy/workers/<name>_adapter.py``) with an environment's
interpreter, keeps it alive (weights load once), and turns each call into one JSON
line each way. This module adds what is voxy's: ``env_worker``, the one place an
environment and an adapter become a worker (voxy's thread cap, weights folders and
log file), and ``WorkerPool``, workers shared across threads.

>>> import sys, tempfile, pathlib
>>> adapter = pathlib.Path(tempfile.mkdtemp()) / "echo_adapter.py"
>>> _ = adapter.write_text("def load(**kw): return kw\\ndef echo(state, **kw): return {**state, **kw}")
>>> with Worker(sys.executable, adapter, init={"a": 1}) as w:
...     w.call("echo", b=2)
{'a': 1, 'b': 2}
"""

import functools
import os
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ps import isolated
from ps.isolated import LOG_TAIL_CHARS, WorkerError

if TYPE_CHECKING:
    from voxy.envs import EnvSpec

__all__ = ["LOG_TAIL_CHARS", "Worker", "WorkerError", "WorkerPool", "env_worker"]


class Worker(isolated.Worker):
    """``ps.isolated.Worker``, still accepting voxy's former ``log_path=`` (now ``stderr=``)."""

    def __init__(self, python, adapter, *, log_path=None, **kwargs):
        if log_path is not None:
            warnings.warn(
                "Worker(log_path=) is deprecated: use stderr=",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs.setdefault("stderr", log_path)
        super().__init__(python, adapter, **kwargs)


def env_worker(
    spec: "EnvSpec",
    adapter: str,
    *,
    model: str | None = None,
    init: Mapping | None = None,
    threads: int | None = None,
    rootdir: str | os.PathLike | None = None,
    env_vars: Mapping[str, str] | None = None,
    auto_setup: bool = True,
) -> "Worker":
    """A worker for adapter ``adapter`` in ``spec``'s environment, its log
    ``logs/<adapter>.log`` under voxy's cache: the one place an environment and an
    adapter become a worker.

    Args:
        spec: The environment (built here if missing, unless ``auto_setup`` is False).
        adapter: The adapter's name (``workers/<adapter>_adapter.py``).
        model: Shorthand for ``init={"model": model}``.
        init: Keyword arguments of the adapter's ``load``.
        threads, rootdir: As ``voxy.envs.worker_environ``.
        env_vars: Extra environment variables of the worker.
        auto_setup: Build a missing environment (else raise, naming the setup command).
    """
    from voxy.envs import ensure_env, env_python, is_env_ready, worker_environ
    from voxy.stores import voxy_cache_dir
    from voxy.weights import ensure_weights
    from voxy.workers import adapter_path

    if auto_setup:
        python = ensure_env(spec, rootdir=rootdir)
    elif is_env_ready(spec, rootdir=rootdir):
        python = env_python(spec, rootdir=rootdir)
    else:
        raise RuntimeError(
            f"The {spec.name!r} environment isn't built: python -m voxy setup {adapter}"
        )
    init = {**({"model": model} if model is not None else {}), **(init or {})}
    ensure_weights(spec.name, init, rootdir=rootdir)
    return Worker(
        python,
        adapter_path(adapter),
        init=init,
        env={
            **worker_environ(spec, threads=threads, rootdir=rootdir),
            **(env_vars or {}),
        },
        stderr=voxy_cache_dir("logs", f"{adapter}.log"),
    )


class WorkerPool(isolated.WorkerPool):
    """Shared workers of one adapter, one per ``(model, threads, rootdir, init)``, each made
    once even when threads ask for it at the same time (so its environment is never
    built twice at once): ``ps.isolated.WorkerPool`` with voxy's ``get`` signature.

    Args:
        spec: The environment the adapter runs in (an ``voxy.envs.EnvSpec``).
        adapter: The adapter's name (``workers/<adapter>_adapter.py``).
        make: ``(spec, adapter, *, model, threads, rootdir[, init]) -> Worker``; default
            ``env_worker`` (``init`` is passed only when ``get`` was given one).
    """

    def __init__(self, spec: "EnvSpec", adapter: str, *, make=env_worker):
        self.spec, self.adapter = spec, adapter
        super().__init__(functools.partial(make, spec, adapter))

    def get(
        self,
        model: str,
        threads: int | None = None,
        rootdir: str | os.PathLike | None = None,
        *,
        init: Mapping | None = None,
    ) -> "Worker":
        """The worker for this model, threads, data root and load options (made on first use).

        ``init`` is more keyword arguments of the adapter's ``load`` (``{"device": "mps"}``);
        a worker is shared only by callers asking for the same ones.
        """
        init = dict(init) if init else None
        if init and "model" in init:
            raise ValueError(
                "init carries load options; the model is the model argument"
            )
        return super().get(
            model=model,
            threads=threads,
            rootdir=rootdir or None,  # "" is the default data root, like None
            **({"init": init} if init else {}),
        )
