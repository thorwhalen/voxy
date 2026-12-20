"""Thread caps and the auto-device rule in a worker: helpers the adapters share (it imports nothing from voxy).

``voxy.envs.worker_environ`` sets ``$VOXY_NUM_THREADS`` (:data:`THREADS_ENVVAR`, the
one place that name is spelled); torch adapters call ``cap_torch_threads()`` first
thing in their ``load``, before the model is built, and other runtimes read
``thread_cap()`` (kokoro's onnxruntime), so a shared machine keeps headroom.
"""

import os

THREADS_ENVVAR = "VOXY_NUM_THREADS"
#: Inter-op threads are this fraction of the intra-op ones (at least one).
INTEROP_DIVISOR = 4


def thread_cap(threads=None):
    """``threads``, else ``$VOXY_NUM_THREADS``, as an int (None when neither is set)."""
    n = threads or os.environ.get(THREADS_ENVVAR)
    return int(n) if n else None


def cap_torch_threads(threads=None):
    """Cap torch's intra-op threads at :func:`thread_cap` (and inter-op at a quarter).

    Does nothing without a cap or without torch; inter-op threads can be set once
    per process, so a second call leaves them as they are.
    """
    n = thread_cap(threads)
    if n is None:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, n // INTEROP_DIVISOR))
    except RuntimeError:
        pass  # already set (torch allows it once)


#: Accelerators ``"auto"`` may pick, best first; a caller passes a subset when its model fails on one: CSM fails on mps, so ``voxy.base.dflt_voxy_device`` prefers cuda only; SoulX is run on mps or cpu only.
DFLT_DEVICE_PREFERENCE = ("cuda", "mps")


def pick_device(torch, device, *, prefer=DFLT_DEVICE_PREFERENCE):
    """``device``, with ``None``/``"auto"`` resolved to the first available of ``prefer``, else cpu."""
    if device not in (None, "auto"):
        return device
    for name in prefer:
        backend = torch.cuda if name == "cuda" else getattr(torch.backends, name, None)
        if backend is not None and backend.is_available():
            return name
    return "cpu"
