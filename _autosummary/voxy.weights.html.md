# voxy.weights

Where the local backends’ model weights come from: the Hugging Face Hub, or your own copy.

By default a worker downloads its weights from the Hub on first use, into `models/`
(`voxy.envs.models_dir`). If you keep a copy of that folder in an S3 bucket (weights
get withdrawn, and an unpinned model can change under you), say so in the stores file
(`$APPDATA_STORES`, default `~/.config/appdata/stores.toml`):

```default
[voxy.models]
backend = "s3"
bucket = "my-bucket"
tenant = "me"
profile = "my-aws-profile"     # optional
```

Then `voxy.worker.env_worker` calls [`ensure_weights()`](#voxy.weights.ensure_weights) before it starts a
worker: the files the backend needs that are not in `models/` are downloaded from
`s3://{bucket}/{tenant}/voxy/models/` and checked against the sha256 of the manifest
`s3://{bucket}/_meta/{tenant}/voxy/models.json` (made by `s3dol.tree_manifest`;
it also holds the symbolic links a Hugging Face cache is made of). Needs `voxy[s3]`.

The copy is a convenience, never a dependency: if it can’t be read, or doesn’t hold a
model, there is a warning or nothing, and the Hub serves as it does without it. With
`$VOXY_DATA_DIR` or `rootdir=` set, only that folder is used.

```pycon
>>> weights_of("f5tts")
['hf/hub/models--SWivid--F5-TTS', 'hf/hub/models--charactr--vocos-mel-24khz']
>>> weights_of("chatterbox", {"variant": "turbo"})
['hf/hub/models--ResembleAI--chatterbox-turbo']
>>> weights_of("no-such-environment")
[]
```

### Module Attributes

| [`STAGING`](#voxy.weights.STAGING)   | where downloads from the copy are completed.                                           |
|------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`HUB_FILES`](#voxy.weights.HUB_FILES) | The files that make `hub/blobs` a store shared between models, for the hub's own code. |
| [`WEIGHTS`](#voxy.weights.WEIGHTS)   | Environment name -> `init` -> what its worker reads, relative to `models/`.            |

### Functions

| [`ensure_weights`](#voxy.weights.ensure_weights)(env_name[, init, rootdir, ...])   | Bring what the worker of `env_name` reads from the configured copy, if any.      |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| [`weights_of`](#voxy.weights.weights_of)(env_name[, init])                     | What the worker of environment `env_name` reads under `models/` ([] if unknown). |
| [`weights_source`](#voxy.weights.weights_source)()                                 | The `[voxy.models]` entry of the stores file, if it names an S3 copy.            |

### Exceptions

| [`WeightsWarning`](#voxy.weights.WeightsWarning)   | The configured copy of the weights could not be used; the Hub will be.   |
|-------------------------------------------------------------------|--------------------------------------------------------------------------|

### voxy.weights.HUB_FILES *= ('hf/hub/blobs/.huggingface-shared-blobs',)*

The files that make `hub/blobs` a store shared between models, for the hub’s own code.

### voxy.weights.STAGING *= '.from-copy'*

where downloads from the copy are completed.

* **Type:**
  Under `models/`

### voxy.weights.WEIGHTS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)], [list](https://docs.python.org/3/builtins/stdtypes.html#list)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]]]* *= {'asr': <function \_asr>, 'chatterbox': <function \_chatterbox>, 'f5tts': <function <lambda>>, 'phonemes': <function <lambda>>, 'qwen3tts': <function \_qwen3tts>, 'speaker': <function <lambda>>, 'voxcpm': <function <lambda>>, 'xtts': <function <lambda>>}*

Environment name -> `init` -> what its worker reads, relative to `models/`.

### *exception* voxy.weights.WeightsWarning

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

The configured copy of the weights could not be used; the Hub will be.

### voxy.weights.ensure_weights(env_name, init=None, \*, rootdir=None, make_store=<function \_s3_store>, log=<built-in function print>)

Bring what the worker of `env_name` reads from the configured copy, if any.

Returns the files and links created under `models/`. `make_store(entry, prefix)`
gives the store that reads the bucket under a prefix.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.weights.weights_of(env_name, init=None)

What the worker of environment `env_name` reads under `models/` ([] if unknown).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### voxy.weights.weights_source()

The `[voxy.models]` entry of the stores file, if it names an S3 copy.

* **Return type:**
  [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping) | [`None`](https://docs.python.org/3/builtins/constants.html#None)
