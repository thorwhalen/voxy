# Model weights: what each local backend downloads

Each local backend downloads its weights on first use into `$VOXY_DATA_DIR/models/` (default `~/.local/share/voxy/models/`). Nothing there is yours: all of it can be deleted, and the next call downloads it again. What you can't get back that way is under `samples/` and `voices/` (recordings and voice profiles): never delete those to save space.

| Environment | Weights | Licence of the weights | Size |
|---|---|---|---|
| `chatterbox` (default variant) | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | MIT | 6.0 GB |
| `chatterbox`, `variant="turbo"` | [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | MIT | 3.8 GB |
| `voxcpm` | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Apache-2.0 | 4.7 GB |
| `qwen3tts` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), [Qwen/Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) | Apache-2.0 | 4.9 GB |
| `f5tts` | [SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS), [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) | F5-TTS: CC-BY-NC-4.0 (non-commercial) | 1.4 GB |
| `xtts` | [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2), fetched by coqui-tts | Coqui Public Model Licence (non-commercial) | 1.8 GB |
| `phonemes` | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | see the model page | 2.4 GB |
| `asr` | [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) or [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | see the model pages | 1.6 GB, 0.5 GB |
| `speaker` | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | see the model page | 85 MB |

Sizes are of October 2026. The other backends (`kokoro`, `soulx`, `demucs`...) keep their weights in the same folder; the README says where each comes from.

The Python environments under `envs/` are rebuilt by `python -m voxy setup <name>`, or by the next call.

## Keeping a copy

Weights get withdrawn, and a repository without a pinned revision can change. To keep a copy in S3 and have voxy read it, upload the folder with its manifest once, then add the `[voxy.models]` entry that the `voxy.weights` docstring describes to your stores file:

```python
import json, s3dol
from voxy.envs import models_dir

bucket = s3dol.s3_store("my-bucket")
store = s3dol.sub(bucket, "me/voxy/models/")  # "me" is the entry's tenant
manifest = s3dol.tree_manifest(models_dir(), exclude=["*/.locks/*", "hf/xet/*"])
s3dol.push_tree(store, models_dir(), manifest)
assert not s3dol.verify_tree(store, manifest)
bucket["_meta/me/voxy/models.json"] = json.dumps(
    {"status": "complete", **manifest}
).encode()
```

Mind the licences: a private copy for yourself is one thing, passing it on is another, above all for the non-commercial ones.
