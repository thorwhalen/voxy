"""The weights copy: only what a backend needs, links included, and the Hub as the fallback."""

import json
import sys

import pytest

from voxy import weights

s3dol = pytest.importorskip("s3dol")
if not hasattr(s3dol, "pull_tree"):
    pytest.skip("needs s3dol.pull_tree", allow_module_level=True)
if sys.version_info < (3, 11):
    pytest.importorskip("tomli")

MANIFEST = "_meta/me/voxy/models.json"
F5 = "hf/hub/models--SWivid--F5-TTS/snapshots/r1/model.bin"


@pytest.fixture
def models(tmp_path, monkeypatch):
    """An empty models folder, reached with neither $VOXY_DATA_DIR nor rootdir."""
    monkeypatch.delenv("VOXY_DATA_DIR", raising=False)
    monkeypatch.setenv(weights.STORES_ENVVAR, str(tmp_path / "stores.toml"))
    folder = tmp_path / "models"
    monkeypatch.setattr(weights, "models_dir", lambda *parts: folder.joinpath(*parts))
    return folder


@pytest.fixture
def make_store(tmp_path, models):
    from s3dol.testing import mock_s3

    src = tmp_path / "src"
    blob = src / "hf/hub/blobs/aa/w"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"f5 weights")
    (src / F5).parent.mkdir(parents=True)
    (src / F5).symlink_to(blob)
    (src / "xtts").mkdir()
    (src / "xtts/config.json").write_bytes(b"{}")
    (src / "xtts/model.pth").write_bytes(b"xtts weights")
    manifest = {"status": "complete", **s3dol.tree_manifest(src)}
    bucket = mock_s3()
    s3dol.push_tree(s3dol.sub(bucket, "me/voxy/models/"), src, manifest)
    bucket[MANIFEST] = json.dumps(manifest).encode()
    (tmp_path / "stores.toml").write_text(
        '[voxy.models]\nbackend = "s3"\nbucket = "b"\ntenant = "me"\n'
    )

    def make(entry, prefix):
        return s3dol.sub(bucket, prefix)

    make.bucket = bucket
    return make


def test_brings_what_the_backend_needs_and_no_more(models, make_store):
    created = weights.ensure_weights("f5tts", make_store=make_store)
    assert (models / F5).read_bytes() == b"f5 weights" and F5 in created
    assert not (models / "xtts").exists()


def test_nothing_is_asked_of_the_copy_when_the_weights_are_here(models):
    (models / "xtts").mkdir(parents=True)
    (models / "xtts/model.pth").write_bytes(b"x")

    def make_store(entry, prefix):
        raise AssertionError("the store was read")

    assert weights.ensure_weights("xtts", make_store=make_store) == []


@pytest.mark.parametrize("status", ["partial", None])
def test_an_unusable_copy_warns_and_leaves_it_to_the_hub(models, make_store, status):
    if status:
        make_store.bucket[MANIFEST] = json.dumps({"status": status}).encode()
    else:
        del make_store.bucket[MANIFEST]
    with pytest.warns(weights.WeightsWarning, match="from the Hub"):
        assert weights.ensure_weights("xtts", make_store=make_store) == []


def test_a_failed_download_leaves_nothing_and_is_tried_again(models, make_store):
    key = "me/voxy/models/xtts/model.pth"
    good, make_store.bucket[key] = make_store.bucket[key], b"XTTS weights"
    models.mkdir()
    (models / "mine.txt").write_text("not from the copy")
    with pytest.warns(weights.WeightsWarning, match="sha256"):
        weights.ensure_weights("xtts", make_store=make_store)
    assert [p.name for p in models.rglob("*") if p.is_file()] == ["mine.txt"]
    make_store.bucket[key] = good
    weights.ensure_weights("xtts", make_store=make_store)
    assert (models / "xtts/model.pth").read_bytes() == b"xtts weights"


@pytest.mark.parametrize("reachable", [True, False])
def test_a_killed_download_is_not_taken_for_whole_weights(
    models, make_store, reachable, monkeypatch
):
    def killed(*args, **kwargs):
        (models / "xtts").mkdir(parents=True)
        (models / "xtts/config.json").write_bytes(b"{}")
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(s3dol, "pull_tree", killed)
        weights.ensure_weights("xtts", make_store=make_store)
    if reachable:
        assert weights.ensure_weights("xtts", make_store=make_store) == [
            "xtts/model.pth"
        ]
    else:
        del make_store.bucket[MANIFEST]
        with pytest.warns(weights.WeightsWarning):
            weights.ensure_weights("xtts", make_store=make_store)
        assert not [p for p in models.rglob("*") if p.is_file()]


def test_a_hub_folder_without_snapshots_is_not_complete(models):
    refs = models / "hf/hub/models--a--b/refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("r1")
    assert not weights._is_complete(models / "hf/hub/models--a--b")


def test_no_configuration_or_another_data_root_means_no_copy(
    models, make_store, tmp_path, monkeypatch
):
    assert weights.ensure_weights("xtts", rootdir=tmp_path, make_store=make_store) == []
    monkeypatch.setenv("VOXY_DATA_DIR", str(tmp_path / "other"))
    assert weights.ensure_weights("xtts", make_store=make_store) == []
    monkeypatch.delenv("VOXY_DATA_DIR")
    (tmp_path / "stores.toml").unlink()
    assert weights.ensure_weights("xtts", make_store=make_store) == []


def test_env_worker_brings_the_weights_before_the_worker(tmp_path, monkeypatch):
    from voxy import worker
    from voxy.envs import EnvSpec

    asked = []
    monkeypatch.setattr(weights, "ensure_weights", lambda *a, **k: asked.append((a, k)))
    monkeypatch.setattr("voxy.envs.ensure_env", lambda spec, **kw: sys.executable)
    worker.env_worker(EnvSpec("asr", ()), "asr", model="small", rootdir=tmp_path)
    assert asked == [(("asr", {"model": "small"}), {"rootdir": tmp_path})]
