"""Qwen4 support (2026-12-03): split GGUF models, per-profile llama.cpp builds,
profiles that replace a model, the VRAM gate's CPU tensor overrides.

The catalog here is the real one plus a made-up profile ("box") and two
made-up models, so the mechanics are tested without pinning anything new.
"""
import copy
import json
import os
import struct
from unittest.mock import MagicMock, patch

import pytest

from installer import recipes

NV8 = {"name": "RTX 3070 Laptop", "vendor": "NVIDIA", "vram_mb": 8192, "compute_cap": "8.6"}
OLD, NEW, NINE = "old-moe", "new-split", "qwen3.5-9b-q4km"
SHA = "ab" * 32


def _probe(cuda="13.0"):
    return {"gpus": [NV8], "nvidia": {"cuda_version": cuda}, "ram_mb": 32600}


def _catalog(old_profile=False):
    cat = copy.deepcopy(recipes.load_catalog())
    nine = next(m for m in cat["chat_models"] if m["id"] == NINE)
    nine["size"] = 1009
    cat["chat_models"] += [
        {"id": OLD, "label": "Old MoE", "repo": "org/Old-GGUF", "revision": "1" * 40,
         "file": "Old-Model.gguf", "size": 1007, "sha256": SHA, "license": "x",
         "min_vram_mb": 24000, "auto": False, "num_ctx": 8192, "extra_flags": ["-fa", "on"]},
        {"id": NEW, "label": "New split MoE", "repo": "org/New-GGUF", "revision": "2" * 40,
         "file": "Q/New-00001-of-00002.gguf", "size": 1011, "sha256": SHA,
         "parts": [{"file": "Q/New-00002-of-00002.gguf", "size": 2000, "sha256": SHA}],
         "license": "x", "min_vram_mb": 24000, "min_llama_cpp": "b12969", "auto": False,
         "num_ctx": 8192, "extra_flags": ["-ot", "per_layer_token_embd=CPU"]},
    ]
    lc = copy.deepcopy(cat["llama_cpp"])
    old_tag, lc["tag"] = lc["tag"], "b12973"
    lc["base_url"] = lc["base_url"].replace(old_tag, "b12973")
    for v in lc["variants"].values():
        for f in v["files"]:
            f["name"] = f["name"].replace(old_tag, "b12973")
    box = {"label": "test box", "min_vram_mb": 7500, "min_ram_mb": 28000,
           "models": [{"id": OLD if old_profile else NEW}, {"id": NINE}]}
    if not old_profile:
        box.update(llama_cpp=lc, replaces={OLD: NEW})
    cat["profiles"] = {"box": box}
    return cat


def _plan(tmp_path, cat=None, **kw):
    return recipes.plan(_probe(**kw), cat or _catalog(), str(tmp_path), profile_id="box")


def _write(path, size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * size)


# ── plan and install ─────────────────────────────────────────────────────────

def test_profile_pins_its_own_build_and_plans_every_shard(tmp_path):
    cat = _catalog()
    pl = _plan(tmp_path, cat)
    assert os.path.basename(pl["server_dir"]) == "b12973-cuda-13.5"
    assert all("b12973" in f["url"] for f in pl["backend_files"])
    item = pl["models"][0]
    assert item["model"]["id"] == NEW and len(item["parts"]) == 1
    assert os.path.dirname(item["parts"][0]["path"]) == os.path.dirname(item["model_path"])
    assert "/" + "2" * 40 + "/Q/New-00002-of-00002.gguf" in item["parts"][0]["url"]
    assert cat["llama_cpp"]["tag"] in recipes.plan(_probe(), cat, str(tmp_path / "g"))["server_dir"]
    assert "b12973" in _plan(tmp_path, cat, cuda="12.6")["server_dir"]


def test_a_model_needing_a_newer_build_is_refused_up_front(tmp_path):
    cat = _catalog()
    cat["llama_cpp"]["tag"] = "b12651"          # a build from before Qwen4
    with pytest.raises(ValueError, match="needs llama.cpp b12969"):
        recipes.plan(_probe(), cat, str(tmp_path), model_id=NEW)


def test_the_catalog_build_runs_a_model_that_needs_b12969(tmp_path):
    # The catalog-wide build is one with Qwen4 (b12969+) since 2026-12-13.
    pl = recipes.plan(_probe(), _catalog(), str(tmp_path), model_id=NEW)
    assert [i["model"]["id"] for i in pl["models"]] == [NEW]


def _quiet_install(monkeypatch, calls):
    monkeypatch.setattr(recipes, "backend_complete", lambda pl: True)
    monkeypatch.setattr(recipes.fetch, "download",
                        lambda url, dest, size, sha, hosts, progress=None: calls.append((url, dest)) or dest)
    monkeypatch.setattr(recipes.subprocess, "run",
                        lambda *a, **k: MagicMock(returncode=0, stdout="version: 12973", stderr=""))


def test_install_fetches_every_shard_into_one_folder(tmp_path, monkeypatch):
    cat = _catalog()
    pl = _plan(tmp_path, cat)
    calls = []
    _quiet_install(monkeypatch, calls)
    recipes.install_core(pl, cat, log=lambda *_: None)
    new = [d for u, d in calls if "New-" in u]
    assert len(new) == 2 and len({os.path.dirname(d) for d in new}) == 1
    first, _ = recipes.missing_mb(pl)
    assert first >= 0


def test_a_first_shard_alone_is_not_reused(tmp_path, monkeypatch):
    cat = _catalog()
    pl = _plan(tmp_path, cat)
    monkeypatch.setattr(recipes, "find_existing",
                        lambda m, dirs: str(tmp_path / "x-00001-of-00002.gguf") if "New-" in m["file"] else "")
    calls = []
    _quiet_install(monkeypatch, calls)
    recipes.install_core(pl, cat, reuse_dirs=[str(tmp_path)], log=lambda *_: None)
    assert sum("New-" in u for u, _ in calls) == 2


# ── a profile replacing one of its models ────────────────────────────────────

def _old_install(tmp_path):
    old = _plan(tmp_path, _catalog(old_profile=True))
    for item in old["models"]:
        _write(item["model_path"], item["model"]["size"])
    recipes.write_config(old)
    return old["models"][0]["model_path"]


def _new_install(tmp_path, cat):
    pl = _plan(tmp_path, cat)
    for item in pl["models"]:
        for f in recipes._item_files(item):
            if not os.path.exists(f["path"]):
                _write(f["path"], f["size"])
    recipes.write_config(pl)
    return pl


def test_old_install_still_counts_as_the_profile(tmp_path):
    _old_install(tmp_path)
    assert recipes.installed_profile(str(tmp_path), _catalog()) == "box"


def test_replacement_offers_the_pinned_file_only_once_the_new_one_is_there(tmp_path):
    cat = _catalog()
    path = _old_install(tmp_path)
    pl = _plan(tmp_path, cat)
    recipes.write_config(pl)
    assert recipes.replaced_models(pl, cat) == []            # new files not on disk yet
    pl = _new_install(tmp_path, cat)
    found = recipes.replaced_models(pl, cat)
    assert found == [{"id": OLD, "by": NEW, "files": [os.path.normpath(path)], "size": 1007}]
    assert recipes.make_default(pl["config_path"], NEW)
    recipes.retire_model(pl, found[0], delete_files=False)
    cfg = json.loads(open(pl["config_path"], encoding="utf-8").read())
    assert OLD not in cfg["models"] and next(iter(cfg["models"])) == NEW and os.path.exists(path)


def test_edited_or_shared_files_are_never_offered(tmp_path):
    cat = _catalog()
    path = _old_install(tmp_path)
    with open(path, "ab") as f:
        f.write(b"x")
    pl = _new_install(tmp_path, cat)
    assert recipes.replaced_models(pl, cat)[0]["files"] == []


@pytest.mark.parametrize("answers, yes, remove, deleted", [
    (("y",), False, False, True),
    (("",), False, False, False),
    ((), True, False, False),          # --yes alone never deletes a model
    ((), True, True, True),
])
def test_cli_asks_before_deleting(tmp_path, monkeypatch, answers, yes, remove, deleted):
    from installer import __main__ as cli
    from tests.test_installer import _answers
    cat = _catalog()
    path = _old_install(tmp_path)
    pl = _new_install(tmp_path, cat)
    _answers(monkeypatch, *answers)
    cli._swap_replaced(pl, cat, MagicMock(yes=yes, remove_replaced=remove))
    cfg = json.loads(open(pl["config_path"], encoding="utf-8").read())
    assert os.path.exists(path) != deleted and (OLD in cfg["models"]) != deleted
    assert next(iter(cfg["models"])) == NEW


def test_uninstall_lists_shards_in_their_subfolder(tmp_path, monkeypatch):
    from installer import uninstall
    cat = _catalog()
    for part in recipes.model_parts(recipes._catalog_model(cat, NEW)):
        _write(os.path.join(str(tmp_path), "models", "gguf", *part["file"].split("/")), 4)
    listed = [i["path"] for i in uninstall.plan(str(tmp_path), cat)["items"]]
    assert sum("New-0000" in p for p in listed) == 2


# ── VRAM gate: tensors pinned to the CPU ─────────────────────────────────────

Q4_K = 12


def _gguf(path, kv, tensors):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for name, n_el, t in tensors:
        out += s(name) + struct.pack("<I", 1) + struct.pack("<Q", n_el) + struct.pack("<IQ", t, 0)
    out += bytes(int(sum(n_el * 4.5 / 8 for _, n_el, _ in tensors)))
    path.write_bytes(out)
    return str(path)


def _split_model(tmp_path):
    kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 4,
          "qwen4exp.attention.head_count": 16, "qwen4exp.embedding_length": 2048}
    n = 1024 * 1024
    first = _gguf(tmp_path / "m-00001-of-00002.gguf", kv,
                  [(f"blk.{i}.ffn_up_exps.weight", n, Q4_K) for i in range(4)])
    _gguf(tmp_path / "m-00002-of-00002.gguf", kv, [("per_layer_token_embd.weight", 4 * n, Q4_K)])
    return first, n * 4.5 / 8


def test_cpu_override_patterns_and_bytes(tmp_path):
    from core.gpu_pool import cpu_override_bytes, cpu_override_patterns
    assert cpu_override_patterns(["-ot", "a=CPU", "--override-tensor", "b=CUDA0,c=CPU"]) == ["a", "c"]
    first, t = _split_model(tmp_path)
    assert cpu_override_bytes(first, ["-ot", "per_layer_token_embd=CPU"]) == 4 * t
    assert cpu_override_bytes(first, ["-ot", r"blk\.[23]\.ffn_.*_exps=CPU"]) == 2 * t


def test_vram_gate_leaves_out_the_ngram_table(tmp_path):
    from core.gpu_pool import GPUPool
    first, t = _split_model(tmp_path)

    def weight(flags):
        GPUPool._instance = None
        pool = GPUPool()
        with patch.object(pool, "refresh_device", return_value=MagicMock(memory_used_mb=0.0)):
            return pool.estimate_allocation_mb(first, num_ctx=4096, extra_flags=flags)["model_weight_mb"]

    full, engram = weight(["-fa", "on"]), weight(["-ot", "per_layer_token_embd=CPU"])
    assert full - engram == pytest.approx(4 * t / (1024 * 1024), rel=0.01)
