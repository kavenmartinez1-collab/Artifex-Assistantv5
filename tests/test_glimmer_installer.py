"""Muse Glimmer 1.5 30B in the installer (2026-12-19).

The model is opt-in and runs on its own pinned llama.cpp build, unpacked
beside the catalog-wide one; only its own config entry points there. A plain
install picks it only when GLIMMER_DEFAULT_WHEN_IT_FITS is switched on, which
it is not yet. Its entry keeps -ub 64 (a stability default) and the engine
keys for a template with no thinking-off switch.
"""
import copy
import json
import os
import re

import pytest

from installer import fetch, recipes

GID = recipes.GLIMMER_MODEL_ID
NV8 = {"name": "RTX 5060 Ti", "vendor": "NVIDIA", "vram_mb": 8151, "compute_cap": "12.0"}
NV16 = {"name": "RTX 4080", "vendor": "NVIDIA", "vram_mb": 16376, "compute_cap": "8.9"}
NV24 = {"name": "RTX 4090", "vendor": "NVIDIA", "vram_mb": 24564, "compute_cap": "8.9"}
AMD24 = {"name": "RX 7900 XTX", "vendor": "AMD", "vram_mb": 24560}


def _probe(gpus=(NV24,), cuda="13.0", ram_mb=32600):
    return {"gpus": list(gpus), "nvidia": {"cuda_version": cuda} if cuda else None, "ram_mb": ram_mb}


def _glimmer(cat=None):
    return recipes._catalog_model(cat or recipes.load_catalog(), GID)


# ── catalog ──────────────────────────────────────────────────────────────────

def test_glimmer_is_pinned_and_opt_in():
    cat = recipes.load_catalog()
    m = _glimmer(cat)
    assert re.fullmatch(r"[0-9a-f]{40}", m["revision"])
    assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"]) and m["size"] > 14 * (1 << 30)
    assert m["repo"] == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert m["file"] == "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
    assert fetch.host_allowed(recipes._HF.format(**m), cat["allowed_hosts"])
    assert m["auto"] is False                     # never in the generic pick by itself
    assert m["license"].startswith("Apache-2.0")


def test_glimmer_keeps_the_small_prompt_batch():
    flags = _glimmer()["extra_flags"]
    i = flags.index("-ub")
    assert flags[i + 1] == "64"
    assert flags.count("-ub") == 1 and "--ubatch-size" not in flags
    assert "-ub 64" in _glimmer()["_ub_comment"]


def test_glimmer_engine_keys_fit_a_template_without_thinking_off():
    eng = recipes.engine_settings(_glimmer())
    assert eng["reasoning_levels"] == ["low", "medium", "high", "xhigh"]
    # "none" / "off" are template errors (HTTP 500): thinking off asks for "low".
    assert eng["reasoning_off_level"] == "low" and eng["reasoning_off_level"] in eng["reasoning_levels"]
    assert not {"none", "off"} & set(eng["reasoning_levels"])
    assert eng["reasoning_always"] is True and eng["keep_reasoning"] is True
    assert eng["native_tools"] is True
    s = eng["sampling"]
    assert (s["temperature"], s["top_p"], s["top_k"], s["min_p"]) == (1.0, 0.95, 64, 0.0)


def test_glimmer_build_is_pinned_and_new_enough():
    cat = recipes.load_catalog()
    m = _glimmer(cat)
    lc = recipes.model_build(cat, m)
    assert lc["tag"] == m["llama_cpp_build"]
    assert recipes._build_number(lc["tag"]) >= recipes._build_number(m["min_llama_cpp"])
    for bid, b in cat["llama_cpp_builds"].items():
        if bid.startswith("_"):
            continue
        assert b["tag"] == bid and b["base_url"].endswith(f"/{bid}/")
        for v in b["variants"].values():
            for f in v["files"]:
                assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["size"] > 0
                assert f["name"].startswith(("cudart-", f"llama-{bid}-"))
                assert fetch.host_allowed(b["base_url"] + f["name"], cat["allowed_hosts"])


def test_an_unknown_build_name_is_refused(tmp_path):
    cat = copy.deepcopy(recipes.load_catalog())
    _glimmer(cat)["llama_cpp_build"] = "b1"
    with pytest.raises(ValueError, match="unknown llama_cpp_build"):
        recipes.plan(_probe(), cat, str(tmp_path), model_id=GID)


# ── the "default when it fits" switch ───────────────────────────────────────

def test_the_default_switch_ships_off():
    assert recipes.GLIMMER_DEFAULT_WHEN_IT_FITS is False


@pytest.mark.parametrize("probe", [_probe([NV24]), _probe([AMD24], cuda=""), _probe([NV16]),
                                   _probe([NV8]), _probe([], cuda="")])
def test_switch_off_leaves_the_plain_pick_alone(probe, tmp_path):
    pl = recipes.plan(probe, recipes.load_catalog(), str(tmp_path))
    assert pl["model"]["id"] != GID
    assert recipes.load_catalog()["llama_cpp"]["tag"] in pl["server_dir"]


def test_switch_on_picks_glimmer_on_a_card_it_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(recipes, "GLIMMER_DEFAULT_WHEN_IT_FITS", True)
    pl = recipes.plan(_probe([NV24]), recipes.load_catalog(), str(tmp_path))
    assert pl["model"]["id"] == GID
    assert os.path.basename(pl["server_dir"]) == "b12973-cuda-13.5"
    assert all("/b12973/" in f["url"] for f in pl["backend_files"])
    amd = recipes.plan(_probe([AMD24], cuda=""), recipes.load_catalog(), str(tmp_path / "amd"))
    assert amd["model"]["id"] == GID and amd["variant"] == "vulkan"


@pytest.mark.parametrize("probe", [_probe([NV16]), _probe([NV8]), _probe([], cuda=""),
                                   _probe([NV24], ram_mb=8192)])
def test_switch_on_changes_nothing_where_glimmer_does_not_fit(probe, tmp_path, monkeypatch):
    off = recipes.plan(probe, recipes.load_catalog(), str(tmp_path / "off"))
    monkeypatch.setattr(recipes, "GLIMMER_DEFAULT_WHEN_IT_FITS", True)
    on = recipes.plan(probe, recipes.load_catalog(), str(tmp_path / "on"))
    assert on["model"]["id"] == off["model"]["id"] != GID
    assert os.path.basename(on["server_dir"]) == os.path.basename(off["server_dir"])


def test_switch_on_never_overrides_a_cpu_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(recipes, "GLIMMER_DEFAULT_WHEN_IT_FITS", True)
    pl = recipes.plan(_probe([NV24]), recipes.load_catalog(), str(tmp_path), variant="cpu")
    assert pl["model"]["id"] != GID


# ── plan: its own build, beside the others ──────────────────────────────────

def test_glimmer_by_id_gets_its_own_build(tmp_path):
    cat = recipes.load_catalog()
    pl = recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=GID)
    assert os.path.basename(pl["server_dir"]) == "b12973-cuda-13.5"
    assert not pl["warnings"]
    old = recipes.plan(_probe([NV24], cuda="12.6"), cat, str(tmp_path), model_id=GID)
    assert os.path.basename(old["server_dir"]) == "b12973-cuda-12.4"
    vk = recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=GID, variant="vulkan")
    assert os.path.basename(vk["server_dir"]) == "b12973-vulkan"
    # Every other install keeps the catalog-wide build.
    generic = recipes.plan(_probe([NV24]), cat, str(tmp_path))
    assert cat["llama_cpp"]["tag"] in generic["server_dir"]
    with pytest.raises(ValueError, match="unknown backend variant"):
        recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=GID, variant="cuda-99")


def test_glimmer_on_a_small_card_is_warned_about(tmp_path):
    pl = recipes.plan(_probe([NV8]), recipes.load_catalog(), str(tmp_path), model_id=GID)
    assert any("video memory" in w for w in pl["warnings"])


def test_glimmer_is_installed_on_its_own(tmp_path):
    with pytest.raises(ValueError, match="on its own"):
        recipes.plan(_probe([NV24]), recipes.load_catalog(), str(tmp_path),
                     model_id=[GID, "qwen3.5-9b-q4km"])


def test_an_older_profile_build_is_refused(tmp_path):
    cat = copy.deepcopy(recipes.load_catalog())
    cat.setdefault("profiles", {})["old"] = {"label": "x", "models": [{"id": GID}],
                                             "llama_cpp": copy.deepcopy(cat["llama_cpp"])}
    with pytest.raises(ValueError, match=f"needs llama.cpp {_glimmer(cat)['min_llama_cpp']}"):
        recipes.plan(_probe([NV24]), cat, str(tmp_path), profile_id="old")


def test_config_entry_points_only_glimmer_at_its_build(tmp_path):
    cat = recipes.load_catalog()
    first = recipes.plan(_probe([NV8]), cat, str(tmp_path))          # the 9B, catalog-wide build
    recipes.write_config(first)
    before = json.loads((tmp_path / "llama_cpp_config.json").read_text(encoding="utf-8"))
    pl = recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=GID)
    recipes.write_config(pl)
    cfg = json.loads((tmp_path / "llama_cpp_config.json").read_text(encoding="utf-8"))
    assert cfg["server_path"] == before["server_path"]
    for mid, entry in before["models"].items():
        assert cfg["models"][mid] == entry                         # untouched
    g = cfg["models"][GID]
    assert "/runtime/llama.cpp/b12973-cuda-13.5/llama-server.exe" in g["server_path"]
    assert g["path"].endswith("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    assert g["extra_flags"][g["extra_flags"].index("-ub") + 1] == "64"
    assert g["reasoning_off_level"] == "low" and g["reasoning_always"] is True
    assert g["num_ctx"] == _glimmer(cat)["num_ctx"]
    assert "b12973" in g["_comment"]


def test_the_engine_reads_the_entry_the_installer_writes(tmp_path):
    from core.engine_llama_cpp import LlamaCppEngine
    pl = recipes.plan(_probe([NV24]), recipes.load_catalog(), str(tmp_path), model_id=GID)
    entry = recipes.config_entry(pl, pl["models"][0])
    eng = LlamaCppEngine(GID, entry)
    assert eng._effort_off() == "low"
    assert eng.keep_reasoning is True and eng.native_tools is True


def test_install_again_repeats_the_glimmer_install(tmp_path):
    cat = recipes.load_catalog()
    pl = recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=GID)
    recipes.save_state(pl)
    args = recipes.rerun_args(str(tmp_path), cat)
    assert args == ["--model", GID]
    again = recipes.plan(_probe([NV24]), cat, str(tmp_path), model_id=[GID])
    assert again["server_dir"] == pl["server_dir"]


def test_uninstall_lists_the_glimmer_file(tmp_path):
    from installer import uninstall
    cat = recipes.load_catalog()
    path = os.path.join(str(tmp_path), "models", "gguf", _glimmer(cat)["file"])
    os.makedirs(os.path.dirname(path))
    with open(path, "wb") as f:
        f.write(b"\0" * 4)
    listed = [i["path"] for i in uninstall.plan(str(tmp_path), cat)["items"]]
    assert path in listed
