"""Model registry: configurations replace hardcoded model tables."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from evalflow import experiments as exp
from evalflow import registry
from evalflow.server import ready

DIR = Path("configs/models")
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
OPTIONAL_FILES = ["special_tokens_map.json"]


def base_yml():
    return yaml.safe_load(Path("configs/pythia_arc_easy.yaml").read_bytes())


def extra_yml():
    return yaml.safe_load(Path("configs/v2.yaml").read_bytes())


def test_registered_models_match_frozen_protocol():
    assert set(registry.models) == {
        "410m", "2.8b", "smol", "qwen3-1.7b", "qwen3-4b",
    }
    assert registry.models["410m"] == dict(
        sorted(base_yml()["revisions"].items(), key=lambda x: int(x[0][4:]))
    )
    assert registry.models["2.8b"] == registry.core.LARGE
    assert registry.models["smol"] == extra_yml()["revisions"]
    assert registry.models["qwen3-1.7b"] == {
        "step0": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    }


def test_stage_order_is_declared_order():
    assert list(registry.models["410m"]) == ["step10000", "step50000", "step143000"]
    assert list(registry.models["2.8b"]) == ["step10000", "step50000", "step143000"]
    assert list(registry.models["smol"]) == [
        "step-125000",
        "step-2500000",
        "step-5125000",
    ]


def test_specs_declare_capabilities():
    assert registry.SPECS["410m"]["arch"] == "gpt_neox"
    assert registry.SPECS["2.8b"]["arch"] == "gpt_neox"
    assert registry.SPECS["smol"]["arch"] == "llama"
    assert registry.SPECS["qwen3-1.7b"]["arch"] == "qwen3"
    assert registry.SPECS["410m"]["dtypes"] == ["float16", "float32"]
    assert registry.SPECS["2.8b"]["dtypes"] == ["float16"]
    assert registry.SPECS["smol"]["dtypes"] == ["float16"]
    assert registry.SPECS["qwen3-1.7b"]["dtypes"] == ["float16"]
    assert registry.size_check("smol") == ("model.safetensors", 3422777952)
    assert registry.size_check("410m") is None
    assert registry.size_check("2.8b") is None
    assert registry.tokenizer_path("smol") is None
    assert registry.tokenizer_path("2.8b") == registry.tokenizer_path("410m")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "CACHE", tmp_path)
    return tmp_path


def test_resources_resolve_legacy_paths(cache):
    path, w = registry.resources("410m", "step50000")
    assert path == cache / registry.models["410m"]["step50000"]
    assert w == {"model.safetensors": base_yml()["weight_sha256"]["step50000"]}
    path, w = registry.resources("2.8b", "step143000")
    assert path == cache / registry.models["2.8b"]["step143000"] / "original"
    assert w == registry.core.WEIGHTS["step143000"]
    with pytest.raises(KeyError):
        registry.resources("410m", "step999")


def test_resources_require_source_manifest_for_smol(cache):
    rev = registry.models["smol"]["step-125000"]
    (cache / rev).mkdir(parents=True)
    with pytest.raises(Exception):
        registry.resources("smol", "step-125000")
    (cache / rev / "source.json").write_bytes(
        json.dumps({"sha": "wrong"}).encode()
    )
    with pytest.raises(ValueError):
        registry.resources("smol", "step-125000")
    (cache / rev / "source.json").write_bytes(
        json.dumps({"sha": rev}).encode()
    )
    path, w = registry.resources("smol", "step-125000")
    assert path == cache / rev
    assert w == {"model.safetensors": extra_yml()["weight_sha256"]["step-125000"]}


def seed_cache(cache, specs):
    for m, s in (("410m", "step143000"), ("smol", "step-125000")):
        if specs[m].get("source_manifest"):
            rev = registry.models[m][s]
            (cache / rev).mkdir(parents=True, exist_ok=True)
            (cache / rev / "source.json").write_bytes(
                json.dumps({"sha": rev}).encode()
            )
        path, w = registry.resources(m, s)
        path.mkdir(parents=True, exist_ok=True)
        for f in [*FILES, *OPTIONAL_FILES, *w]:
            (path / f).write_bytes(b"x")


def test_ready_honors_declared_size_check(cache, monkeypatch):
    specs = copy.deepcopy(registry.SPECS)
    specs["smol"]["size_check"]["bytes"] = 1
    monkeypatch.setattr(registry, "SPECS", specs)
    seed_cache(cache, specs)
    smol = cache / registry.models["smol"]["step-125000"]
    assert ready("smol", "step-125000") is True
    (smol / "model.safetensors").write_bytes(b"xy")
    assert ready("smol", "step-125000") is False
    assert ready("410m", "step143000") is True
    assert ready("2.8b", "step10000") is False
    assert ready("ghost", "step10000") is False


def valid_spec(mid):
    return {
        "id": mid,
        "name": "Demo " + mid,
        "repo": "local/" + mid,
        "arch": "llama",
        "dtypes": ["float16"],
        "steps": {
            "step0": {"revision": "a" * 40, "files": {"model.safetensors": "b" * 64}}
        },
    }


def drop(root, *path):
    value = copy.deepcopy(root)
    for key in path[:-1]:
        value = value[key]
    del value[path[-1]]
    return value


def test_load_specs_rejects_invalid(tmp_path):
    cases = {
        "id-mismatch": dict(valid_spec("a"), id="b"),
        "missing-name": drop(valid_spec("a"), "name"),
        "missing-arch": drop(valid_spec("a"), "arch"),
        "bad-arch": dict(valid_spec("a"), arch=""),
        "bad-dtypes": dict(valid_spec("a"), dtypes=["float64"]),
        "empty-dtypes": dict(valid_spec("a"), dtypes=[]),
        "bad-subdir": dict(valid_spec("a"), subdir="../escape"),
        "bad-source-manifest": dict(valid_spec("a"), source_manifest="yes"),
        "bad-size-check": dict(valid_spec("a"), size_check={"file": "x", "bytes": -1}),
        "size-check-unknown-file": dict(
            valid_spec("a"), size_check={"file": "other.bin", "bytes": 1}
        ),
        "no-steps": drop(valid_spec("a"), "steps"),
        "bad-revision": dict(
            valid_spec("a"),
            steps={"step0": {"revision": "zz", "files": {"m": "b" * 64}}},
        ),
        "bad-sha": dict(
            valid_spec("a"),
            steps={"step0": {"revision": "a" * 40, "files": {"m": "nothex"}}},
        ),
        "path-in-filename": dict(
            valid_spec("a"),
            steps={"step0": {"revision": "a" * 40, "files": {"../m": "b" * 64}}},
        ),
        "missing-files": dict(
            valid_spec("a"), steps={"step0": {"revision": "a" * 40}}
        ),
        "bad-tokenizer-model": dict(
            valid_spec("a"), tokenizer={"model": "ghost", "step": "step0"}
        ),
        "bad-tokenizer-step": dict(
            valid_spec("a"), tokenizer={"model": "a", "step": "stepX"}
        ),
    }
    for name, spec in cases.items():
        (tmp_path / "a.yaml").write_bytes(yaml.safe_dump(spec).encode())
        with pytest.raises(ValueError):
            registry.load_specs(tmp_path)
        (tmp_path / "a.yaml").unlink()
    with pytest.raises(ValueError, match="No model registered"):
        registry.load_specs(tmp_path)


def test_load_specs_rejects_malformed_yaml(tmp_path):
    files = [
        b"",
        b"- just\n- a\nlist\n",
        b"id: [unclosed\n",
        (
            b"id: a\nname: A\nrepo: local/a\narch: llama\ndtypes: [float16]\n"
            b"steps:\n  step0:\n    revision: " + b"a" * 40 + b"\n"
            b"    files: {m: " + b"b" * 64 + b"}\n"
            b"steps:\n  step1:\n    revision: " + b"a" * 40 + b"\n"
            b"    files: {m: " + b"b" * 64 + b"}\n"
        ),
    ]
    for body in files:
        (tmp_path / "b.yaml").write_bytes(body)
        with pytest.raises(ValueError, match="b.yaml"):
            registry.load_specs(tmp_path)
        (tmp_path / "b.yaml").unlink()


def test_load_specs_rejects_sloppy_entries(tmp_path):
    steps = {
        "step10000": {"revision": "a" * 40, "files": {"m.bin": "b" * 64}},
        "step50000": {"revision": "c" * 40, "files": {"m.bin": "d" * 64}},
    }
    cases = {
        "absolute-subdir": dict(valid_spec("a"), subdir="D:/escape"),
        "drive-letter-subdir": dict(valid_spec("a"), subdir="C:\\escape"),
        "unknown-top-key": dict(valid_spec("a"), size_chek={"file": "m.bin"}),
        "unknown-step-key": dict(
            valid_spec("a"),
            steps={"step0": {"revision": "a" * 40, "files": {"m": "b" * 64}, "sha": "x"}},
        ),
        "unknown-tokenizer-key": dict(
            valid_spec("a"), tokenizer={"model": "a", "step": "step0", "extra": 1}
        ),
        "unknown-size-key": dict(
            valid_spec("a"), size_check={"file": "m.bin", "bytes": 1, "extra": 2}
        ),
    }
    for name, spec in cases.items():
        (tmp_path / "a.yaml").write_bytes(yaml.safe_dump(spec).encode())
        with pytest.raises(ValueError):
            registry.load_specs(tmp_path)
        (tmp_path / "a.yaml").unlink()
    reversed_spec = dict(valid_spec("a"), steps=dict(reversed(list(steps.items()))))
    (tmp_path / "a.yaml").write_bytes(
        yaml.safe_dump(reversed_spec, sort_keys=False).encode()
    )
    with pytest.raises(ValueError, match="increasing"):
        registry.load_specs(tmp_path)


def test_tokenizer_path_applies_referenced_subdir(tmp_path, monkeypatch):
    specs = copy.deepcopy(registry.SPECS)
    monkeypatch.setattr(registry, "CACHE", tmp_path)
    rev = tmp_path / specs["410m"]["steps"]["step143000"]["revision"]
    assert registry.tokenizer_path("2.8b") == rev
    specs["410m"]["subdir"] = "original"
    monkeypatch.setattr(registry, "SPECS", specs)
    assert registry.tokenizer_path("2.8b") == rev / "original"
    spec = valid_spec("a")
    spec["tokenizer"] = {"model": "a", "step": "step0"}
    (tmp_path / "a.yaml").write_bytes(yaml.safe_dump(spec).encode())
    specs = registry.load_specs(tmp_path)
    assert specs["a"]["tokenizer"] == {"model": "a", "step": "step0"}


def test_new_registration_requires_no_source_change(tmp_path):
    for name in ("410m", "2.8b", "smol"):
        (tmp_path / f"{name}.yaml").write_bytes((DIR / f"{name}.yaml").read_bytes())
    spec = valid_spec("demo")
    spec["tokenizer"] = {"model": "410m", "step": "step143000"}
    (tmp_path / "demo.yaml").write_bytes(yaml.safe_dump(spec).encode())
    specs = registry.load_specs(tmp_path)
    assert set(specs) == {"410m", "2.8b", "smol", "demo"}
    assert specs["demo"]["steps"]["step0"]["revision"] == "a" * 40


def test_meta_files_treat_special_tokens_map_as_optional(cache):
    """Qwen3-style repos ship without special_tokens_map.json; that must pass."""
    path, w = registry.resources("410m", "step143000")
    path.mkdir(parents=True, exist_ok=True)
    for f in [*FILES, *w]:
        (path / f).write_bytes(b"x")
    assert registry.meta_files(path) == [*FILES]
    (path / "special_tokens_map.json").write_bytes(b"{}")
    assert registry.meta_files(path) == [*FILES, "special_tokens_map.json"]


def test_design_accepts_single_stage(tmp_path, monkeypatch):
    """A final-release model with one stage must be designable for experiments."""
    spec = valid_spec("demo")
    monkeypatch.setattr(registry, "SPECS", {"demo": spec})
    monkeypatch.setattr(registry, "models", {"demo": {"step0": "a" * 40}})
    plan = exp.design("demo", "arc_easy", ["step0"], 22)
    assert plan["runs"] == [["demo", "step0", "arc_easy"]]
    assert plan["total"] == 22
    with pytest.raises(ValueError):
        exp.design("demo", "arc_easy", ["step0", "step1"], 22)


def test_design_precision_follows_registry():
    exp.design(
        "410m", "arc_easy", list(registry.models["410m"]), 22, dtype="float32"
    )
    exp.design("smol", "arc_easy", list(registry.models["smol"]), 22)
    with pytest.raises(ValueError):
        exp.design(
            "2.8b", "arc_easy", list(registry.models["2.8b"]), 22, dtype="float32"
        )
    with pytest.raises(ValueError):
        exp.design(
            "410m", "arc_easy", list(registry.models["410m"]), 22, dtype="bfloat16"
        )
