import argparse
import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).parents[1]


def _stub_module(monkeypatch, name: str, **attrs: Any) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def wechat_rag(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    # load_data() needs neither the index machinery nor llama-index itself.
    _stub_module(monkeypatch, "base_rag_example", BaseRAGExample=object)
    try:
        import llama_index.core  # noqa: F401
    except ModuleNotFoundError:
        _stub_module(monkeypatch, "llama_index")
        _stub_module(monkeypatch, "llama_index.core", Document=object)
        _stub_module(monkeypatch, "llama_index.core.readers")
        _stub_module(monkeypatch, "llama_index.core.readers.base", BaseReader=object)

    spec = importlib.util.spec_from_file_location(
        "apps.wechat_rag_under_test", REPO_ROOT / "apps/wechat_rag.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "force_export,expected_exports,expected_dir",
    [(False, [], "wechat_export"), (True, ["fresh"], "fresh")],
)
def test_force_export_controls_reuse_of_existing_exports(
    wechat_rag, monkeypatch, tmp_path, force_export, expected_exports, expected_dir
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "wechat_export").mkdir()
    (tmp_path / "wechat_export" / "Alice.json").write_text("[]")

    exported, loaded = [], []

    def fake_export(self, export_dir):
        exported.append(export_dir)
        return Path(export_dir)

    def fake_load(self, **kwargs):
        loaded.append(kwargs["wechat_export_dir"])
        return []

    reader = wechat_rag.WeChatHistoryReader
    monkeypatch.setattr(reader, "export_wechat_chat_history", fake_export)
    monkeypatch.setattr(reader, "load_data", fake_load)
    args = argparse.Namespace(
        export_dir="fresh",
        force_export=force_export,
        max_items=-1,
        chunk_size=192,
        chunk_overlap=64,
    )

    asyncio.run(wechat_rag.WeChatRAG.load_data(object.__new__(wechat_rag.WeChatRAG), args))

    assert exported == expected_exports
    assert loaded == [expected_dir]


@pytest.mark.parametrize(
    "argv,expected_exports,expected_dirs",
    [
        ([], [], ["wechat_export", "wechat_export_direct"]),
        (["--export-dir", "mine"], [], ["mine"]),
        (["--export-dir", "./wechat_export_direct"], [], ["wechat_export_direct"]),
        (["--export-dir", "mine", "--force-export"], ["mine"], ["mine"]),
        (["--force-export"], ["./wechat_export"], ["wechat_export"]),
    ],
)
def test_export_dir_selects_the_exports_to_load(
    wechat_rag, monkeypatch, tmp_path, argv, expected_exports, expected_dirs
):
    monkeypatch.chdir(tmp_path)
    for name in ["wechat_export", "wechat_export_direct", "mine"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "Alice.json").write_text("[]")

    exported, loaded = [], []

    def fake_export(self, export_dir):
        exported.append(export_dir)
        return Path(export_dir)

    def fake_load(self, **kwargs):
        loaded.append(kwargs["wechat_export_dir"])
        return []

    reader = wechat_rag.WeChatHistoryReader
    monkeypatch.setattr(reader, "export_wechat_chat_history", fake_export)
    monkeypatch.setattr(reader, "load_data", fake_load)
    rag = object.__new__(wechat_rag.WeChatRAG)
    parser = argparse.ArgumentParser()
    rag._add_specific_arguments(parser)
    args = parser.parse_args(argv)
    args.max_items = -1

    asyncio.run(wechat_rag.WeChatRAG.load_data(rag, args))

    assert exported == expected_exports
    assert loaded == expected_dirs
