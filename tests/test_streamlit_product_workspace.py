import argparse
import sys
from pathlib import Path

import pytest

APP_DIRECTORY = str(Path(__file__).resolve().parents[1] / "apps" / "streamlit_demo")
sys.path.insert(0, APP_DIRECTORY)
try:
    from product_workspace import (
        connector_argument_values_to_argv,
        delete_index_artifacts,
        discover_indexes,
        find_source_files,
        missing_required_connector_arguments,
        normalize_index_name,
    )
finally:
    sys.path.remove(APP_DIRECTORY)


def test_normalize_index_name_prevents_path_traversal():
    assert normalize_index_name(r"..\Private Notes") == "private-notes"

    with pytest.raises(ValueError, match="index name"):
        normalize_index_name(" ../ ")


def test_find_source_files_skips_generated_folders(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / ".leann").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("guide", encoding="utf-8")
    (tmp_path / ".git" / "tracked.py").write_text("ignored", encoding="utf-8")
    (tmp_path / "node_modules" / "package.js").write_text("ignored", encoding="utf-8")
    (tmp_path / ".leann" / "index.py").write_text("ignored", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"ignored")

    files = find_source_files(tmp_path, {".md", ".py", ".js"})

    assert [path.relative_to(tmp_path).as_posix() for path in files] == ["docs/guide.md"]


def test_discover_and_delete_index_artifacts(tmp_path):
    index_root = tmp_path / "indexes"
    index_root.mkdir()
    index_path = index_root / "notes"
    Path(f"{index_path}.index").write_bytes(b"index")
    Path(f"{index_path}.meta.json").write_text(
        '{"backend_name":"hnsw","embedding_model":"model","passage_count":42}',
        encoding="utf-8",
    )
    Path(f"{index_path}.passages.jsonl").write_text("{}", encoding="utf-8")

    indexes, errors = discover_indexes(index_root)

    assert errors == []
    assert len(indexes) == 1
    assert indexes[0].name == "notes"
    assert indexes[0].passage_count == 42
    assert len(delete_index_artifacts(index_root, index_path)) == 3
    assert not Path(f"{index_path}.index").exists()


def test_discover_does_not_treat_passage_source_files_as_passage_count(tmp_path):
    index_root = tmp_path / "indexes"
    index_root.mkdir()
    index_path = index_root / "notes"
    Path(f"{index_path}.index").write_bytes(b"index")
    Path(f"{index_path}.meta.json").write_text(
        '{"backend_name":"hnsw","passage_sources":[{"path":"notes.jsonl"}]}',
        encoding="utf-8",
    )

    indexes, errors = discover_indexes(index_root)

    assert errors == []
    assert indexes[0].passage_count is None


def test_delete_index_artifacts_removes_only_empty_nested_directories(tmp_path):
    index_root = tmp_path / "indexes"
    nested = index_root / "connector-name"
    nested.mkdir(parents=True)
    index_path = nested / "notes.leann"
    Path(f"{index_path}.index").write_bytes(b"index")
    Path(f"{index_path}.meta.json").write_text("{}", encoding="utf-8")
    (nested / "keep.txt").write_text("keep", encoding="utf-8")

    delete_index_artifacts(index_root, index_path)

    assert nested.is_dir()
    (nested / "keep.txt").unlink()
    delete_index_artifacts(index_root, index_path)
    assert not nested.exists()


def test_delete_index_artifacts_rejects_paths_outside_storage(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        delete_index_artifacts(tmp_path / "indexes", tmp_path / "outside" / "notes")


def test_connector_arguments_encode_lists_flags_and_required_fields():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcp-server", required=True)
    parser.add_argument("--channels", nargs="+")
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--no-cache", action="store_false", dest="cache", default=True)
    parser.add_argument("--force-rebuild", action="store_true")
    values = {
        "mcp_server": "slack-mcp-server",
        "channels": ["general", "random"],
        "enabled": True,
        "cache": False,
        "force_rebuild": True,
    }

    argv = connector_argument_values_to_argv(parser, values)
    args = parser.parse_args(argv)

    assert args.mcp_server == "slack-mcp-server"
    assert args.channels == ["general", "random"]
    assert args.enabled is True
    assert args.cache is False
    assert args.force_rebuild is False
    assert missing_required_connector_arguments(parser, {"mcp_server": ""}) == ["--mcp-server"]


def test_document_connector_loads_through_the_shared_interface(monkeypatch):
    monkeypatch.syspath_prepend(APP_DIRECTORY)
    from product_ui import _load_connector
    from product_workspace import CONNECTORS

    connector = _load_connector(CONNECTORS[0])

    assert connector.name
    assert isinstance(connector.parser, argparse.ArgumentParser)
    assert callable(connector.load_data)
    assert callable(connector.build_index)


def test_product_app_navigation_renders_every_page(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(APP_DIRECTORY)
    app_file = Path(APP_DIRECTORY) / "product_app.py"
    pages = (
        "Home",
        "Indexes",
        "Build",
        "Model evaluation",
        "Search",
        "Chat",
        "Evaluator walkthrough",
    )
    app = AppTest.from_file(str(app_file), default_timeout=30).run()

    assert not app.exception
    for page in pages:
        next(widget for widget in app.radio if widget.label == "Workspace").set_value(page)
        app.run()
        assert not app.exception, (page, [exception.message for exception in app.exception])


def test_home_shortcut_opens_the_selected_workspace_page(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(APP_DIRECTORY)
    app_file = Path(APP_DIRECTORY) / "product_app.py"
    app = AppTest.from_file(str(app_file), default_timeout=30).run()

    app.button(key="home_build_index").click()
    app.run()

    assert not app.exception
    assert next(widget for widget in app.radio if widget.label == "Workspace").value == "Build"
    assert any("Build an index" in item.value for item in app.title)


def test_external_embedding_requires_consent_before_indexing(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(APP_DIRECTORY)
    source = tmp_path / "private.md"
    source.write_text("Private source text.", encoding="utf-8")
    index_root = tmp_path / "indexes"
    app_file = Path(APP_DIRECTORY) / "product_app.py"
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    next(widget for widget in app.radio if widget.label == "Workspace").set_value("Build")
    app.run()
    app.text_input(key="product_index_root").set_value(str(index_root))
    app.text_area(key="product_source_paths").set_value(str(source))
    app.selectbox(key="product_embedding_mode").set_value("openai")
    app.run()
    next(widget for widget in app.text_input if widget.label == "Index name").set_value(
        "private-notes"
    )
    app.button(key="product_build_index").click()
    app.run()

    assert any("Consent is required" in item.value for item in app.error)
    assert not index_root.joinpath("private-notes.index").exists()
