"""An index updated by another process must not break an open PassageManager silently."""

import json
import pickle
from pathlib import Path

import pytest
from leann.api import LeannBuilder, PassageManager


def _write_passages(directory: Path, texts: dict[str, str]) -> tuple[Path, Path, dict[str, int]]:
    passages_file = directory / "demo.leann.passages.jsonl"
    offset_file = directory / "demo.leann.passages.idx"
    offsets: dict[str, int] = {}
    with passages_file.open("w", encoding="utf-8") as f:
        for passage_id, text in texts.items():
            offsets[passage_id] = f.tell()
            f.write(json.dumps({"id": passage_id, "text": text}, ensure_ascii=False) + "\n")
    offset_file.write_bytes(pickle.dumps(offsets))
    return passages_file, offset_file, offsets


def _open(passages_file: Path, offset_file: Path) -> PassageManager:
    return PassageManager(
        [{"type": "jsonl", "path": str(passages_file), "index_path": str(offset_file)}]
    )


@pytest.mark.parametrize(
    "texts",
    [
        pytest.param({"a": "first", "b": "a longer second", "c": "third"}, id="inside-a-line"),
        pytest.param({"a": "あa", "b": "いいいいいいいいいいい", "c": "う"}, id="inside-a-char"),
        pytest.param({"a": "text 1", "b": "text 2", "c": "text 3"}, id="on-another-passage"),
    ],
)
def test_removed_passage_moves_the_others(tmp_path: Path, texts: dict[str, str]) -> None:
    passages_file, offset_file, offsets = _write_passages(tmp_path, texts)
    passages = _open(passages_file, offset_file)
    assert passages.get_passage("b")["text"] == texts["b"]

    del offsets["a"]
    LeannBuilder._compact_passages(passages_file, offset_file, offsets)

    for passage_id in ("b", "c"):
        with pytest.raises(RuntimeError, match="new LeannSearcher"):
            passages.get_passage(passage_id)
    assert _open(passages_file, offset_file).get_passage("b")["text"] == texts["b"]


def test_passages_before_the_change_stay_readable(tmp_path: Path) -> None:
    texts = {"a": "first", "b": "a longer second", "c": "third"}
    passages_file, offset_file, _ = _write_passages(tmp_path, texts)
    passages = _open(passages_file, offset_file)

    _write_passages(tmp_path, {"a": "first", "c": "third", "d": "appended"})

    assert passages.get_passage("a")["text"] == "first"
    with pytest.raises(RuntimeError, match="new LeannSearcher"):
        passages.get_passage("c")


def test_unknown_passage_is_still_a_key_error(tmp_path: Path) -> None:
    passages_file, offset_file, _ = _write_passages(tmp_path, {"a": "first"})

    with pytest.raises(KeyError, match="missing"):
        _open(passages_file, offset_file).get_passage("missing")
