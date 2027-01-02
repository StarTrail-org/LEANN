"""Regression tests for the ChatGPT reader that `leann index-chatgpt` and `apps.chatgpt_rag` run."""

import json
import zipfile

import pytest

from apps.chatgpt_data.chatgpt_reader import ChatGPTReader


def _node(node_id, parent, role, parts, content_type="text", recipient="all"):
    return {
        "id": node_id,
        "parent": parent,
        "message": {
            "author": {"role": role},
            "recipient": recipient,
            "create_time": 1764583200.5,
            "content": {"content_type": content_type, "parts": parts},
        },
    }


def _conversation(title, *nodes, current_node=None):
    """A conversation as an official export writes it to chat.html and conversations.json."""
    return {
        "title": title,
        "create_time": 1764583200.5,
        "mapping": {
            "root": {"id": "root", "message": None, "parent": None},
            **{node["id"]: node for node in nodes},
        },
        "current_node": current_node or nodes[-1]["id"],
    }


EXPORT = [
    _conversation(
        "Python dicts",
        _node("q", "root", "user", ["How do I merge two dicts?"]),
        _node("a", "q", "assistant", ["Use the | operator."]),
    ),
    _conversation("Zebras", _node("q", "root", "user", ["Why do zebras have </div> stripes?"])),
]


def _page(data):
    """The parts of an official chat.html that matter: its script renders into an empty body."""
    return f"""<html>
  <head>
    <title>ChatGPT Data Export</title>
    <script>
      var jsonData = {json.dumps(data)};
      window.onload = function() {{ var root = document.getElementById("root"); }}
    </script>
  </head>
  <body>
    <div id="root"></div>
  </body>
</html>"""


def _load(tmp_path, html, **reader_kwargs):
    export = tmp_path / "chat.html"
    export.write_text(html, encoding="utf-8")
    return ChatGPTReader(**reader_kwargs).load_data(str(export))


def test_official_export_loads_every_conversation(tmp_path):
    docs = _load(tmp_path, _page(EXPORT))

    assert [doc.metadata["title"] for doc in docs] == ["Python dicts", "Zebras"]
    assert docs[0].metadata["timestamp"] == "2025-12-01T10:00:00+00:00"
    assert docs[0].metadata["message_count"] == 2
    question = docs[0].text.index("[You] (2025-12-01T10:00:00+00:00): How do I merge two dicts?")
    answer = docs[0].text.index("[ChatGPT] (2025-12-01T10:00:00+00:00): Use the | operator.")
    assert question < answer


def test_official_export_zip(tmp_path):
    export = tmp_path / "export.zip"
    with zipfile.ZipFile(export, "w") as archive:
        archive.writestr("conversations.json", json.dumps(EXPORT))
        archive.writestr("chat.html", _page(EXPORT))

    docs = ChatGPTReader().load_data(str(export))

    assert [doc.metadata["title"] for doc in docs] == ["Python dicts", "Zebras"]


def test_separate_messages_keep_their_own_role(tmp_path):
    docs = _load(tmp_path, _page(EXPORT), concatenate_conversations=False)

    assert [doc.metadata["role"] for doc in docs] == ["user", "assistant", "user"]


def test_only_the_current_branch_and_its_text_are_indexed(tmp_path):
    conversation = _conversation(
        "Branches",
        _node("s", "root", "system", ["hidden prompt"]),
        _node("old", "s", "user", ["first wording"]),
        _node("q", "s", "user", [{"content_type": "image_asset_pointer"}, "final wording"]),
        _node("call", "q", "assistant", ["tool call"], content_type="code"),
        _node("result", "call", "tool", ["tool output"]),
        _node("image", "result", "assistant", ["image prompt"], recipient="dalle.text2im"),
        _node("a", "image", "assistant", ["answer"]),
        current_node="a",
    )
    conversation["mapping"]["q"]["message"]["content"]["content_type"] = "multimodal_text"

    docs = _load(tmp_path, _page([conversation]))

    assert docs[0].metadata["message_count"] == 2
    assert "final wording" in docs[0].text
    assert "answer" in docs[0].text
    for hidden in (
        "hidden prompt",
        "first wording",
        "image_asset",
        "tool call",
        "tool output",
        "image prompt",
    ):
        assert hidden not in docs[0].text


@pytest.mark.parametrize(
    "data", [[], [_conversation("Image", _node("q", "root", "user", [{"asset_pointer": "x"}]))]]
)
def test_official_export_without_text_gives_no_documents(tmp_path, data):
    assert _load(tmp_path, _page(data)) == []


def test_circular_parent_links_do_not_hang(tmp_path):
    loop = _conversation(
        "Loop", _node("q", "a", "user", ["Hi"]), _node("a", "q", "assistant", ["Hello"])
    )

    docs = _load(tmp_path, _page([loop]))

    assert docs[0].metadata["message_count"] == 2


def test_page_with_rendered_messages_still_loads(tmp_path):
    html = """<div class="conversation"><h4>Saved page</h4>
    <pre class="message user">A rendered question about var jsonData = []</pre></div>"""
    docs = _load(tmp_path, html)

    assert "[You]: A rendered question" in docs[0].text
