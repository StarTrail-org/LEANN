"""Latin-1 / Windows-1252 text files keep their accented characters (issue #483).

`leann build` used to load .txt/.md/code files through llama-index's
SimpleDirectoryReader standard read, which decodes with errors="ignore":
bytes that are not valid UTF-8 were silently dropped ("crème brûlée"
became "crme brle"). Plain-text extensions are now read through
FallbackTextReader, which falls back to cp1252 with a one-line warning.

Offline: no network, no model downloads.
"""

from codecs import BOM_UTF8, BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_LE

import pytest
from leann.cli import LeannCLI, _build_text_file_extractor
from leann.readers import FallbackTextReader
from llama_index.core import SimpleDirectoryReader

TEXT = "Recette: crème brûlée à la façon de Grand-mère.\n"


def _load(tmp_path, name, raw, capsys):
    path = tmp_path / name
    path.write_bytes(raw)
    docs = SimpleDirectoryReader(
        str(tmp_path),
        encoding="utf-8",
        required_exts=[path.suffix],
        file_extractor=_build_text_file_extractor(),
        filename_as_id=True,
    ).load_data()
    assert len(docs) == 1
    return docs[0], capsys.readouterr().out


def test_latin1_txt_preserves_accents_and_warns(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", TEXT.encode("latin-1"), capsys)
    assert doc.text == TEXT
    assert "crème brûlée" in doc.text
    assert "not valid UTF-8" in out
    assert "recette.txt" in out
    assert doc.metadata.get("file_path", "").endswith("recette.txt")


def test_utf8_file_loads_byte_identically_without_warning(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", TEXT.encode("utf-8"), capsys)
    assert doc.text == TEXT
    assert "not valid UTF-8" not in out


def test_latin1_markdown_preserves_accents(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.md", TEXT.encode("latin-1"), capsys)
    assert doc.text == TEXT
    assert "crème brûlée" in doc.text
    assert "recette.md" in out


def test_fallback_reader_never_raises_on_undecodable_bytes(tmp_path, capsys):
    # 0x81 is undefined in cp1252 and invalid on its own in UTF-8.
    path = tmp_path / "odd.bin.txt"
    path.write_bytes(b"a\x81b")
    docs = FallbackTextReader().load_data(path)
    assert len(docs) == 1
    assert docs[0].text == "a\ufffdb"
    assert "not valid UTF-8" in capsys.readouterr().out


def test_fallback_reader_decodes_cp1252_punctuation(tmp_path):
    path = tmp_path / "quotes.txt"
    path.write_bytes(b"\x93hi\x94")  # cp1252 smart quotes, invalid UTF-8
    docs = FallbackTextReader().load_data(path)
    assert docs[0].text == "\u201chi\u201d"


def test_text_file_extractor_covers_plain_text_extensions():
    extractor = _build_text_file_extractor()
    for ext in (".txt", ".md", ".py", ".json", ".yaml", ".html", ".sh"):
        assert ext in extractor
        assert isinstance(extractor[ext], FallbackTextReader)


def test_utf16le_with_bom_decodes_as_utf16(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", BOM_UTF16_LE + TEXT.encode("utf-16-le"), capsys)
    assert doc.text == TEXT
    assert "not valid UTF-8" not in out


def test_utf16be_with_bom_decodes_as_utf16(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", BOM_UTF16_BE + TEXT.encode("utf-16-be"), capsys)
    assert doc.text == TEXT
    assert "not valid UTF-8" not in out


def test_utf32le_with_bom_decodes_as_utf32(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", BOM_UTF32_LE + TEXT.encode("utf-32-le"), capsys)
    assert doc.text == TEXT
    assert "not valid UTF-8" not in out


def test_utf8_with_bom_strips_the_mark(tmp_path, capsys):
    doc, out = _load(tmp_path, "recette.txt", BOM_UTF8 + TEXT.encode("utf-8"), capsys)
    assert doc.text == TEXT
    assert not doc.text.startswith("\ufeff")
    assert "not valid UTF-8" not in out


@pytest.mark.parametrize(
    "raw",
    [
        BOM_UTF16_LE + TEXT.encode("utf-16-le") + b"\x00",  # one stray trailing byte
        BOM_UTF16_LE + b"\x00\xd8" + TEXT.encode("utf-16-le"),  # unpaired surrogate
        BOM_UTF8 + TEXT.encode("utf-8") + b"\x80\x81",  # invalid UTF-8 continuation
        BOM_UTF32_LE + TEXT.encode("utf-32-le") + b"\x00",  # odd tail after the text
    ],
    ids=["utf16-odd-tail", "utf16-unpaired-surrogate", "utf8-malformed", "utf32-odd-tail"],
)
def test_malformed_bom_keeps_the_text_with_replacement(tmp_path, capsys, raw):
    # A marked file that does not decode cleanly must keep its text: the
    # declared encoding is honoured with only the bad bytes replaced. Falling
    # through to cp1252 would turn the whole UTF-16 / UTF-32 document into
    # mojibake to save one character.
    doc, out = _load(tmp_path, "broken.txt", raw, capsys)
    assert TEXT in doc.text
    assert "\ufffd" in doc.text
    assert "not valid UTF-8" not in out
    assert "byte-order mark" in out


@pytest.mark.parametrize("suffix", [".rst", ".RST"])
@pytest.mark.parametrize("explicit", [False, True])
def test_custom_text_extension_preserves_accents(tmp_path, suffix, explicit):
    path = tmp_path / f"recette{suffix}"
    path.write_bytes(TEXT.strip().encode("cp1252"))

    chunks = LeannCLI().load_documents(str(path if explicit else tmp_path), custom_file_types="rst")

    assert [chunk["text"] for chunk in chunks] == [TEXT.strip()]


def test_custom_extension_keeps_default_reader_for_explicit_text_files(tmp_path):
    txt = tmp_path / "recette.txt"
    txt.write_bytes(TEXT.strip().encode("cp1252"))

    chunks = LeannCLI().load_documents(str(txt), custom_file_types="rst")

    assert [chunk["text"] for chunk in chunks] == [TEXT.strip()]
