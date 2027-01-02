"""leann-core ships the reader dependencies for its default extensions (issue #670).

`DEFAULT_INDEX_EXTENSIONS` advertises `.docx` and `.pptx`, and `load_documents()`
lets `SimpleDirectoryReader` select their dedicated readers, which import
`docx2txt` and `pptx`. When those two packages were missing from leann-core's
dependencies, a fresh `pip install leann` aborted on the first Word/PowerPoint
file and left the rest of the directory unindexed.
"""

import zipfile
from pathlib import Path

import pytest
from leann.cli import LeannCLI
from leann.sync import DEFAULT_INDEX_EXTENSIONS
from llama_index.core import SimpleDirectoryReader
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = pytest.importorskip("tomli")

CORE_PYPROJECT = Path(__file__).resolve().parents[1] / "packages/leann-core/pyproject.toml"

DOCX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

DOCX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

DOCUMENT_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>hello from docx fixture</w:t></w:r></w:p></w:body>
</w:document>"""

PPTX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""

PPTX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""

PRESENTATION_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
</p:presentation>"""

PRESENTATION_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""

SLIDE_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr/>
    <p:sp>
      <p:nvSpPr><p:cNvPr id="2" name="TextBox 1"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
      <p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="1000000" cy="500000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>hello from pptx fixture</a:t></a:r></a:p></p:txBody>
    </p:sp>
  </p:spTree></p:cSld>
</p:sld>"""


@pytest.fixture
def mixed_documents(tmp_path):
    with zipfile.ZipFile(tmp_path / "sample.docx", "w") as z:
        z.writestr("[Content_Types].xml", DOCX_CONTENT_TYPES)
        z.writestr("_rels/.rels", DOCX_RELS)
        z.writestr("word/document.xml", DOCUMENT_XML)
    with zipfile.ZipFile(tmp_path / "sample.pptx", "w") as z:
        z.writestr("[Content_Types].xml", PPTX_CONTENT_TYPES)
        z.writestr("_rels/.rels", PPTX_RELS)
        z.writestr("ppt/presentation.xml", PRESENTATION_XML)
        z.writestr("ppt/_rels/presentation.xml.rels", PRESENTATION_RELS)
        z.writestr("ppt/slides/slide1.xml", SLIDE_XML)
    (tmp_path / "sample.md").write_text("hello from markdown fixture\n", encoding="utf-8")
    return tmp_path


def test_leann_core_declares_default_office_reader_dependencies():
    supported = set(SimpleDirectoryReader.supported_suffix_fn())
    with CORE_PYPROJECT.open("rb") as f:
        core = tomllib.load(f)
    required = {Requirement(spec).name.lower() for spec in core["project"]["dependencies"]}

    assert ".docx" in DEFAULT_INDEX_EXTENSIONS and ".docx" in supported
    assert ".pptx" in DEFAULT_INDEX_EXTENSIONS and ".pptx" in supported
    assert "docx2txt" in required
    assert "python-pptx" in required


@pytest.mark.parametrize(
    "name,expected_text",
    [
        ("sample.docx", "hello from docx fixture"),
        ("sample.pptx", "hello from pptx fixture"),
        ("sample.md", "hello from markdown fixture"),
    ],
)
def test_load_documents_reads_directory_with_office_files(mixed_documents, name, expected_text):
    chunks = LeannCLI().load_documents([str(mixed_documents)])

    sources = {Path(chunk["metadata"]["source"]).name for chunk in chunks}
    assert name in sources
    assert any(expected_text in chunk["text"] for chunk in chunks)


def test_load_documents_reads_explicit_office_files(mixed_documents):
    paths = [str(mixed_documents / name) for name in ("sample.pptx", "sample.docx", "sample.md")]
    chunks = LeannCLI().load_documents(paths)

    assert {Path(chunk["metadata"]["source"]).name for chunk in chunks} == {
        "sample.pptx",
        "sample.docx",
        "sample.md",
    }
