"""`leann build` numbers the lines of code files and trims a line cut by the chunk overlap."""

import re

import pytest
from leann.cli import LeannCLI
from llama_index.core.node_parser import SentenceSplitter

# Splitters cut after punctuation, so a line such as `while dscl . -search ...` can end one
# chunk at "dscl ." and go on in the next one.
SCRIPT = "\n".join(
    f"while dscl . -search /Users id{i} 2>/dev/null | grep -q found{i}; do sleep {i}; done"
    for i in range(40)
)


def _build_chunks(tmp_path, chunk_size, chunk_overlap):
    """Return the chunks of SCRIPT as the splitter cuts them and as `leann build` indexes them."""
    (tmp_path / "setup.sh").write_bytes(SCRIPT.encode())
    cli = LeannCLI()
    cli.code_parser = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n",
        paragraph_separator="\n\n",
        # Cut after ". ", as the default sentence tokenizer does here. That one is NLTK's, whose
        # data nltk 3.10 refuses to read when the installer hard-links it, as uv does
        # (nltk/nltk#4034).
        chunking_tokenizer_fn=lambda text: re.split(r"(?<=\. )", text),
    )
    numbered = "\n".join(f"{i:>2}|{line}" for i, line in enumerate(SCRIPT.split("\n"), start=1))
    indexed = [chunk["text"] for chunk in cli.load_documents([str(tmp_path)])]
    return cli.code_parser.split_text(numbered), indexed


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(60, 0), (70, 5), (100, 20)])
def test_every_part_of_a_cut_line_is_indexed(tmp_path, chunk_size, chunk_overlap):
    _, indexed = _build_chunks(tmp_path, chunk_size, chunk_overlap)
    text = "\n".join(indexed)
    missing = [i for i in range(40) if f"id{i} 2>/dev/null | grep -q found{i};" not in text]
    assert missing == []


def test_piece_repeated_from_the_previous_chunk_is_trimmed(tmp_path):
    split, indexed = _build_chunks(tmp_path, 100, 60)
    assert len(split) == len(indexed)
    repeated = [
        i
        for i in range(1, len(split))
        if not re.match(r"\s*\d+\|", split[i]) and split[i].split("\n")[0] + "\n" in split[i - 1]
    ]
    assert repeated
    assert all(re.match(r"\s*\d+\|", indexed[i]) for i in repeated)
