"""Read and write FAISS index files at any path."""

import sys
from pathlib import Path
from typing import Any, Union


def _needs_python_file(path: Union[str, Path]) -> bool:
    # FAISS gives the UTF-8 file name to the C fopen(), which on Windows reads it in the ANSI
    # code page and so cannot open a path such as C:\Users\José. Python opens those files.
    return sys.platform == "win32" and not str(path).isascii()


def write_faiss_index(faiss: Any, index: Any, path: Union[str, Path]) -> None:
    """Write ``index`` to ``path`` with the FAISS bindings that created it."""
    if not _needs_python_file(path):
        faiss.write_index(index, str(path))
        return
    with open(path, "wb") as f:
        writer = faiss.PyCallbackIOWriter(f.write)
        writer.name = str(path)  # FAISS names the file in its error messages
        faiss.write_index(index, writer)


def read_faiss_index(faiss: Any, path: Union[str, Path], *args: Any) -> Any:
    """Read the index at ``path``, passing ``args`` on to ``faiss.read_index()``."""
    if not _needs_python_file(path):
        return faiss.read_index(str(path), *args)
    with open(path, "rb") as f:
        reader = faiss.PyCallbackIOReader(f.read)
        reader.name = str(path)
        return faiss.read_index(reader, *args)
