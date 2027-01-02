"""
This file contains the core API for the LEANN project, now definitively updated
with the correct, original embedding logic from the user's reference code.
"""

import itertools
import json
import logging
import os
import pickle
import re
import threading
import time
import unicodedata
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np

from leann.interactive_utils import create_api_session
from leann.interface import VISITS_PER_COMPLEXITY, LeannBackendSearcherInterface

from .chat import get_llm
from .embedding_server_manager import EmbeddingServerManager
from .index_offsets import load_offset_map
from .interface import LeannBackendFactoryInterface
from .metadata_filter import MetadataFilterEngine
from .registry import BACKEND_REGISTRY, autodiscover_backends

logger = logging.getLogger(__name__)

_EMBEDDINGS_PICKLE_GLOBALS = {
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
}


class _EmbeddingsUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _EMBEDDINGS_PICKLE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Global object {module}.{name} is not allowed in an embeddings file"
        )

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent references are not allowed in an embeddings file")


def _load_embeddings_pickle(path: str) -> tuple[Any, np.ndarray]:
    with open(path, "rb") as handle:
        data = _EmbeddingsUnpickler(handle).load()

    if not isinstance(data, tuple) or len(data) != 2:
        raise ValueError(
            f"Invalid embeddings file format. Expected tuple with 2 elements, got {type(data)}"
        )

    ids, embeddings = data
    if not isinstance(embeddings, np.ndarray):
        raise ValueError(f"Expected embeddings to be numpy array, got {type(embeddings)}")
    if embeddings.dtype.kind in {"O", "V"}:
        raise ValueError("Embeddings must use a numeric dtype")
    return ids, embeddings


# Passage ID schemes recorded in <index>.meta.json["passage_id_scheme"].
# - "sequential": today's default; IDs are str(insertion_index) (api.py:add_text).
# - "content-hash": planned in #329; IDs are sha256(text)[:16], stable across
#   file moves and reorderings.
# Older indexes have no passage_id_scheme field — readers must default to
# "sequential" when the key is absent. See #329 for the rollout plan.
PASSAGE_ID_SCHEME_SEQUENTIAL = "sequential"
PASSAGE_ID_SCHEME_CONTENT_HASH = "content-hash"

# Hybrid search fuses the best _HYBRID_POOL passages of each list: never fewer than top_k, and
# never more than the search's complexity (the candidate list the vector search keeps) or the
# number of passages. 50 fits under the default complexity of 64.
_HYBRID_POOL = 50

# A filtered search ranks as many passages as should hold _FILTER_MARGIN * top_k matches, if the
# matching ones are spread evenly. At 1, every other search finds too few and starts again.
_FILTER_MARGIN = 2

# While stored vectors are searched for passages that pass a filter, the search widens to one in
# this many passages before the filter is checked on all of them. Ranking a passage takes about
# five times as long as reading one, so searches that find too few add a fifth to that at most.
_STORED_WIDENING_LIMIT = 32

# Passages read to estimate the share that passes a filter. This takes milliseconds.
_FILTER_SAMPLE = 1000

_CJK_CHARACTERS = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
_CJK_RUN = re.compile(f"[{_CJK_CHARACTERS}]+")
# Letters and marks of Thai, Lao, Burmese and Khmer, which put no spaces between words.
_UNSPACED_CHARACTERS = (
    "\u0e01-\u0e3a\u0e40-\u0e4e\u0e81-\u0ece\u1000-\u103f\u1050-\u108f\u1780-\u17d3"
)
_UNSPACED_RUN = re.compile(f"[{_UNSPACED_CHARACTERS}]+")
# Characters that do not change which word is meant: Hebrew points, Arabic vowel signs and
# tatweel, the zero-width joiner, variation selectors, and zero-width spaces in unspaced text.
_FTS5_IGNORED = re.compile(
    "[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7"
    "\u0610-\u061a\u0640\u064b-\u0652\u0656-\u065f\u0670"
    "\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed"
    "\u200d\ufe00-\ufe0f]"
    f"|(?<=[{_UNSPACED_CHARACTERS}])\u200b+(?=[{_UNSPACED_CHARACTERS}])"
)

# How passages were written to an FTS5 index, stored in its PRAGMA user_version. A search has
# to read an index the way it was written, so older indexes keep their format until a rebuild.
_FTS5_FORMAT_PLAIN = 0
_FTS5_FORMAT_CJK = 1  # CJK n-grams
_FTS5_FORMAT_MARKS = 2  # also whole words with combining marks, and n-grams for unspaced scripts


def _fts5_cjk_ngrams(match: re.Match[str]) -> str:
    """Expand a CJK run into unigram and bigram tokens for SQLite FTS5."""
    text = match.group()
    tokens = " ".join([*text, *(text[i : i + 2] for i in range(len(text) - 1))])
    # Keep adjacent non-CJK words separate from the first and last n-grams.
    return f" {tokens} "


def _fts5_cjk_query(query: str) -> str:
    """Build a safe FTS5 query that requires every CJK bigram in each term."""
    # Compose accents before splitting so a combining mark cannot break a word in two.
    query = unicodedata.normalize("NFC", query)
    # Unicode \w includes CJK, so exclude it from the non-CJK alternative.
    tokens = re.findall(rf"[{_CJK_CHARACTERS}]+|[^\W{_CJK_CHARACTERS}]+", query.lower())
    return " OR ".join(_fts5_term(token) for token in tokens)


def _fts5_term(token: str) -> str:
    """Quote a query token, requiring every bigram of a CJK one."""
    if not _CJK_RUN.fullmatch(token):
        return f'"{token}"'
    ngrams = [token] if len(token) == 1 else [token[i : i + 2] for i in range(len(token) - 1)]
    return "(" + " AND ".join(f'"{ngram}"' for ngram in ngrams) + ")"


def _is_combining_mark(char: str) -> bool:
    return unicodedata.category(char) in ("Mn", "Mc")


def _fts5_normalize(text: str) -> str:
    return _FTS5_IGNORED.sub("", unicodedata.normalize("NFC", text))


def _split_letters(text: str) -> list[str]:
    """Split text into letters, each with the marks that follow it."""
    letters: list[str] = []
    for char in text:
        if letters and _is_combining_mark(char):
            letters[-1] += char
        else:
            letters.append(char)
    return letters


def _fts5_unspaced_ngrams(match: re.Match[str]) -> str:
    """Expand a run of unspaced text into tokens of one and two letters."""
    letters = _split_letters(match.group())
    return f" {' '.join(letters + _letter_pairs(letters))} "


def _letter_pairs(letters: list[str]) -> list[str]:
    return [first + second for first, second in zip(letters, letters[1:])]


def _fts5_passage(text: str, text_format: int) -> str:
    """Prepare a passage for an FTS5 index of the given format."""
    if text_format >= _FTS5_FORMAT_MARKS:
        text = _UNSPACED_RUN.sub(_fts5_unspaced_ngrams, _fts5_normalize(text))
    if text_format >= _FTS5_FORMAT_CJK:
        text = _CJK_RUN.sub(_fts5_cjk_ngrams, text)
    return text


def _fts5_query(query: str, text_format: int) -> str:
    """Build a safe FTS5 query for an index of the given format."""
    if text_format == _FTS5_FORMAT_PLAIN:
        return " OR ".join(re.sub(r"[^\w\s]", "", query).lower().split())
    if text_format == _FTS5_FORMAT_CJK:
        return _fts5_cjk_query(query)
    # \w does not match combining marks, so blank out everything else here and split on spaces.
    query = "".join(
        char if char.isalnum() or char == "_" or _is_combining_mark(char) else " "
        for char in _fts5_normalize(query).lower()
    )
    terms = []
    ngram_scripts = _CJK_CHARACTERS + _UNSPACED_CHARACTERS
    for token in re.findall(
        rf"[{_CJK_CHARACTERS}]+|[{_UNSPACED_CHARACTERS}]+|[^\s{ngram_scripts}]+", query
    ):
        if _UNSPACED_RUN.fullmatch(token):
            # A run can be a whole sentence, so match any of its pairs and let BM25 rank them.
            letters = _split_letters(token)
            terms.extend(f'"{pair}"' for pair in _letter_pairs(letters) or letters)
        else:
            terms.append(_fts5_term(token))
    return " OR ".join(terms)


def _vector_scores_are_distances(backend_name: str, distance_metric: str | None) -> bool:
    """Whether a backend's returned 'distances' are lower-is-better.

    faiss (HNSW/IVF) returns raw inner product for the inner-product
    metrics ("mips"/"cosine") — higher is better — but L2 distance for
    "l2", which IVF uses when the index records no metric. DiskANN returns
    inner product for "mips" but L2 distance between the normalized
    vectors for "cosine". flashlib* backends always return kneighbors L2
    distance regardless of the configured metric.
    """
    metric = (distance_metric or ("l2" if backend_name == "ivf" else "mips")).lower()
    return (
        metric == "l2"
        or (backend_name == "diskann" and metric == "cosine")
        or backend_name.startswith("flashlib")
    )


def get_registered_backends() -> list[str]:
    """Get list of registered backend names."""
    return list(BACKEND_REGISTRY.keys())


def compute_embeddings(
    chunks: list[str],
    model_name: str,
    mode: str = "sentence-transformers",
    use_server: bool = True,
    port: Optional[int] = None,
    is_build=False,
    provider_options: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """
    Computes embeddings using different backends.

    Args:
        chunks: List of text chunks to embed
        model_name: Name of the embedding model
        mode: Embedding backend mode. Options:
            - "sentence-transformers": Use sentence-transformers library (default)
            - "mlx": Use MLX backend for Apple Silicon
            - "openai": Use OpenAI embedding API
            - "gemini": Use Google Gemini embedding API
        use_server: Whether to use embedding server (True for search, False for build)

    Returns:
        numpy array of embeddings
    """
    if use_server:
        # Use embedding server (for search/query)
        if port is None:
            raise ValueError("port is required when use_server is True")
        return compute_embeddings_via_server(chunks, model_name, port=port)
    else:
        # Use direct computation (for build_index)
        from .embedding_compute import (
            compute_embeddings as compute_embeddings_direct,
        )

        return compute_embeddings_direct(
            chunks,
            model_name,
            mode=mode,
            is_build=is_build,
            provider_options=provider_options,
        )


def compute_embeddings_via_server(chunks: list[str], model_name: str, port: int) -> np.ndarray:
    """Computes embeddings using sentence-transformers.

    Args:
        chunks: List of text chunks to embed
        model_name: Name of the sentence transformer model
    """
    logger.info(
        f"Computing embeddings for {len(chunks)} chunks using SentenceTransformer model '{model_name}' (via embedding server)..."
    )
    import msgpack
    import numpy as np
    import zmq

    # Connect to embedding server
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(f"tcp://localhost:{port}")

    # Send chunks to server for embedding computation
    request = chunks
    socket.send(msgpack.packb(request))

    # Receive embeddings from server
    response = socket.recv()
    embeddings_list = msgpack.unpackb(response)

    # Convert back to numpy array
    embeddings = np.array(embeddings_list, dtype=np.float32)

    socket.close()
    context.term()

    return embeddings


@dataclass
class SearchResult:
    id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class PassageManager:
    def __init__(
        self, passage_sources: list[dict[str, Any]], metadata_file_path: Optional[str] = None
    ):
        self.offset_maps: dict[str, dict[str, int]] = {}
        self.passage_files: dict[str, str] = {}
        # Avoid materializing a single gigantic global map to reduce memory
        # footprint on very large corpora (e.g., 60M+ passages). Instead, keep
        # per-shard maps and do a lightweight per-shard lookup on demand.
        self._total_count: int = 0
        self.filter_engine = MetadataFilterEngine()  # Initialize filter engine
        self._last_filter: Optional[tuple[str, set[str]]] = None

        # Derive index base name for standard sibling fallbacks, e.g., <index_name>.passages.*
        index_name_base = None
        if metadata_file_path:
            meta_name = Path(metadata_file_path).name
            if meta_name.endswith(".meta.json"):
                index_name_base = meta_name[: -len(".meta.json")]

        for source in passage_sources:
            assert source["type"] == "jsonl", "only jsonl is supported"
            passage_file = source.get("path", "")
            index_file = source.get("index_path", "")  # .idx file

            # Fix path resolution - relative paths should be relative to metadata file directory
            def _resolve_candidates(
                primary: str,
                relative_key: str,
                default_name: Optional[str],
                source_dict: dict[str, Any],
            ) -> list[Path]:
                """
                Build an ordered list of candidate paths. For relative paths specified in
                metadata, prefer resolution relative to the metadata file directory first,
                then fall back to CWD-based resolution, and finally to conventional
                sibling defaults (e.g., <index_base>.passages.idx / .jsonl).
                """
                candidates: list[Path] = []
                # 1) Primary path
                if primary:
                    p = Path(primary)
                    if p.is_absolute():
                        candidates.append(p)
                    else:
                        # Prefer metadata-relative resolution for relative paths
                        if metadata_file_path:
                            candidates.append(Path(metadata_file_path).parent / p)
                        # Also consider CWD-relative as a fallback for legacy layouts
                        candidates.append(Path.cwd() / p)
                # 2) metadata-relative explicit relative key (if present)
                if metadata_file_path and source_dict.get(relative_key):
                    candidates.append(Path(metadata_file_path).parent / source_dict[relative_key])
                # 3) metadata-relative standard sibling filename
                if metadata_file_path and default_name:
                    candidates.append(Path(metadata_file_path).parent / default_name)
                return candidates

            # Build candidate lists and pick first existing; otherwise keep last candidate for error message
            idx_default = f"{index_name_base}.passages.idx" if index_name_base else None
            idx_candidates = _resolve_candidates(
                index_file, "index_path_relative", idx_default, source
            )
            pas_default = f"{index_name_base}.passages.jsonl" if index_name_base else None
            pas_candidates = _resolve_candidates(passage_file, "path_relative", pas_default, source)

            def _pick_existing(cands: list[Path]) -> str:
                for c in cands:
                    if c.exists():
                        return str(c.resolve())
                # Fallback to last candidate (best guess) even if not exists; will error below
                return str(cands[-1].resolve()) if cands else ""

            index_file = _pick_existing(idx_candidates)
            passage_file = _pick_existing(pas_candidates)

            if not Path(index_file).exists():
                raise FileNotFoundError(f"Passage index file not found: {index_file}")

            offset_map = load_offset_map(index_file)
            self.offset_maps[passage_file] = offset_map
            self.passage_files[passage_file] = passage_file
            self._total_count += len(offset_map)

    def get_passage(self, passage_id: str) -> dict[str, Any]:
        # Fast path: check each shard map (there are typically few shards).
        # This avoids building a massive combined dict while keeping lookups
        # bounded by the number of shards.
        for passage_file, offset_map in self.offset_maps.items():
            try:
                offset = offset_map[passage_id]
            except KeyError:
                continue
            # The offsets are read once, but the file is opened for every lookup. After an
            # update rewrites the file, an offset can point inside a line or at another passage.
            try:
                with open(passage_file, encoding="utf-8") as f:
                    f.seek(offset)
                    passage = json.loads(f.readline())
            except ValueError:  # JSONDecodeError or UnicodeDecodeError
                passage = None
            if passage is None or str(passage.get("id", passage_id)) != passage_id:
                raise RuntimeError(
                    f"Passage {passage_id!r} is no longer where the index recorded it in "
                    f"{passage_file}. The index was probably updated after it was opened: "
                    "create a new LeannSearcher to read the updated index."
                )
            return passage
        raise KeyError(f"Passage ID not found: {passage_id}")

    def known_matching_ids(
        self, metadata_filters: dict[str, dict[str, Union[str, int, float, bool, list]]]
    ) -> Optional[set[str]]:
        """Return what matching_ids() found if these were the last filters it checked on all."""
        last_filter = self._last_filter
        if last_filter is not None and last_filter[0] == repr(metadata_filters):
            return last_filter[1]
        return None

    def matching_share(
        self, metadata_filters: dict[str, dict[str, Union[str, int, float, bool, list]]]
    ) -> float:
        """Estimate the share of passages that pass the filters from a sample of them."""
        ids = itertools.chain.from_iterable(self.offset_maps.values())
        sample = list(itertools.islice(ids, 0, None, max(1, len(self) // _FILTER_SAMPLE)))
        return len(self.matching_ids(metadata_filters, among=sample)) / max(1, len(sample))

    def matching_ids(
        self,
        metadata_filters: dict[str, dict[str, Union[str, int, float, bool, list]]],
        among: Optional[list[str]] = None,
    ) -> set[str]:
        """
        Return the IDs of the passages that pass the filters, looking only at `among` if given.

        Without `among` this reads every passage, so the IDs for the last filters are kept.
        """
        known = self.known_matching_ids(metadata_filters)
        if known is not None:
            return known

        filters = self.filter_engine.prepare(metadata_filters)
        matching = set()
        for passage_file, offset_map in self.offset_maps.items():
            wanted = offset_map if among is None else [i for i in among if i in offset_map]
            with open(passage_file, "rb") as f:
                for passage_id in wanted:
                    f.seek(offset_map[passage_id])
                    try:
                        passage = json.loads(f.readline())
                    except ValueError as exc:
                        self.filter_engine.warn_once(
                            f"Skipping malformed passage {passage_id}: {exc}"
                        )
                        continue
                    fields = {
                        "id": passage_id,
                        "text": passage.get("text", ""),
                        "metadata": passage.get("metadata", {}),
                    }
                    if self.filter_engine._evaluate_filters(fields, filters):
                        matching.add(passage_id)
        if among is None:
            logger.info(f"  🔍 {len(matching)} passages match the metadata filters")
            self._last_filter = (repr(metadata_filters), matching)
        return matching

    def filter_search_results(
        self,
        search_results: list[SearchResult],
        metadata_filters: Optional[dict[str, dict[str, Union[str, int, float, bool, list]]]],
    ) -> list[SearchResult]:
        """
        Apply metadata filters to search results.

        Args:
            search_results: List of SearchResult objects
            metadata_filters: Filter specifications to apply

        Returns:
            Filtered list of SearchResult objects
        """
        if not metadata_filters:
            return search_results

        logger.debug(f"Applying metadata filters to {len(search_results)} results")

        # Convert SearchResult objects to dictionaries for the filter engine
        result_dicts = []
        for result in search_results:
            result_dicts.append(
                {
                    "id": result.id,
                    "score": result.score,
                    "text": result.text,
                    "metadata": result.metadata,
                }
            )

        # Apply filters using the filter engine
        filtered_dicts = self.filter_engine.apply_filters(result_dicts, metadata_filters)

        # Convert back to SearchResult objects
        filtered_results = []
        for result_dict in filtered_dicts:
            filtered_results.append(
                SearchResult(
                    id=result_dict["id"],
                    score=result_dict["score"],
                    text=result_dict["text"],
                    metadata=result_dict["metadata"],
                )
            )

        logger.debug(f"Filtered results: {len(filtered_results)} remaining")
        return filtered_results

    def __len__(self) -> int:
        return self._total_count


class BM25Index(ABC):
    """Minimal contract for a BM25-style sparse index over LEANN passages."""

    @abstractmethod
    def fit(self, documents: list[dict[str, Any]]) -> None:
        """Build the index from a corpus.

        `documents` is a list of `{"id": str, "text": str, ...}` entries. Extra
        fields are ignored by BM25 implementations but preserved by the caller
        for use elsewhere.
        """

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list["SearchResult"]:
        """Return up to `top_k` SearchResult entries ranked by descending score.

        Returned SearchResults have `id` and `score` populated; `text` and
        `metadata` are filled in by `LeannSearcher` from the passage store.
        """


class Fts5BM25Index(BM25Index):
    """BM25 over a SQLite FTS5 virtual table, persisted on disk.

    Built once at `leann build` time, queried memory-bounded at search time.
    SQLite owns the on-disk term/posting data; queries hit `bm25()` directly.
    """

    # SQLite's FTS5 bm25() returns lower-is-better. We negate so the rest of
    # LeannSearcher (and the hybrid fusion math) can keep higher-is-better.
    # The categories add combining marks (Mn, Mc) to the default token characters.
    _SCHEMA = (
        "CREATE VIRTUAL TABLE bm25_passages USING fts5("
        "id UNINDEXED, text, "
        "tokenize=\"unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'\""
        ")"
    )

    def __init__(self, db_path: str, cjk_ngrams: Optional[bool] = None):
        self._db_path = db_path
        self._conn: Optional[Any] = None
        self._new_format = _FTS5_FORMAT_PLAIN if cjk_ngrams is False else _FTS5_FORMAT_MARKS
        self._text_format = self._new_format
        # Serializes every access to the shared connection (search,
        # update, close). Required because check_same_thread=False only
        # lifts the thread-affinity guard — concurrent cursors on one
        # connection still need ordering, and on SQLite builds without
        # serialized mode (THREADSAFE=0/2) the lock is the only protection.
        self._lock = threading.Lock()

    def _connect(self):
        import sqlite3

        if self._conn is None:
            # The connection is shared across threads (concurrent
            # LeannSearcher.search calls), so it must not be bound to the
            # creating thread. Safety does NOT come from search() being
            # read-only — update() writes on this same connection. The
            # lock is what makes this safe, not the SQLite build:
            # serialized mode (THREADSAFE=1) would permit unsynchronized
            # access, but multi-thread mode (THREADSAFE=2) requires
            # exactly what the lock already guarantees — that no two
            # threads touch the connection or its statements at the same
            # time — and a THREADSAFE=0 build is unsafe in more than one
            # thread regardless. Do not rely on sqlite3.threadsafety to
            # detect this — on Python < 3.11 it is hardcoded and says
            # nothing about the underlying SQLite; check
            # `PRAGMA compile_options` instead.
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._text_format = self._conn.execute("PRAGMA user_version").fetchone()[0]
        return self._conn

    def fit(self, documents: list[dict[str, Any]]) -> None:
        import sqlite3

        # Fresh DB every fit — fit() is a one-shot bulk-load.
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(self._SCHEMA)
            conn.execute(f"PRAGMA user_version = {self._new_format}")
            conn.executemany(
                "INSERT INTO bm25_passages(id, text) VALUES (?, ?)",
                ((d["id"], _fts5_passage(d.get("text", ""), self._new_format)) for d in documents),
            )
            conn.commit()
        finally:
            conn.close()

    def update(self, remove_ids: list[str], documents: list[dict[str, Any]]) -> None:
        """Delete passages by ID and insert new ones, tokenized the way fit() chose."""
        with self._lock:
            conn = self._connect()
            conn.executemany(
                "DELETE FROM bm25_passages WHERE id = ?", ((pid,) for pid in remove_ids)
            )
            conn.executemany(
                "INSERT INTO bm25_passages(id, text) VALUES (?, ?)",
                ((d["id"], _fts5_passage(d.get("text", ""), self._text_format)) for d in documents),
            )
            conn.commit()

    def search(self, query: str, top_k: int = 5) -> list["SearchResult"]:
        # Build the query the way the passages were indexed. Older databases
        # retain their legacy query behaviour via PRAGMA user_version.
        with self._lock:
            conn = self._connect()
            fts5_query = _fts5_query(query, self._text_format)
            if not fts5_query:
                return []
            rows = conn.execute(
                "SELECT id, -bm25(bm25_passages) AS score "
                "FROM bm25_passages WHERE bm25_passages MATCH ? "
                "ORDER BY score DESC LIMIT ?",
                (fts5_query, top_k),
            ).fetchall()
        return [
            SearchResult(id=doc_id, score=float(score), text="", metadata={})
            for doc_id, score in rows
        ]

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class LeannBuilder:
    def __init__(
        self,
        backend_name: str,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimensions: Optional[int] = None,
        embedding_mode: str = "sentence-transformers",
        embedding_options: Optional[dict[str, Any]] = None,
        prebuild_bm25: bool = False,
        bm25_backend: str = "fts5",
        passage_id_scheme: str = PASSAGE_ID_SCHEME_SEQUENTIAL,
        **backend_kwargs,
    ):
        if bm25_backend != "fts5":
            logger.warning(f"bm25_backend={bm25_backend!r} is deprecated; using 'fts5'.")
            bm25_backend = "fts5"
        self.bm25_backend = bm25_backend
        self.prebuild_bm25 = prebuild_bm25 or bm25_backend == "fts5"
        if passage_id_scheme not in (
            PASSAGE_ID_SCHEME_SEQUENTIAL,
            PASSAGE_ID_SCHEME_CONTENT_HASH,
        ):
            raise ValueError(
                f"Unknown passage_id_scheme: {passage_id_scheme!r}. "
                f"Expected one of: {PASSAGE_ID_SCHEME_SEQUENTIAL!r}, "
                f"{PASSAGE_ID_SCHEME_CONTENT_HASH!r}."
            )
        self.passage_id_scheme = passage_id_scheme
        self.backend_name = backend_name
        # Normalize incompatible combinations early (for consistent metadata)
        if backend_name == "hnsw":
            is_recompute = backend_kwargs.get("is_recompute", True)
            is_compact = backend_kwargs.get("is_compact", True)
            if is_recompute is False and is_compact is True:
                warnings.warn(
                    "HNSW with is_recompute=False requires non-compact storage. Forcing is_compact=False.",
                    UserWarning,
                    stacklevel=2,
                )
                backend_kwargs["is_compact"] = False

        backend_factory: Optional[LeannBackendFactoryInterface] = BACKEND_REGISTRY.get(backend_name)
        if backend_factory is None:
            raise ValueError(f"Backend '{backend_name}' not found or not registered.")
        self.backend_factory = backend_factory
        self.embedding_model = embedding_model
        self.dimensions = dimensions
        self.embedding_mode = embedding_mode
        self.embedding_options = embedding_options or {}

        # Check if we need to use cosine distance for normalized embeddings
        normalized_embeddings_models = {
            # OpenAI models
            ("openai", "text-embedding-ada-002"),
            ("openai", "text-embedding-3-small"),
            ("openai", "text-embedding-3-large"),
            # Voyage AI models
            ("voyage", "voyage-2"),
            ("voyage", "voyage-3"),
            ("voyage", "voyage-large-2"),
            ("voyage", "voyage-multilingual-2"),
            ("voyage", "voyage-code-2"),
            # Cohere models
            ("cohere", "embed-english-v3.0"),
            ("cohere", "embed-multilingual-v3.0"),
            ("cohere", "embed-english-light-v3.0"),
            ("cohere", "embed-multilingual-light-v3.0"),
        }

        # Also check for patterns in model names
        is_normalized = False
        current_model_lower = embedding_model.lower()
        current_mode_lower = embedding_mode.lower()

        # Check exact matches
        for mode, model in normalized_embeddings_models:
            if (current_mode_lower == mode and current_model_lower == model) or (
                mode in current_mode_lower and model in current_model_lower
            ):
                is_normalized = True
                break

        # Check patterns
        if not is_normalized:
            # OpenAI patterns
            if "openai" in current_mode_lower or "openai" in current_model_lower:
                if any(
                    pattern in current_model_lower
                    for pattern in ["text-embedding", "ada", "3-small", "3-large"]
                ):
                    is_normalized = True
            # Voyage patterns
            elif "voyage" in current_mode_lower or "voyage" in current_model_lower:
                is_normalized = True
            # Cohere patterns
            elif "cohere" in current_mode_lower or "cohere" in current_model_lower:
                if "embed" in current_model_lower:
                    is_normalized = True

        # Handle distance metric
        if is_normalized and "distance_metric" not in backend_kwargs:
            backend_kwargs["distance_metric"] = "cosine"
            warnings.warn(
                f"Detected normalized embeddings model '{embedding_model}' with mode '{embedding_mode}'. "
                f"Automatically setting distance_metric='cosine' for optimal performance. "
                f"Normalized embeddings (L2 norm = 1) should use cosine similarity instead of MIPS.",
                UserWarning,
                stacklevel=2,
            )
        elif is_normalized and backend_kwargs.get("distance_metric", "").lower() != "cosine":
            current_metric = backend_kwargs.get("distance_metric", "mips")
            warnings.warn(
                f"Warning: Using '{current_metric}' distance metric with normalized embeddings model "
                f"'{embedding_model}' may lead to suboptimal search results. "
                f"Consider using 'cosine' distance metric for better performance.",
                UserWarning,
                stacklevel=2,
            )

        self.backend_kwargs = backend_kwargs
        self.chunks: list[dict[str, Any]] = []

    def _generate_passage_id(self, text: str) -> str:
        """Generate a passage ID per the configured scheme.

        sequential: str(insertion index) — fast, position-dependent, current default.
        content-hash: sha256(text)[:16] — content-stable, dedup-friendly across
        file moves and reorderings. See #329 for the design.
        """
        if self.passage_id_scheme == PASSAGE_ID_SCHEME_CONTENT_HASH:
            import hashlib

            return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return str(len(self.chunks))

    @staticmethod
    def _explicit_passage_id(metadata: dict[str, Any]) -> Optional[str]:
        # Integer dataset IDs start at 0. Only a missing, null or empty ID asks
        # for an automatically assigned one. PassageManager keys offsets by string.
        value = metadata.get("id")
        if value is None:
            return None
        return str(value) or None

    def add_text(self, text: str, metadata: Optional[dict[str, Any]] = None):
        if metadata is None:
            metadata = {}
        passage_id = self._explicit_passage_id(metadata) or self._generate_passage_id(text)
        chunk_data = {"id": passage_id, "text": text, "metadata": metadata}
        self.chunks.append(chunk_data)

    def build_index(self, index_path: str):
        if not self.chunks:
            raise ValueError("No chunks added.")

        # Filter out invalid/empty text chunks early to keep passage and embedding counts aligned
        valid_chunks: list[dict[str, Any]] = []
        skipped = 0
        for chunk in self.chunks:
            text = chunk.get("text", "")
            if isinstance(text, str) and text.strip():
                valid_chunks.append(chunk)
            else:
                skipped += 1
        if skipped > 0:
            print(
                f"Warning: Skipping {skipped} empty/invalid text chunk(s). Processing {len(valid_chunks)} valid chunks"
            )
            self.chunks = valid_chunks
            if not self.chunks:
                raise ValueError("All provided chunks are empty or invalid. Nothing to index.")
        seen_ids: set[str] = set()
        for chunk in valid_chunks:
            chunk_id = chunk.get("id")
            if chunk_id is None:
                continue
            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate passage ID {chunk_id!r}: two chunks produced the same ID "
                    f"(content-hash scheme with identical texts, or colliding explicit "
                    f"IDs). Remove duplicates before building."
                )
            seen_ids.add(chunk_id)
        if self.dimensions is None:
            self.dimensions = len(
                compute_embeddings(
                    ["dummy"],
                    self.embedding_model,
                    self.embedding_mode,
                    use_server=False,
                    provider_options=self.embedding_options,
                )[0]
            )
        texts_to_embed = [c["text"] for c in self.chunks]
        embeddings = compute_embeddings(
            texts_to_embed,
            self.embedding_model,
            self.embedding_mode,
            use_server=False,
            is_build=True,
            provider_options=self.embedding_options,
        )
        # Check before writing, so a rejected build leaves any existing index untouched
        if self.dimensions != embeddings.shape[1]:
            raise ValueError(
                f"Dimension mismatch: expected {self.dimensions}, got {embeddings.shape[1]}"
            )
        path = Path(index_path)
        index_dir = path.parent
        index_name = path.name
        index_dir.mkdir(parents=True, exist_ok=True)
        passages_file = index_dir / f"{index_name}.passages.jsonl"
        offset_file = index_dir / f"{index_name}.passages.idx"
        offset_map = {}
        with open(passages_file, "w", encoding="utf-8") as f:
            try:
                from tqdm import tqdm

                chunk_iterator = tqdm(self.chunks, desc="Writing passages", unit="chunk")
            except ImportError:
                chunk_iterator = self.chunks

            for chunk in chunk_iterator:
                offset = f.tell()
                json.dump(
                    {
                        "id": chunk["id"],
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                    },
                    f,
                    ensure_ascii=False,
                )
                f.write("\n")
                offset_map[chunk["id"]] = offset
        with open(offset_file, "wb") as f:
            pickle.dump(offset_map, f)
        string_ids = [chunk["id"] for chunk in self.chunks]
        # Persist ID map alongside index so backends that return integer labels can remap to passage IDs
        try:
            idmap_file = (
                index_dir
                / f"{index_name[: -len('.leann')] if index_name.endswith('.leann') else index_name}.ids.txt"
            )
            with open(idmap_file, "w", encoding="utf-8") as f:
                for sid in string_ids:
                    f.write(str(sid) + "\n")
        except Exception:
            pass
        current_backend_kwargs = {**self.backend_kwargs, "dimensions": self.dimensions}
        builder_instance = self.backend_factory.builder(**current_backend_kwargs)
        builder_instance.build(embeddings, string_ids, index_path, **current_backend_kwargs)
        leann_meta_path = index_dir / f"{index_name}.meta.json"
        meta_data = {
            "version": "1.1",
            "backend_name": self.backend_name,
            "embedding_model": self.embedding_model,
            "dimensions": self.dimensions,
            "backend_kwargs": self.backend_kwargs,
            "embedding_mode": self.embedding_mode,
            "passage_id_scheme": self.passage_id_scheme,
            "passage_sources": [
                {
                    "type": "jsonl",
                    # Preserve existing relative file names (backward-compatible)
                    "path": passages_file.name,
                    "index_path": offset_file.name,
                    # Add optional redundant relative keys for remote build portability (non-breaking)
                    "path_relative": passages_file.name,
                    "index_path_relative": offset_file.name,
                }
            ],
        }

        if self.embedding_options:
            meta_data["embedding_options"] = self.embedding_options

        # Add storage status flags for HNSW backend
        if self.backend_name == "hnsw":
            is_compact = self.backend_kwargs.get("is_compact", True)
            is_recompute = self.backend_kwargs.get("is_recompute", True)
            meta_data["is_compact"] = is_compact
            meta_data["is_pruned"] = bool(is_recompute)

        if self.prebuild_bm25:
            self._build_bm25_fts5(index_dir, index_name)
            meta_data["bm25_backend"] = "fts5"
            meta_data["bm25_db"] = f"{index_name}.bm25.sqlite"

        with open(leann_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

    def _build_bm25_fts5(self, index_dir: Path, index_name: str) -> None:
        """Build a SQLite FTS5 BM25 index alongside the vector index.

        Queries via SQLite's bm25() function — memory-bounded at search time
        (the term/posting data lives on disk, not in RAM). Replaces
        BM25Scorer's full-corpus-in-memory model for paper-scale corpora.
        """
        db_path = index_dir / f"{index_name}.bm25.sqlite"
        index = Fts5BM25Index(str(db_path))
        index.fit(self.chunks)
        index.close()
        logger.info(f"Wrote BM25 FTS5 index to {db_path}")

    def build_index_from_arrays(self, index_path: str, ids: list, embeddings: np.ndarray):
        """Build an index from pre-computed embedding arrays.

        This is the core method for building indexes from pre-computed embeddings.
        Use this when embeddings are already in memory (e.g., from MLX, GPU computation,
        or database queries). For pickle-file based workflows, use build_index_from_embeddings().

        Args:
            index_path: Path where the index will be saved
            ids: Document IDs in embedding order. Converted to strings and used as
                passage IDs even when add_text() assigned different IDs; chunk metadata
                is preserved.
            embeddings: numpy array of shape (n_documents, embedding_dim)

        Raises:
            ValueError: If IDs are duplicated, counts don't match, or dimensions differ
        """
        if len(ids) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch between number of IDs ({len(ids)}) and embeddings ({embeddings.shape[0]})"
            )
        string_ids = [str(id_val) for id_val in ids]
        if len(string_ids) != len(set(string_ids)):
            raise ValueError("Document IDs must be unique after conversion to strings")

        # Validate/set dimensions
        embedding_dim = embeddings.shape[1]
        if self.dimensions is None:
            self.dimensions = embedding_dim
        elif self.dimensions != embedding_dim:
            raise ValueError(f"Dimension mismatch: expected {self.dimensions}, got {embedding_dim}")

        logger.info(
            f"Building index from precomputed embeddings: {len(ids)} items, {embedding_dim} dimensions"
        )

        # Ensure we have text data for each embedding
        if len(self.chunks) != len(ids):
            # If no text chunks provided, create placeholder text entries
            if not self.chunks:
                logger.info("No text chunks provided, creating placeholder entries...")
                for id_val in string_ids:
                    self.add_text(
                        f"Document {id_val}",
                        metadata={"id": id_val, "from_embeddings": True},
                    )
            else:
                raise ValueError(
                    f"Number of text chunks ({len(self.chunks)}) doesn't match number of embeddings ({len(ids)})"
                )

        for chunk, string_id in zip(self.chunks, string_ids):
            chunk["id"] = string_id

        # Build file structure
        path = Path(index_path)
        index_dir = path.parent
        index_name = path.name
        index_dir.mkdir(parents=True, exist_ok=True)
        passages_file = index_dir / f"{index_name}.passages.jsonl"
        offset_file = index_dir / f"{index_name}.passages.idx"

        # Write passages and create offset map
        offset_map = {}
        with open(passages_file, "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                offset = f.tell()
                json.dump(
                    {
                        "id": chunk["id"],
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                    },
                    f,
                    ensure_ascii=False,
                )
                f.write("\n")
                offset_map[chunk["id"]] = offset

        with open(offset_file, "wb") as f:
            pickle.dump(offset_map, f)

        # Build the vector index using precomputed embeddings
        # Persist ID map (order == embeddings order)
        try:
            idmap_file = (
                index_dir
                / f"{index_name[: -len('.leann')] if index_name.endswith('.leann') else index_name}.ids.txt"
            )
            with open(idmap_file, "w", encoding="utf-8") as f:
                for sid in string_ids:
                    f.write(str(sid) + "\n")
        except Exception:
            pass
        current_backend_kwargs = {**self.backend_kwargs, "dimensions": self.dimensions}
        builder_instance = self.backend_factory.builder(**current_backend_kwargs)
        builder_instance.build(embeddings, string_ids, index_path)

        # Create metadata file
        leann_meta_path = index_dir / f"{index_name}.meta.json"
        meta_data = {
            "version": "1.1",
            "backend_name": self.backend_name,
            "embedding_model": self.embedding_model,
            "dimensions": self.dimensions,
            "backend_kwargs": self.backend_kwargs,
            "embedding_mode": self.embedding_mode,
            "passage_id_scheme": self.passage_id_scheme,
            "passage_sources": [
                {
                    "type": "jsonl",
                    # Preserve existing relative file names (backward-compatible)
                    "path": passages_file.name,
                    "index_path": offset_file.name,
                    # Add optional redundant relative keys for remote build portability (non-breaking)
                    "path_relative": passages_file.name,
                    "index_path_relative": offset_file.name,
                }
            ],
            "built_from_precomputed_embeddings": True,
        }

        if self.embedding_options:
            meta_data["embedding_options"] = self.embedding_options

        # Add storage status flags for HNSW backend
        if self.backend_name == "hnsw":
            is_compact = self.backend_kwargs.get("is_compact", True)
            is_recompute = self.backend_kwargs.get("is_recompute", True)
            meta_data["is_compact"] = is_compact
            meta_data["is_pruned"] = bool(is_recompute)

        if self.prebuild_bm25:
            self._build_bm25_fts5(index_dir, index_name)
            meta_data["bm25_backend"] = "fts5"
            meta_data["bm25_db"] = f"{index_name}.bm25.sqlite"

        with open(leann_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        logger.info(f"Index built successfully from precomputed embeddings: {index_path}")

    def build_index_from_embeddings(self, index_path: str, embeddings_file: str):
        """
        Build an index from pre-computed embeddings stored in a pickle file.

        Args:
            index_path: Path where the index will be saved
            embeddings_file: Path to pickle file containing (ids, embeddings) tuple
        """
        ids, embeddings = _load_embeddings_pickle(embeddings_file)
        self.build_index_from_arrays(index_path, ids, embeddings)

    @staticmethod
    def _compact_passages(
        passages_file: Path, offset_file: Path, offset_map: dict[str, int]
    ) -> None:
        """Rewrite passages.jsonl keeping only entries referenced by offset_map."""
        live_entries: list[str] = []
        for _pid, offset in sorted(offset_map.items(), key=lambda x: x[1]):
            with open(passages_file, encoding="utf-8") as f:
                f.seek(offset)
                live_entries.append(f.readline())

        tmp_file = passages_file.with_suffix(".jsonl.tmp")
        new_offset_map: dict[str, int] = {}
        with open(tmp_file, "w", encoding="utf-8") as f:
            for line in live_entries:
                data = json.loads(line)
                new_offset_map[data["id"]] = f.tell()
                f.write(line if line.endswith("\n") else line + "\n")

        tmp_file.replace(passages_file)
        offset_map.clear()
        offset_map.update(new_offset_map)
        with open(offset_file, "wb") as f:
            pickle.dump(offset_map, f)

    @staticmethod
    def _update_bm25(
        meta: dict[str, Any],
        index_dir: Path,
        remove_ids: list[str],
        chunks: list[dict[str, Any]],
    ) -> None:
        """Apply an update's removals and additions to the index's FTS5 BM25 artifact."""
        db_name = meta.get("bm25_db")
        if meta.get("bm25_backend") != "fts5" or not db_name:
            return
        db_path = index_dir / db_name
        if not db_path.exists():
            return
        bm25 = Fts5BM25Index(str(db_path))
        try:
            bm25.update(remove_ids, chunks)
        finally:
            bm25.close()

    def update_index(self, index_path: str, remove_passage_ids: Optional[list[str]] = None) -> None:
        """Append new passages and vectors to an existing index (HNSW or IVF).
        IVF removes the requested IDs before adding valid replacements, after their
        embeddings are ready. Rejected duplicate IDs still apply the requested removals.
        """
        if not self.chunks and not remove_passage_ids:
            raise ValueError("No new chunks or passage ids to remove provided for update.")

        path = Path(index_path)
        index_dir = path.parent
        index_name = path.name
        index_prefix = path.stem

        meta_path = index_dir / f"{index_name}.meta.json"
        passages_file = index_dir / f"{index_name}.passages.jsonl"
        offset_file = index_dir / f"{index_name}.passages.idx"
        index_file = index_dir / f"{index_prefix}.index"

        if not meta_path.exists() or not passages_file.exists() or not offset_file.exists():
            raise FileNotFoundError("Index metadata or passage files are missing; cannot update.")
        if not index_file.exists():
            raise FileNotFoundError(f"Index file not found: {index_file}")

        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        backend_name = meta.get("backend_name")
        if backend_name != self.backend_name:
            raise ValueError(
                f"Index was built with backend '{backend_name}', cannot update with '{self.backend_name}'."
            )

        offset_map = load_offset_map(offset_file)
        existing_ids = set(offset_map.keys())
        removed_ids = (
            list(remove_passage_ids) if remove_passage_ids and backend_name == "ivf" else []
        )
        # Plan the replacement IDs without modifying the persisted index yet.
        existing_ids.difference_update(removed_ids)

        def remove_old_ivf_passages() -> None:
            if not removed_ids:
                return
            try:
                from leann_backend_ivf import remove_ids as ivf_remove_ids
            except ImportError:
                raise RuntimeError(
                    "IVF backend required for remove_ids. Install leann-backend-ivf."
                )

            nremoved = ivf_remove_ids(str(path), removed_ids)
            if nremoved < len(removed_ids):
                logger.warning(
                    "IVF update_index: removed %d of %d requested passage IDs "
                    "(some may have been stale).",
                    nremoved,
                    len(removed_ids),
                )
            for pid in removed_ids:
                offset_map.pop(pid, None)
            self._compact_passages(passages_file, offset_file, offset_map)

        def finish_removals_only() -> None:
            remove_old_ivf_passages()
            meta["total_passages"] = len(offset_map)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            self._update_bm25(meta, index_dir, removed_ids, [])

        if not self.chunks:
            finish_removals_only()
            self.chunks.clear()
            return

        meta_backend_kwargs = meta.get("backend_kwargs", {})
        if backend_name == "hnsw":
            index_is_compact = meta.get("is_compact", meta_backend_kwargs.get("is_compact", True))
            if index_is_compact:
                raise ValueError(
                    "Compact HNSW indices do not support in-place updates. Rebuild required."
                )

        distance_metric = meta_backend_kwargs.get(
            "distance_metric", self.backend_kwargs.get("distance_metric", "mips")
        ).lower()
        # The metadata records whether the index file keeps its embeddings, and HNSWSearcher
        # opens the file by that record. This builder's is_recompute (``leann build`` passes
        # --recompute, on by default) must not decide it: pruning an index recorded as unpruned
        # leaves a file that every search crashes on.
        needs_recompute = bool(
            meta.get("is_pruned", meta_backend_kwargs.get("is_recompute", False))
        )

        valid_chunks: list[dict[str, Any]] = []
        for chunk in self.chunks:
            text = chunk.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            metadata = chunk.setdefault("metadata", {})
            explicit_id = self._explicit_passage_id(metadata)
            passage_id = chunk.get("id") or explicit_id
            # ``add_text()`` also stores a generated ID in ``chunk["id"]``, and under the
            # sequential scheme that ID is this builder's insertion position -- it says
            # nothing about the index being updated, so it must not be treated as taken.
            positional_id = explicit_id is None and (
                self.passage_id_scheme == PASSAGE_ID_SCHEME_SEQUENTIAL
            )
            if passage_id and not positional_id and passage_id in existing_ids:
                if removed_ids:
                    finish_removals_only()
                raise ValueError(f"Passage ID '{passage_id}' already exists in the index.")
            if positional_id:
                chunk["id"] = None
            valid_chunks.append(chunk)

        if not valid_chunks:
            # A file can become empty; remove its old passages even without replacements.
            finish_removals_only()
            self.chunks.clear()
            return

        # IDs kept by this batch (explicit or already assigned) count as taken
        # for the positional fill below — otherwise a positional chunk can be
        # stamped with an ID an explicit chunk in the same batch already claimed.
        claimed_ids: set[str] = set()
        for chunk in valid_chunks:
            cid = chunk["id"]
            if cid is None:
                continue
            if cid in claimed_ids:
                if removed_ids:
                    finish_removals_only()
                raise ValueError(f"Passage ID '{cid}' is used by multiple new chunks.")
            claimed_ids.add(cid)
        existing_ids |= claimed_ids

        next_id = 0
        for chunk in valid_chunks:
            if chunk["id"] is not None:
                continue
            while str(next_id) in existing_ids:
                next_id += 1
            chunk["id"] = str(next_id)
            existing_ids.add(chunk["id"])
            next_id += 1

        texts_to_embed = [chunk["text"] for chunk in valid_chunks]
        embeddings = compute_embeddings(
            texts_to_embed,
            self.embedding_model,
            self.embedding_mode,
            use_server=False,
            is_build=True,
            provider_options=self.embedding_options,
        )

        embedding_dim = embeddings.shape[1]
        expected_dim = meta.get("dimensions")
        if expected_dim is not None and expected_dim != embedding_dim:
            raise ValueError(
                f"Dimension mismatch during update: existing index uses {expected_dim}, got {embedding_dim}."
            )

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if distance_metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            embeddings = embeddings / norms

        # IVF: add_vectors then append passages/offset (no ZMQ/server)
        if backend_name == "ivf":
            if removed_ids and embeddings.shape[0] != len(valid_chunks):
                raise ValueError(
                    "The embedding provider must return one vector per replacement passage."
                )
            # Keep old passages until the replacement embeddings have been validated.
            remove_old_ivf_passages()
            for i, chunk in enumerate(valid_chunks):
                pid = chunk.get("id") or chunk.get("metadata", {}).get("id")
                if not pid:
                    pid = str(len(offset_map) + i)
                chunk.setdefault("metadata", {})["id"] = pid
                chunk["id"] = pid
            passage_ids = [c["id"] for c in valid_chunks]
            try:
                from leann_backend_ivf import add_vectors as ivf_add_vectors

                ivf_add_vectors(str(path), embeddings, passage_ids)
            except ImportError:
                raise RuntimeError("IVF backend required. Install leann-backend-ivf.")
            rollback_passages_size = passages_file.stat().st_size if passages_file.exists() else 0
            offset_map_backup = offset_map.copy()
            try:
                with open(passages_file, "a", encoding="utf-8") as f:
                    for chunk in valid_chunks:
                        off = f.tell()
                        json.dump(
                            {
                                "id": chunk["id"],
                                "text": chunk["text"],
                                "metadata": chunk.get("metadata", {}),
                            },
                            f,
                            ensure_ascii=False,
                        )
                        f.write("\n")
                        offset_map[chunk["id"]] = off
                with open(offset_file, "wb") as f:
                    pickle.dump(offset_map, f)
                meta["total_passages"] = len(offset_map)
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                logger.info(
                    "Appended %d passages to IVF index '%s'. Total: %d",
                    len(valid_chunks),
                    index_path,
                    len(offset_map),
                )
            except Exception:
                if passages_file.exists():
                    with open(passages_file, "rb+") as f:
                        f.truncate(rollback_passages_size)
                offset_map = offset_map_backup
                with open(offset_file, "wb") as f:
                    pickle.dump(offset_map, f)
                raise
            self._update_bm25(meta, index_dir, removed_ids, valid_chunks)
            self.chunks.clear()
            return

        # HNSW path below
        from leann_backend_hnsw import faiss

        index = faiss.read_index(str(index_file))
        if hasattr(index, "is_recompute"):
            index.is_recompute = needs_recompute
            print(f"index.is_recompute: {index.is_recompute}")
        if getattr(index, "storage", None) is None:
            if index.metric_type == faiss.METRIC_INNER_PRODUCT:
                storage_index = faiss.IndexFlatIP(index.d)
            else:
                storage_index = faiss.IndexFlatL2(index.d)
            index.storage = storage_index
            index.own_fields = True
            # Faiss expects storage.ntotal to reflect the existing graph's
            # population (even if the vectors themselves were pruned from disk
            # for recompute mode).  When we attach a fresh IndexFlat here its
            # ntotal starts at zero, which later causes IndexHNSW::add to
            # believe new "preset" levels were provided and trips the
            # `n0 + n == levels.size()` assertion.  Seed the temporary storage
            # with the current ntotal so Faiss maintains the proper offset for
            # incoming vectors.
            try:
                storage_index.ntotal = index.ntotal
            except AttributeError:
                # Older Faiss builds may not expose ntotal as a writable
                # attribute; in that case we fall back to the default behaviour.
                pass
        if index.d != embedding_dim:
            raise ValueError(
                f"Existing index dimension ({index.d}) does not match new embeddings ({embedding_dim})."
            )

        passage_meta_mode = meta.get("embedding_mode", self.embedding_mode)
        passage_provider_options = meta.get("embedding_options", self.embedding_options)

        # New vectors get graph labels ntotal, ntotal + 1, ... The searcher and the embedding
        # server map a label to its passage ID through ids.txt and use str(label) past its
        # end. build_index() numbers chunks before it drops empty ones, so str(label) can
        # already be another passage's ID. Give each new vector a free ID and record the
        # label -> ID map for every label in ids.txt.
        idmap_file = index_dir / f"{index_prefix}.ids.txt"
        known_ids = (
            idmap_file.read_text(encoding="utf-8").splitlines() if idmap_file.exists() else []
        )
        label_ids = [
            known_ids[label] if label < len(known_ids) else str(label)
            for label in range(index.ntotal)
        ]
        taken_ids = set(offset_map) | set(label_ids)
        next_id = index.ntotal
        for chunk in valid_chunks:
            while str(next_id) in taken_ids:
                next_id += 1
            new_id = str(next_id)
            next_id += 1
            chunk.setdefault("metadata", {})["id"] = new_id
            chunk["id"] = new_id
            label_ids.append(new_id)

        # Append passages/offsets before we attempt index.add so the ZMQ server
        # can resolve newly assigned IDs during recompute. Keep rollback hooks
        # so we can restore files if the update fails mid-way.
        rollback_passages_size = passages_file.stat().st_size if passages_file.exists() else 0
        offset_map_backup = offset_map.copy()
        idmap_backup = idmap_file.read_bytes() if idmap_file.exists() else None

        try:
            with open(passages_file, "a", encoding="utf-8") as f:
                for chunk in valid_chunks:
                    offset = f.tell()
                    json.dump(
                        {
                            "id": chunk["id"],
                            "text": chunk["text"],
                            "metadata": chunk.get("metadata", {}),
                        },
                        f,
                        ensure_ascii=False,
                    )
                    f.write("\n")
                    offset_map[chunk["id"]] = offset

            with open(offset_file, "wb") as f:
                pickle.dump(offset_map, f)
            with open(idmap_file, "w", encoding="utf-8") as f:
                f.writelines(f"{passage_id}\n" for passage_id in label_ids)

            server_manager: Optional[EmbeddingServerManager] = None
            server_started = False
            requested_zmq_port = int(os.getenv("LEANN_UPDATE_ZMQ_PORT", "5557"))

            try:
                if needs_recompute:
                    server_manager = EmbeddingServerManager(
                        backend_module_name="leann_backend_hnsw.hnsw_embedding_server"
                    )
                    server_started, actual_port = server_manager.start_server(
                        port=requested_zmq_port,
                        model_name=self.embedding_model,
                        embedding_mode=passage_meta_mode,
                        passages_file=str(meta_path),
                        distance_metric=distance_metric,
                        use_daemon=False,
                        # Load the model before the server takes requests: index.add() below
                        # gives each fetch 30 s and aborts the process when a distance reply
                        # does not come, while start_server() waits up to 120 s for warm-up.
                        enable_warmup=True,
                        provider_options=passage_provider_options,
                    )
                    if not server_started:
                        raise RuntimeError(
                            "Failed to start HNSW embedding server for recompute update."
                        )
                    if actual_port != requested_zmq_port:
                        logger.warning(
                            "Embedding server started on port %s instead of requested %s. "
                            "Using reassigned port.",
                            actual_port,
                            requested_zmq_port,
                        )
                    if hasattr(index.hnsw, "set_zmq_port"):
                        index.hnsw.set_zmq_port(actual_port)
                    elif hasattr(index, "set_zmq_port"):
                        index.set_zmq_port(actual_port)

                if needs_recompute:
                    for i in range(embeddings.shape[0]):
                        print(f"add {i} embeddings")
                        index.add(1, faiss.swig_ptr(embeddings[i : i + 1]))
                else:
                    index.add(embeddings.shape[0], faiss.swig_ptr(embeddings))
                faiss.write_index(index, str(index_file))
            finally:
                if server_started and server_manager is not None:
                    server_manager.stop_server()

        except Exception:
            # Roll back appended passages/offset map to keep files consistent.
            if passages_file.exists():
                with open(passages_file, "rb+") as f:
                    f.truncate(rollback_passages_size)
            offset_map = offset_map_backup
            with open(offset_file, "wb") as f:
                pickle.dump(offset_map, f)
            if idmap_backup is None:
                idmap_file.unlink(missing_ok=True)
            else:
                idmap_file.write_bytes(idmap_backup)
            raise

        meta["total_passages"] = len(offset_map)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        self._update_bm25(meta, index_dir, [], valid_chunks)

        logger.info(
            "Appended %d passages to index '%s'. New total: %d",
            len(valid_chunks),
            index_path,
            len(offset_map),
        )

        self.chunks.clear()

        if needs_recompute:
            from leann_backend_hnsw.convert_to_csr import prune_hnsw_embeddings_inplace

            prune_hnsw_embeddings_inplace(str(index_file))


class LeannSearcher:
    def __init__(
        self,
        index_path: str,
        enable_warmup: bool = True,
        recompute_embeddings: bool = True,
        use_daemon: bool = True,
        daemon_ttl_seconds: int = 900,
        **backend_kwargs,
    ):
        # Fix path resolution for Colab and other environments
        if not Path(index_path).is_absolute():
            index_path = str(Path(index_path).resolve())

        self.meta_path_str = f"{index_path}.meta.json"
        if not Path(self.meta_path_str).exists():
            parent_dir = Path(index_path).parent
            print(
                f"Leann metadata file not found at {self.meta_path_str}, and you may need to rm -rf {parent_dir}"
            )
            # highlight in red the filenotfound error
            raise FileNotFoundError(
                f"Leann metadata file not found at {self.meta_path_str}, \033[91m you may need to rm -rf {parent_dir}\033[0m"
            )
        with open(self.meta_path_str, encoding="utf-8") as f:
            self.meta_data = json.load(f)
        backend_name = self.meta_data["backend_name"]
        self.embedding_model = self.meta_data["embedding_model"]
        # Support both old and new format
        self.embedding_mode = self.meta_data.get("embedding_mode", "sentence-transformers")
        self.embedding_options = self.meta_data.get("embedding_options", {})
        # Delegate portability handling to PassageManager
        self.passage_manager = PassageManager(
            self.meta_data.get("passage_sources", []), metadata_file_path=self.meta_path_str
        )
        # Preserve backend name for conditional parameter forwarding
        self.backend_name = backend_name
        backend_factory = BACKEND_REGISTRY.get(backend_name)
        if backend_factory is None:
            raise ValueError(f"Backend '{backend_name}' not found.")

        # Global recompute flag for this searcher (explicit knob, default True)
        self.recompute_embeddings: bool = bool(recompute_embeddings)

        # Warmup flag: keep using the existing enable_warmup parameter,
        # but default it to True so cold-start happens earlier.
        self._warmup: bool = bool(enable_warmup)
        self._use_daemon: bool = bool(use_daemon)
        self._daemon_ttl_seconds: int = int(daemon_ttl_seconds)

        final_kwargs = {**self.meta_data.get("backend_kwargs", {}), **backend_kwargs}
        final_kwargs["enable_warmup"] = self._warmup
        final_kwargs["use_daemon"] = self._use_daemon
        final_kwargs["daemon_ttl_seconds"] = self._daemon_ttl_seconds
        if self.embedding_options:
            final_kwargs.setdefault("embedding_options", self.embedding_options)
        self.backend_impl: LeannBackendSearcherInterface = backend_factory.searcher(
            index_path, **final_kwargs
        )
        self.bm25_scorer: Optional[BM25Index] = None

        # Surface the index's passage ID scheme so callers can introspect.
        # Older indexes (pre-#330) don't record this field — they're sequential.
        self.passage_id_scheme: str = self.meta_data.get(
            "passage_id_scheme", PASSAGE_ID_SCHEME_SEQUENTIAL
        )

        # Optional query log path: set via LEANN_QUERY_LOG=<path>. When set, each
        # search appends a JSON line containing the query, embedding (if computed),
        # top_k, and result IDs/scores. Useful for offline benchmark replay.
        self._query_log_path: Optional[str] = os.environ.get("LEANN_QUERY_LOG") or None

        # Optional one-shot warmup at construction time to hide cold-start latency.
        if self._warmup:
            self.warmup()

    def warmup(self) -> None:
        """Warm up embedding path so first user query is faster."""
        try:
            _ = self.backend_impl.compute_query_embedding(
                "__LEANN_WARMUP__",
                use_server_if_available=self.recompute_embeddings,
            )
        except Exception as exc:
            logger.warning(f"Warmup embedding failed (ignored): {exc}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        complexity: int = 64,
        beam_width: int = 1,
        prune_ratio: float = 0.0,
        recompute_embeddings: Optional[bool] = None,
        pruning_strategy: Literal["global", "local", "proportional"] = "global",
        expected_zmq_port: int = 5557,
        metadata_filters: Optional[dict[str, dict[str, Union[str, int, float, bool, list]]]] = None,
        batch_size: int = 0,
        use_grep: bool = False,
        vector_weight: float = 1.0,
        provider_options: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> list[SearchResult]:
        """
        Search for nearest neighbors with optional metadata filtering.

        Args:
            query: Text query to search for
            top_k: Number of nearest neighbors to return
            complexity: Search complexity/candidate list size, higher = more accurate but slower
            beam_width: Number of parallel search paths/IO requests per iteration
            prune_ratio: Ratio of neighbors to prune via approximate distance (0.0-1.0)
            recompute_embeddings: (Deprecated) Per-call override for recompute mode.
                Configure this at LeannSearcher(..., recompute_embeddings=...) instead.
            pruning_strategy: Candidate selection strategy - "global" (default), "local", or "proportional"
            expected_zmq_port: ZMQ port for embedding server communication
            metadata_filters: Optional filters on the metadata. Only the passages that match are
                ranked, so the result is the best top_k of them, or all when there are fewer.
                Format: {"field_name": {"operator": value}}
                Supported operators:
                - Comparison: "==", "!=", "<", "<=", ">", ">="
                - Membership: "in", "not_in"
                - String: "contains", "starts_with", "ends_with"
                Example: {"chapter": {"<=": 5}, "tags": {"in": ["fiction", "drama"]}}
            vector_weight: Weight of vector search in hybrid scoring (0.0-1.0).
                1.0 = pure vector search (default), 0.0 = pure BM25 keyword search,
                anything in between linearly fuses the two over each list's best
                max(top_k, min(50, complexity)) passages, after scaling each list's scores
                to [0, 1] (vector scores between the worst and the best candidate, BM25 scores
                by the best), so a hybrid result's score is in [0, 1].
            **kwargs: Backend-specific parameters. Accepts a deprecated `gemma=` alias
                for `vector_weight`; passing it emits a DeprecationWarning.

        Returns:
            List of SearchResult objects with text, metadata, and similarity scores
        """
        # Accept the legacy `gemma=` kwarg (typo of "gamma") as a deprecated alias
        # for vector_weight. Pop before forwarding to backend so it doesn't leak.
        if "gemma" in kwargs:
            warnings.warn(
                "search(gemma=...) is deprecated and will be removed in a future release; "
                "use vector_weight= instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            vector_weight = kwargs.pop("gemma")

        # Handle grep search. Grep scans every passage, so metadata filters
        # run before top_k instead of on a pre-truncated candidate list.
        if use_grep:
            return self._grep_search(query, top_k, metadata_filters)

        # A score exists only after a search, so a filter on it applies to the ranked passages:
        # ask for more of them until enough pass or the search has no more.
        if metadata_filters and "score" in metadata_filters:
            passage_filters = {k: v for k, v in metadata_filters.items() if k != "score"}
            limit = top_k
            while True:
                ranked = self.search(
                    query,
                    top_k=limit,
                    complexity=complexity,
                    beam_width=beam_width,
                    prune_ratio=prune_ratio,
                    recompute_embeddings=recompute_embeddings,
                    pruning_strategy=pruning_strategy,
                    expected_zmq_port=expected_zmq_port,
                    metadata_filters=passage_filters,
                    batch_size=batch_size,
                    vector_weight=vector_weight,
                    provider_options=provider_options,
                    **kwargs,
                )
                passed = self.passage_manager.filter_search_results(
                    ranked, {"score": metadata_filters["score"]}
                )
                if len(passed) >= top_k or len(ranked) < limit:
                    return passed[:top_k]
                limit *= 4

        logger.info("🔍 LeannSearcher.search() called:")
        logger.info(f"  Query: '{query}'")
        logger.info(f"  Top_k: {top_k}")
        logger.info(f"  Metadata filters: {metadata_filters}")
        logger.info(f"  Additional kwargs: {kwargs}")

        # Smart top_k detection and adjustment
        # Use PassageManager length (sum of shard sizes) to avoid
        # depending on a massive combined map
        total_docs = len(self.passage_manager)
        original_top_k = top_k
        if top_k > total_docs:
            top_k = total_docs
            logger.warning(
                f"  ⚠️  Requested top_k ({original_top_k}) exceeds total documents ({total_docs})"
            )
            logger.warning(f"  ✅ Auto-adjusted top_k to {top_k} to match available documents")
        hybrid = 0.0 < vector_weight < 1.0
        candidates = max(top_k, min(_HYBRID_POOL, complexity, total_docs)) if hybrid else top_k

        # Initialize so it's in scope for the query-log path even when only BM25 runs.
        query_embedding: Optional[np.ndarray] = None

        # Handle pure keyword search
        if vector_weight == 0.0:
            start_time = time.time()
            bm25_results = self._bm25_search(query, top_k, metadata_filters)
            # Convert BM25 results to the expected format
            results = {
                "labels": [[r.id for r in bm25_results]],
                "distances": [[r.score for r in bm25_results]],
            }
        else:
            # Perform vector search
            zmq_port = None

            # Resolve effective recompute flag for this search.
            if recompute_embeddings is not None:
                logger.warning(
                    "LeannSearcher.search(..., recompute_embeddings=...) is deprecated and "
                    "will be removed in a future version. Configure recompute at "
                    "LeannSearcher(..., recompute_embeddings=...) instead."
                )
                effective_recompute = bool(recompute_embeddings)
            else:
                effective_recompute = self.recompute_embeddings

            pool = min(total_docs, max(candidates, complexity))
            if metadata_filters and self._search_embeds_passages(effective_recompute):
                matching = self.passage_manager.known_matching_ids(metadata_filters)
                if matching is None:
                    # Reading a passage takes microseconds and embedding one milliseconds. So unless
                    # more passages should match than a search embeds, find all that match first.
                    # That needs no model, and may leave nothing to search.
                    share = self.passage_manager.matching_share(metadata_filters)
                    if share:
                        wanted = int(_FILTER_MARGIN * top_k / share)
                        pool = min(total_docs, max(pool, wanted))
                    if share * total_docs <= VISITS_PER_COMPLEXITY * pool:
                        matching = self.passage_manager.matching_ids(metadata_filters)
                if matching is not None and not matching:
                    if self._query_log_path:
                        self._log_query(query, query_embedding, top_k, [])
                    return []

            start_time = time.time()
            if effective_recompute:
                zmq_port = self.backend_impl._ensure_server_running(
                    self.meta_path_str,
                    port=expected_zmq_port,
                    enable_warmup=self._warmup,
                    use_daemon=self._use_daemon,
                    daemon_ttl_seconds=self._daemon_ttl_seconds,
                    **kwargs,
                )
            zmq_time = time.time() - start_time
            logger.info(f"  Launching server time: {zmq_time} seconds")

            start_time = time.time()

            # Extract query template from stored embedding_options with fallback chain:
            # 1. Check provider_options override (highest priority)
            # 2. Check query_prompt_template (new format)
            # 3. Check prompt_template (old format for backward compat)
            # 4. None (no template)
            query_template = None
            if provider_options and "prompt_template" in provider_options:
                query_template = provider_options["prompt_template"]
            elif "query_prompt_template" in self.embedding_options:
                query_template = self.embedding_options["query_prompt_template"]
            elif "prompt_template" in self.embedding_options:
                query_template = self.embedding_options["prompt_template"]

            query_embedding = self.backend_impl.compute_query_embedding(
                query,
                use_server_if_available=effective_recompute,
                zmq_port=zmq_port,
                query_template=query_template,
            )
            logger.info(f"  Generated embedding shape: {query_embedding.shape}")
            embedding_time = time.time() - start_time
            logger.info(f"  Embedding time: {embedding_time} seconds")

            start_time = time.time()
            backend_search_kwargs: dict[str, Any] = {
                "complexity": complexity,
                "beam_width": beam_width,
                "prune_ratio": prune_ratio,
                "recompute_embeddings": effective_recompute,
                "pruning_strategy": pruning_strategy,
                "zmq_port": zmq_port,
            }
            # Only HNSW supports batching; forward conditionally
            if self.backend_name == "hnsw":
                backend_search_kwargs["batch_size"] = batch_size

            # Merge any extra kwargs last
            backend_search_kwargs.update(kwargs)

            if metadata_filters:
                results = self._search_matching(
                    query_embedding,
                    top_k,
                    candidates,
                    metadata_filters,
                    pool,
                    **backend_search_kwargs,
                )
            else:
                results = self.backend_impl.search(
                    query_embedding,
                    candidates,
                    **backend_search_kwargs,
                )

        # Handle hybrid search
        if hybrid:
            logger.info(f"  🌟 Hybrid search enabled with vector_weight={vector_weight}")
            bm25_weight = 1.0 - vector_weight
            bm25_results = self._bm25_search(query, candidates, metadata_filters)
            # The two lists are on unrelated scales, so each is scaled to [0, 1] before weighting:
            # the vector scores after the sign correction below, from the worst (0) to the best
            # (1); the BM25 scores by the first (the best), as FTS5 scores every match above 0.
            # A passage missing from a list gets 0 from it.
            hybrid_scores: dict[str, float] = {}
            # Vector scores are similarities for inner-product metrics but
            # distances for L2 (and always for flashlib*), so distance scores
            # must be negated before fusion — fusion assumes higher-is-better.
            vector_is_distance = _vector_scores_are_distances(
                str(self.meta_data.get("backend_name", "")),
                (self.meta_data.get("backend_kwargs") or {}).get("distance_metric"),
            )
            vector_sign = -1.0 if vector_is_distance else 1.0
            if "labels" in results and "distances" in results:
                # A FAISS backend fills the end of a list shorter than asked with the label -1 and
                # a sentinel distance (IVF once removals have emptied the lists it probes).
                vector_hits = [
                    (doc_id, vector_sign * float(score))
                    for doc_id, score in zip(results["labels"][0], results["distances"][0])
                    if doc_id != "-1"
                ]
                if vector_hits:
                    worst = min(score for _, score in vector_hits)
                    span = max(score for _, score in vector_hits) - worst
                    for doc_id, score in vector_hits:
                        scaled = (score - worst) / span if span else 1.0
                        hybrid_scores[doc_id] = vector_weight * scaled
            for bm25_result in bm25_results:
                doc_id = bm25_result.id
                scaled = bm25_result.score / bm25_results[0].score
                if doc_id in hybrid_scores:
                    hybrid_scores[doc_id] += bm25_weight * scaled
                else:
                    hybrid_scores[doc_id] = bm25_weight * scaled

            sorted_hybrid = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            results["labels"] = [[doc_id for doc_id, _ in sorted_hybrid]]
            results["distances"] = [[score for _, score in sorted_hybrid]]

            logger.info(
                f"  Combined {len(hybrid_scores)} unique documents from vector and BM25 search"
            )

        search_time = time.time() - start_time
        logger.info(f"  Search time in search() LEANN searcher: {search_time} seconds")
        logger.info(f"  Backend returned: labels={len(results.get('labels', [[]])[0])} results")

        enriched_results = []
        if "labels" in results and "distances" in results:
            logger.info(f"  Processing {len(results['labels'][0])} passage IDs:")
            # Python 3.9 does not support zip(strict=...); lengths are expected to match
            for i, (string_id, dist) in enumerate(
                zip(results["labels"][0], results["distances"][0])
            ):
                try:
                    passage_data = self.passage_manager.get_passage(string_id)
                    enriched_results.append(
                        SearchResult(
                            id=string_id,
                            score=float(dist),
                            text=passage_data["text"],
                            metadata=passage_data.get("metadata", {}),
                        )
                    )

                    # Color codes for better logging
                    GREEN = "\033[92m"
                    BLUE = "\033[94m"
                    YELLOW = "\033[93m"
                    RESET = "\033[0m"

                    # Truncate text for display (first 100 chars)
                    display_text = passage_data["text"]
                    logger.info(
                        f"   {GREEN}✓{RESET} {BLUE}[{i + 1:2d}]{RESET} {YELLOW}ID:{RESET} '{string_id}' {YELLOW}Score:{RESET} {dist:.4f} {YELLOW}Text:{RESET} {display_text}"
                    )
                except KeyError:
                    RED = "\033[91m"
                    RESET = "\033[0m"
                    logger.error(
                        f"   {RED}✗{RESET} [{i + 1:2d}] ID: '{string_id}' -> {RED}ERROR: Passage not found!{RESET}"
                    )

        # Define color codes outside the loop for final message
        GREEN = "\033[92m"
        RESET = "\033[0m"
        logger.info(f"  {GREEN}✓ Final enriched results: {len(enriched_results)} passages{RESET}")

        if self._query_log_path:
            self._log_query(query, query_embedding, top_k, enriched_results)

        return enriched_results

    def _search_embeds_passages(self, recompute: bool) -> bool:
        """Whether a vector search embeds passages, which takes far longer than reading them.

        IVF, FlashLib and an unpruned HNSW index store every vector and use it even when asked to
        recompute.
        """
        if self.backend_name == "hnsw":
            return recompute and getattr(self.backend_impl, "is_pruned", True)
        return recompute and self.backend_name == "diskann"

    def _search_matching(
        self,
        query_embedding: np.ndarray,
        enough: int,
        top_k: int,
        metadata_filters: dict[str, dict[str, Union[str, int, float, bool, list]]],
        pool: int,
        complexity: int,
        **backend_kwargs: Any,
    ) -> dict[str, Any]:
        """Search the backend for the nearest `top_k` of the passages that pass the filters.

        The first search ranks `pool` passages, unless it is known which passages match. No wider
        one follows once there are `enough` of them.
        """
        total = len(self.passage_manager)

        def rank_then_filter(pool: int, matching: Optional[set[str]] = None) -> dict[str, Any]:
            # The complexity has to grow with the pool. HNSW visits as many nodes as its
            # complexity makes it, however many passages it is asked for.
            results = self.backend_impl.search(
                query_embedding, pool, complexity=pool, **backend_kwargs
            )
            ranked = list(zip(results["labels"][0], results["distances"][0]))
            if matching is None:
                matching = self.passage_manager.matching_ids(
                    metadata_filters, among=[passage_id for passage_id, _ in ranked]
                )
            hits = [hit for hit in ranked if hit[0] in matching][:top_k]
            return {
                "labels": [[passage_id for passage_id, _ in hits]],
                "distances": [[score for _, score in hits]],
            }

        matching = self.passage_manager.known_matching_ids(metadata_filters)
        if matching is None:
            # Often enough of the nearest passages match. A search of stored vectors takes
            # milliseconds, so it is worth widening before the filters are checked on every passage.
            widest = pool
            if not self._search_embeds_passages(backend_kwargs["recompute_embeddings"]):
                widest = max(pool, total // _STORED_WIDENING_LIMIT)
            while pool <= widest:
                results = rank_then_filter(pool)
                if len(results["labels"][0]) >= enough:
                    return results
                pool *= 4
            matching = self.passage_manager.matching_ids(metadata_filters)

        if not matching:
            return {"labels": [[]], "distances": [[]]}
        pool = max(top_k, complexity, _FILTER_MARGIN * enough * total // len(matching))
        while True:
            pool = min(pool, total)
            results = self.backend_impl.search_among(
                query_embedding,
                matching,
                top_k,
                complexity=pool,
                zmq_port=backend_kwargs.get("zmq_port"),
            )
            if results is None:  # not worth it, or not supported
                results = rank_then_filter(pool, matching)
                if len(results["labels"][0]) < enough and pool < total:
                    pool *= 2
                    continue
            return results

    def _log_query(
        self,
        query: str,
        query_embedding: Optional[np.ndarray],
        top_k: int,
        results: list[SearchResult],
    ) -> None:
        """Append a JSONL line to LEANN_QUERY_LOG for later benchmark replay."""
        path = self._query_log_path
        if path is None:
            return
        entry: dict[str, Any] = {
            "ts": time.time(),
            "query": query,
            "top_k": top_k,
            "results": [{"id": r.id, "score": r.score} for r in results],
        }
        if query_embedding is not None:
            entry["embedding"] = query_embedding.flatten().tolist()
        try:
            with open(path, "a", encoding="utf-8") as f:
                json.dump(entry, f)
                f.write("\n")
        except Exception as exc:
            logger.warning(f"Failed to append to query log {path}: {exc}")

    def _init_bm25(self) -> None:
        """Initialize a BM25Index, preferring a build-time artifact when present."""
        backend = self.meta_data.get("bm25_backend")
        meta_dir = Path(self.meta_path_str).parent

        if backend == "fts5":
            db_name = self.meta_data.get("bm25_db")
            if db_name:
                db_path = meta_dir / db_name
                if db_path.exists():
                    self.bm25_scorer = Fts5BM25Index(str(db_path))
                    logger.info(f"Using FTS5 BM25 index at {db_path}")
                    return
                logger.warning(
                    f"meta.json says bm25_backend=fts5 but {db_path} is missing; "
                    f"falling back to fit-on-search."
                )

        # No FTS5 artifact: build one on the fly from passages.
        db_path = meta_dir / (Path(self.meta_path_str).stem.replace(".meta", "") + ".bm25.sqlite")
        index = Fts5BM25Index(str(db_path))
        passages = []
        for passage_file in self.passage_manager.passage_files.values():
            try:
                with open(passage_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                passages.append(json.loads(line))
                            except json.JSONDecodeError as exc:
                                logger.warning(f"Skipping malformed JSONL in {passage_file}: {exc}")
            except FileNotFoundError:
                logger.warning(f"Passage file missing: {passage_file}")

        if not passages:
            logger.error(
                "No passages found for on-demand BM25 index. "
                "BM25/hybrid search will return empty results. "
                "Re-run 'leann build' to regenerate passage files."
            )
            return

        try:
            index.fit(passages)
        except (PermissionError, OSError) as exc:
            logger.error(
                f"Cannot write BM25 index to {db_path}: {exc}. "
                f"Ensure the index directory is writable, or rebuild with prebuild_bm25=True."
            )
            return

        self.bm25_scorer = index
        logger.info(f"Built FTS5 BM25 index on-demand at {db_path}")

    def _bm25_search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filters: Optional[dict[str, dict[str, Union[str, int, float, bool, list]]]] = None,
    ) -> list[SearchResult]:
        """Perform BM25 search on raw passages, or on those that pass the filters"""
        if self.bm25_scorer is None:
            self._init_bm25()
            logger.info("  BM25 scorer initialized")
        scorer = self.bm25_scorer
        if scorer is None:
            raise RuntimeError("BM25 scorer failed to initialize")
        if not metadata_filters:
            return scorer.search(query, top_k)
        limit = 4 * top_k
        while True:
            ranked = scorer.search(query, limit)
            matching = self.passage_manager.matching_ids(
                metadata_filters, among=[result.id for result in ranked]
            )
            hits = [result for result in ranked if result.id in matching]
            if len(hits) >= top_k or len(ranked) < limit:
                return hits[:top_k]
            limit *= 4

    def _passage_jsonl_files(self) -> list[str]:
        """Return the passage JSONL shards that exist on disk."""
        # PassageManager resolves these from the index metadata; a recorded shard
        # may have no JSONL on disk.
        shards: list[str] = []
        for passage_file in self.passage_manager.passage_files.values():
            if Path(passage_file).exists():
                shards.append(passage_file)
            else:
                logger.warning(f"Passage file missing: {passage_file}")
        return shards

    def _grep_search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filters: Optional[dict[str, dict[str, Union[str, int, float, bool, list]]]] = None,
    ) -> list[SearchResult]:
        """Search the decoded passage text for a case-insensitive literal query."""
        jsonl_files = self._passage_jsonl_files()
        if not jsonl_files:
            raise FileNotFoundError("No .jsonl passages file found for grep search")

        normalized_query = query.lower()
        matches = []
        for jsonl_file in jsonl_files:
            with open(jsonl_file, encoding="utf-8") as passage_file:
                for line_number, line in enumerate(passage_file, start=1):
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    text = data.get("text", "")
                    score = text.lower().count(normalized_query)
                    if score:
                        matches.append(
                            SearchResult(
                                id=data.get("id", str(line_number)),
                                text=text,
                                metadata=data.get("metadata", {}),
                                score=float(score),
                            )
                        )

        if metadata_filters:
            matches = self.passage_manager.filter_search_results(matches, metadata_filters)

        matches.sort(key=lambda x: x.score, reverse=True)
        return matches[:top_k]

    def cleanup(self):
        """Release the embedding server, backend index and BM25 resources.
        This method should be called after you're done using the searcher,
        especially in test environments or batch processing scenarios.
        On Windows, this releases file handles held by native backends
        (e.g., DiskANN memory-mapped index files).
        """
        try:
            backend = getattr(self.backend_impl, "embedding_server_manager", None)
            if backend is not None:
                backend.stop_server()
            close_fn = getattr(self.backend_impl, "close", None)
            if close_fn is not None:
                close_fn()
        finally:
            close_bm25 = getattr(self.bm25_scorer, "close", None)
            if close_bm25 is not None:
                close_bm25()
                self.bm25_scorer = None

    # Enable automatic cleanup patterns
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.cleanup()
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            # Avoid noisy errors during interpreter shutdown
            pass


class LeannChat:
    def __init__(
        self,
        index_path: str,
        llm_config: Optional[dict[str, Any]] = None,
        enable_warmup: bool = False,
        searcher: Optional[LeannSearcher] = None,
        **kwargs,
    ):
        if searcher is None:
            self.searcher = LeannSearcher(index_path, enable_warmup=enable_warmup, **kwargs)
            self._owns_searcher = True
        else:
            self.searcher = searcher
            self._owns_searcher = False
        self.llm = get_llm(llm_config)

    def ask(
        self,
        question: str,
        top_k: int = 5,
        complexity: int = 64,
        beam_width: int = 1,
        prune_ratio: float = 0.0,
        recompute_embeddings: Optional[bool] = None,
        pruning_strategy: Literal["global", "local", "proportional"] = "global",
        llm_kwargs: Optional[dict[str, Any]] = None,
        expected_zmq_port: int = 5557,
        metadata_filters: Optional[dict[str, dict[str, Union[str, int, float, bool, list]]]] = None,
        batch_size: int = 0,
        use_grep: bool = False,
        vector_weight: float = 1.0,
        **search_kwargs,
    ):
        if "gemma" in search_kwargs:
            warnings.warn(
                "ask(gemma=...) is deprecated; use vector_weight= instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            vector_weight = search_kwargs.pop("gemma")

        if llm_kwargs is None:
            llm_kwargs = {}
        search_time = time.time()
        results = self.searcher.search(
            question,
            top_k=top_k,
            complexity=complexity,
            beam_width=beam_width,
            prune_ratio=prune_ratio,
            recompute_embeddings=recompute_embeddings,
            pruning_strategy=pruning_strategy,
            expected_zmq_port=expected_zmq_port,
            metadata_filters=metadata_filters,
            use_grep=use_grep,
            vector_weight=vector_weight,
            batch_size=batch_size,
            **search_kwargs,
        )
        search_time = time.time() - search_time
        logger.info(f"  Search time: {search_time} seconds")
        context = "\n\n".join([r.text for r in results])
        prompt = (
            "Here is some retrieved context that might help answer your question:\n\n"
            f"{context}\n\n"
            f"Question: {question}\n\n"
            "Please provide the best answer you can based on this context and your knowledge."
        )

        logger.info("The context provided to the LLM is:")
        logger.info(f"{'Relevance':<10} | {'Chunk id':<10} | {'Content':<60} | {'Source':<80}")
        logger.info("-" * 150)
        for r in results:
            chunk_relevance = f"{r.score:.3f}"
            chunk_id = r.id
            chunk_content = r.text[:60]
            chunk_source = r.metadata.get("source", "")[:80]
            logger.info(
                f"{chunk_relevance:<10} | {chunk_id:<10} | {chunk_content:<60} | {chunk_source:<80}"
            )
        ask_time = time.time()
        ans = self.llm.ask(prompt, **llm_kwargs)
        ask_time = time.time() - ask_time
        logger.info(f"  Ask time: {ask_time} seconds")
        return ans

    def start_interactive(self):
        """Start interactive chat session."""
        session = create_api_session()

        def handle_query(user_input: str):
            response = self.ask(user_input)
            print(f"Leann: {response}")

        session.run_interactive_loop(handle_query)

    def cleanup(self):
        """Explicitly cleanup embedding server resources.

        This method should be called after you're done using the chat interface,
        especially in test environments or batch processing scenarios.
        """
        # Only stop the embedding server if this LeannChat instance created the searcher.
        # When a shared searcher is passed in, avoid shutting down the server to enable reuse.
        if getattr(self, "_owns_searcher", False) and hasattr(self.searcher, "cleanup"):
            self.searcher.cleanup()

    # Enable automatic cleanup patterns
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.cleanup()
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


# Register installed ``leann-backend-*`` packages. This used to live in
# ``leann/__init__.py``; it runs here so that anything importing ``leann.api``
# (directly or through the lazy package attributes) still sees every backend.
autodiscover_backends()
