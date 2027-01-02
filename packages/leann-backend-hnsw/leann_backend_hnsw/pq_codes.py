"""PQ codes for the HNSW two-level search (``prune_ratio``).

The faiss fork's search scores each step's unvisited neighbors with these codes and asks the
embedding server only for the best ones (LEANN paper, section 4.1). Its loader,
``HNSW::load_pq_pruning_data``, reads DiskANN's PQ file layout with one extra dimension, and the
search turns the query ``q`` into ``[q / |q|, 0]`` minus the stored centroid.

A passage ``x`` is stored as ``[x, t]``: all chunks but the last quantize ``x``, and the last chunk
holds only ``t``, chosen so that ``|x~|^2 + t^2`` is the same for every passage, ``x~`` being the
passage's own PQ reconstruction. The PQ distance is then ``1 + C - 2 q.x~ / |q|``, so the codes rank
passages by inner product with the query, whatever their norms. DiskANN's form for inner
products, ``[x / r, sqrt(1 - |x|^2 / r^2)]``, is exact before quantization, but its quantization
error in ``|x|^2`` is not cancelled, and with contriever embeddings it ranked the exact top 10 far
worse at the same size.
"""

import hashlib
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np

PQ_FORMAT = 1  # the layout above; recorded in the index metadata by pq_record()
PQ_CENTROIDS = 256  # one byte per chunk; the fork's distance table has 256 entries per chunk
# The k-means settings are faiss's defaults (ClusteringParameters): at most 256 training points
# per centroid, 25 iterations.
_SAMPLE_ROWS = 256 * PQ_CENTROIDS
_KMEANS_ITERATIONS = 25
_SEED = 1234  # fixed, so that a rebuild of the same passages writes the same codes
_ENCODE_ROWS = 8192  # keeps the encoder's temporaries in tens of MB, whatever the corpus size


def pq_paths(index_dir: Path, index_prefix: str) -> tuple[Path, Path, Path]:
    """Pivots and codes in DiskANN's layout and names, and the norm the last chunk completes."""
    stem = index_dir / index_prefix
    return (
        Path(f"{stem}_pq_pivots.bin"),
        Path(f"{stem}_pq_compressed.bin"),
        Path(f"{stem}_pq_max_norm.bin"),
    )


def _kmeans(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``PQ_CENTROIDS`` centroids of ``points`` by Lloyd's algorithm, started from sampled points.

    In NumPy, not with the bundled faiss: faiss's k-means calls BLAS, which the HNSW build and
    search never do, and in the Linux wheel of 0.3.9 that call ends the process (the wheel
    bundles oneMKL without the kernels it loads at run time).
    """
    centroids = points[rng.choice(len(points), PQ_CENTROIDS, replace=False)]
    for _ in range(_KMEANS_ITERATIONS):
        nearest = ((centroids * centroids).sum(1) - 2.0 * points @ centroids.T).argmin(1)
        sums = np.zeros_like(centroids)
        np.add.at(sums, nearest, points)
        counts = np.bincount(nearest, minlength=PQ_CENTROIDS)
        used = counts > 0  # an empty cluster keeps its centroid
        centroids[used] = sums[used] / counts[used, None]
    return centroids


def _encode(rows, centroid, pivots, offsets):
    """Codes of the chunks over ``x`` and the squared norms of the reconstructions."""
    n_chunks = len(offsets) - 2
    codes = np.empty((len(rows), n_chunks + 1), dtype=np.uint8)
    norms2 = np.zeros(len(rows), dtype=np.float64)
    for start in range(0, len(rows), _ENCODE_ROWS):
        x = rows[start : start + _ENCODE_ROWS] - centroid[:-1]
        for c in range(n_chunks):
            a, b = offsets[c], offsets[c + 1]
            piv = pivots[:, a:b]
            best = ((piv * piv).sum(1)[None, :] - 2.0 * x[:, a:b] @ piv.T).argmin(1)
            codes[start : start + len(x), c] = best
            recon = piv + centroid[a:b]
            norms2[start : start + len(x)] += (recon * recon).sum(1)[best]
    return codes, norms2


def _encode_norm(codes, norms2, max_norm2, pivots) -> None:
    """The last chunk's code: the level of ``t^2`` nearest to ``C - |x~|^2`` (levels ascend)."""
    levels = pivots[:, -1].astype(np.float64) ** 2
    target = max_norm2 - norms2
    upper = np.clip(np.searchsorted(levels, target), 1, PQ_CENTROIDS - 1)
    nearer_lower = target - levels[upper - 1] <= levels[upper] - target
    codes[:, -1] = np.where(nearer_lower, upper - 1, upper)


def write_pq_files(data: np.ndarray, index_dir: Path, index_prefix: str, pq_bytes: int) -> None:
    """Train the codebook on a sample of ``data`` and write the PQ files for all its rows."""
    n, d = data.shape
    if n < PQ_CENTROIDS:
        raise ValueError(f"PQ codes need at least {PQ_CENTROIDS} passages, got {n}.")
    if not 2 <= pq_bytes <= d + 1:
        raise ValueError(f"pq_bytes must be between 2 and {d + 1} for {d}-dimensional embeddings.")

    rng = np.random.default_rng(_SEED)
    train = data[np.sort(rng.choice(n, min(n, _SAMPLE_ROWS), replace=False))]
    centroid = np.append(train.mean(axis=0), 0.0).astype(np.float32)
    train -= centroid[:-1]
    offsets = np.append(np.linspace(0, d, pq_bytes).round(), d + 1).astype(np.uint32)
    pivots = np.zeros((PQ_CENTROIDS, d + 1), dtype=np.float32)
    for c in range(pq_bytes - 1):
        a, b = offsets[c], offsets[c + 1]
        pivots[:, a:b] = _kmeans(train[:, a:b], rng)
    codes, norms2 = _encode(data, centroid, pivots, offsets)
    max_norm2 = float(norms2.max())
    # The centroid's last coordinate is 0, so the last chunk's pivots are the values of t.
    pivots[:, d] = np.sqrt(np.linspace(0.0, max_norm2 - norms2.min(), PQ_CENTROIDS))
    _encode_norm(codes, norms2, max_norm2, pivots)

    pivots_path, codes_path, norm_path = pq_paths(index_dir, index_prefix)
    blocks = [
        struct.pack("<ii", PQ_CENTROIDS, d + 1) + pivots.tobytes(),
        struct.pack("<ii", d + 1, 1) + centroid.tobytes(),
        struct.pack("<ii", pq_bytes + 1, 1) + offsets.tobytes(),
    ]
    # Header: 4 offsets (three blocks and the end of file), as DiskANN writes it.
    positions = np.cumsum([8 + 4 * 8] + [len(b) for b in blocks]).tolist()
    # The codebook first and the codes last, each file replaced whole. The metadata, written
    # after the graph, records the codebook's hash, so a rebuild stopped at any point leaves the
    # old files or a codebook the old metadata does not match, never codes read with a codebook
    # they were not encoded with.
    _replace_file(norm_path, [struct.pack("<iid", 1, 1, max_norm2)])
    _replace_file(pivots_path, [struct.pack("<ii4Q", 4, 1, *positions), *blocks])
    _replace_file(codes_path, [struct.pack("<II", n, pq_bytes), codes.tobytes()])


def _replace_file(path: Path, chunks: list[bytes]) -> None:
    """Write ``path`` whole or not at all: a temporary file beside it, synced, then renamed."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.writelines(chunks)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_block(buf: bytes, pos: int, dtype) -> np.ndarray:
    """The matrix that a block of the pivots file holds after its rows and columns."""
    rows, cols = struct.unpack_from("<ii", buf, pos)
    return np.frombuffer(buf, dtype=dtype, count=rows * cols, offset=pos + 8).reshape(rows, cols)


def append_pq_codes(index_dir: Path, index_prefix: str, rows: np.ndarray) -> int:
    """Encode passages added to an index with the codebook trained at build time; return the
    number of codes."""
    pivots_path, codes_path, norm_path = pq_paths(index_dir, index_prefix)
    buf = pivots_path.read_bytes()
    pos = struct.unpack_from("<4Q", buf, 8)
    pivots = _read_block(buf, pos[0], np.float32)
    centroid = _read_block(buf, pos[1], np.float32).ravel()
    offsets = _read_block(buf, pos[2], np.uint32).ravel()
    (max_norm2,) = struct.unpack_from("<d", norm_path.read_bytes(), 8)
    codes, norms2 = _encode(rows, centroid, pivots, offsets)
    # A passage whose reconstruction is longer than any of the build's gets t = 0.
    _encode_norm(codes, norms2, max_norm2, pivots)
    n_old = count_pq_codes(codes_path)
    with open(codes_path, "r+b") as f:
        f.write(struct.pack("<I", n_old + len(rows)))
        f.seek(0, 2)
        f.write(codes.tobytes())
    return n_old + len(rows)


def _codes_header(codes_path: Path) -> tuple[int, int, bool]:
    """The number of codes, their size in bytes, and whether the file holds all of them."""
    with open(codes_path, "rb") as f:
        n, n_chunks = struct.unpack("<II", f.read(8))
    return n, n_chunks, codes_path.stat().st_size == 8 + n * n_chunks


def count_pq_codes(codes_path: Path) -> int:
    """The number of codes in ``codes_path``, checked against the file's size."""
    n, _, complete = _codes_header(codes_path)
    # An append cut short leaves fewer codes than the header counts, and the fork's loader
    # aborts the process on a short read.
    if not complete:
        raise RuntimeError(f"{codes_path} is incomplete; rebuild the index.")
    return n


def _codebook_sha256(index_dir: Path, index_prefix: str) -> str:
    pivots_path, _, norm_path = pq_paths(index_dir, index_prefix)
    return hashlib.sha256(pivots_path.read_bytes() + norm_path.read_bytes()).hexdigest()


def pq_record(index_dir: Path, index_prefix: str) -> dict:
    """What the index metadata records about the PQ files, for ``check_pq_codes``."""
    _, codes_path, _ = pq_paths(index_dir, index_prefix)
    count, pq_bytes, _ = _codes_header(codes_path)
    return {
        "format": PQ_FORMAT,
        "pq_bytes": pq_bytes,
        "count": count,
        "codebook_sha256": _codebook_sha256(index_dir, index_prefix),
    }


def check_pq_codes(
    index_dir: Path, index_prefix: str, record: Optional[dict], ntotal: int
) -> Optional[str]:
    """What is wrong with the PQ files for a graph of ``ntotal`` nodes, in plain words, or None
    if they can be used.

    LEANN 0.3.9 and earlier ignore the PQ files and keep the metadata's record unchanged when
    they add passages, so the record and the graph's size are what reveal codes left behind.
    """
    if not record:
        return (
            "the metadata of this index does not record its PQ codes, so they cannot be checked "
            "against the graph"
        )
    if record.get("format") != PQ_FORMAT:
        return (
            f"the PQ codes of this index are in format {record.get('format')}, and this version "
            f"of LEANN reads format {PQ_FORMAT}"
        )
    for path in pq_paths(index_dir, index_prefix):
        if not path.exists():
            return f"the PQ file {path.name} of this index is missing"
    _, codes_path, _ = pq_paths(index_dir, index_prefix)
    count, pq_bytes, complete = _codes_header(codes_path)
    if not complete:
        return f"the PQ codes file {codes_path.name} of this index is incomplete"
    if pq_bytes != record.get("pq_bytes"):
        return (
            f"the PQ codes of this index have {pq_bytes} bytes each, and its metadata records "
            f"{record.get('pq_bytes')}"
        )
    if not (count == record.get("count") == ntotal):
        problem = (
            f"the PQ codes of this index no longer match it: the codes file holds {count} codes, "
            f"the metadata records {record.get('count')}, and the graph has {ntotal} passages"
        )
        if count == record.get("count") < ntotal:
            problem += " (passages were added without codes, for example by LEANN 0.3.9)"
        return problem
    if _codebook_sha256(index_dir, index_prefix) != record.get("codebook_sha256"):
        return (
            "the PQ codebook of this index is not the one its metadata records, so its codes "
            "may have been encoded with another codebook"
        )
    return None
