## 2026-12-05: The HNSW embedding server keeps the passage embeddings it recomputes

- On a pruned HNSW index every passage a search or an insertion visits is embedded again by the
  embedding server, which used to drop each vector once it had answered. The searches of one
  daemon visit many of the same passages, and `update_index()` asks for nearly the same ones
  for every chunk it inserts. The server now keeps the vectors it has computed, by graph label,
  and embeds only the labels it does not hold. A label names the same passage for the life of
  a server: the server reads the id map and passage offsets once, and the manager starts a new
  server when the passage files change. The manager detects that change from each file's size
  and modification time, so a passage file rewritten in place with the same size and its
  modification time restored keeps its server; such a server used to read the text from disk
  for every request, and with the cache it can return the vector of the earlier text.
- The cache is least recently used and holds at most `LEANN_HNSW_EMBEDDING_CACHE_MB` MiB of
  vectors (default 128; `0` keeps none). Missing passages and empty texts keep their replies
  and are not cached, and neither is a vector with NaN or Inf, so a faulty embedding affects
  only the request that computed it. The DiskANN server is unchanged.
- On CPU with `all-MiniLM-L6-v2`, `leann build` adding a 45-chunk file to a 3,589-chunk index
  embedded 3,609 passages instead of 82,853 and took 110 s instead of 1,744 s, and wrote a
  byte-identical index. Building that index from scratch embeds each passage once and took 84 s;
  on an index this small the 45 insertions visit nearly every passage (3,609 of 3,634), so with
  the cache the add takes 1.3 times as long as a rebuild, where it took 21 times as long.
  30 searches of LEANN's own sources through one daemon embedded 3,548 passages instead of
  25,117; the same ten passages came back in the same order for every query.
