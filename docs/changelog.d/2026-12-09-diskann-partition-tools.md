## 2026-12-09: DiskANN Linux wheel ships its graph partition tools

- With recompute on (the CLI default), `leann build --backend-name diskann` partitions the index
  after the graph build: two command-line tools from the DiskANN submodule, `partitioner` and
  `index_relayout`, rewrite the graph so that `_disk.index`, which holds the full vectors, can be
  deleted. The wheels shipped neither tool, and `graph_partition.py` looked for them in a DiskANN
  source checkout and otherwise tried to build them there with `build.sh`, so every such build
  from a wheel failed after the graph build and product-quantization training with
  `Failed to build executables` (#448).
- The Linux wheel now builds `partitioner` (Boost.program_options linked statically) and
  installs it with DiskANN's `index_relayout` in `leann_backend_diskann/bin`, where
  `graph_partition.py` runs them. Linux builds from source therefore need the static
  Boost.program_options library, which `libboost-all-dev` in the documented setup provides.
  `GraphPartitioner` and `partition_graph` no longer take `build_type`, which only chose the
  source-checkout build directory. The macOS and Windows wheels do not ship the tools yet; use
  `--no-recompute` there.
- CI builds a DiskANN index with `is_recompute=True` from the Linux x86_64 wheel and checks
  that the partitioned graph replaced `_disk.index`.
