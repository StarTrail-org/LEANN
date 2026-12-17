## 2026-12-08: DiskANN Linux x86_64 wheel builds without a system oneMKL

- The wheel linked oneMKL as `mkl_rt`, which loads the rest of oneMKL at run time, and shipped
  `libmkl_rt` alone, so DiskANN index builds failed on machines without oneMKL (#448). It now
  links the static oneMKL archives, as the Windows build does.
- CI builds and searches a small DiskANN index from the Linux x86_64 wheel with oneMKL off the
  library path.
