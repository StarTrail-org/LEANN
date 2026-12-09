## 2026-12-05: `leann remove` deletes an app index's graph and ID map

- An app-format index (`<dir>/<name>.leann`, as the apps build it) was removed by globbing
  `<name>.leann*`, but the ID map and the HNSW, IVF and FlashLib backends name their files by the
  stem: `<name>.ids.txt`, `<name>.index`, `<name>.ivf_id_map.json`, `<name>.flashlib.npy` and so
  on. Those files stayed behind after "App index ... removed successfully", and `leann list` left
  them out of the size it shows.
- Removal, `leann list` and the sizes `leann remove` shows for several matches now include those
  files by name. A wider `<name>.*` glob would also match the files of another index such as
  `<name>.v2.leann`, or a user file next to the index. DiskANN's files, which its native library
  names, are not covered.
