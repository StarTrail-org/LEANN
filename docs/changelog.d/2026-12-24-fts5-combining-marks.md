## 2026-12-24: Keep words with combining marks whole in BM25 search

- BM25 treated combining marks as separators, so words in Hindi, Tamil, Bengali and other scripts
  that write vowels as marks were cut into single letters: searching for `किताब` matched every
  passage with a `क`, `त` or `ब`. Vocalized Arabic and Hebrew words did not match their plain
  spelling. Thai, Lao, Burmese and Khmer have no spaces between words, so a word inside a sentence
  was often not found. This affects searches with `vector_weight` below 1.0.
- Marks are now part of the word, Arabic and Hebrew vowel marks are ignored, and Thai, Lao, Burmese
  and Khmer text is indexed as single letters and letter pairs.
- Existing indexes keep working as before. Rebuild with `leann build --force` to get the new
  matching.
