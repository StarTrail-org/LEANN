## 2026-12-26: Stop reading metadata strings with underscores as numbers

- Python's number parsing skips underscores, so the labels `"1_12"`, `"11_2"` and `"112"` were all
  compared as the number 112. A filter such as `{"section": {"==": "1_12"}}` also returned passages
  from section `11_2`, `!=` and `not_in` left them out, and `<` and `>` ordered `"11_2"` after
  `"2_1"`.
- Strings with an underscore are now compared as text. This also applies to numbers written as
  strings with underscores, such as `"1_000"`.
