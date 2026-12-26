## 2026-12-07: Changelog entries are one file per pull request

- `docs/CHANGELOG.md` is append-only and every entry goes at the bottom, so two pull requests
  that both added an entry touched the same lines and conflicted even when none of their code
  overlapped. Merging a batch made the queue quadratic: each merge re-conflicted every pull
  request still open. On 2026-12-07 this left eleven open pull requests in `CONFLICTING` at
  once, none of them for a reason to do with their own changes.
- The `merge=union` driver added for this in #504 was not enough, and is now removed. GitHub
  does not apply `.gitattributes` merge drivers to its server-side merge, so a pull request
  still showed as conflicting however the merge resolved locally; and where the driver did
  apply, it concatenated in branch order rather than date order, placing a `2026-12-02` entry
  above an existing `2026-11-28` one on nine of the ten branches it was measured on.
- A pull request now adds `docs/changelog.d/<YYYY-MM-DD>-<slug>.md` holding the same
  `## YYYY-MM-DD: summary` block as before. Two pull requests never touch the same path, so
  there is nothing to resolve, and order is decided once at assembly time from the dates.
- `scripts/changelog.py release`, which `scripts/release.sh` now runs, appends every fragment
  to `docs/CHANGELOG.md` oldest first and deletes the fragments it consumed.
  `scripts/changelog.py check` validates fragments and is what CI runs; it rejects a pull
  request that edits `docs/CHANGELOG.md` directly, exempting a release because that consumes
  fragments in the same commit.
