# Changelog fragments

One file per pull request. `docs/CHANGELOG.md` is assembled from these at release
time, so **no pull request should edit `docs/CHANGELOG.md` directly**.

## Why

`docs/CHANGELOG.md` is append-only and every entry goes at the bottom, so any two
pull requests that both add an entry touch the same lines. That makes a review
queue quadratic: each merge re-conflicts every pull request still open, even when
none of the code overlaps. In December 2026 this put eleven open pull requests in
`CONFLICTING` at once, none of them for a reason to do with their own changes.

A `merge=union` driver was tried first (#504) and is not enough:

- GitHub does not apply `.gitattributes` merge drivers to its server-side merge,
  so a pull request still shows as conflicting however the merge resolves locally.
- Where it does apply, it concatenates both sides in branch order, not date
  order. Measured on nine of the ten branches in that queue, it placed a
  `2026-12-02` entry above an existing `2026-11-28` one, breaking the
  chronological order this file is supposed to keep.

A separate file per pull request has neither problem: two pull requests never
touch the same path, so there is nothing to resolve, and ordering is decided once
at assembly time from the dates.

## Adding an entry

Create `docs/changelog.d/<YYYY-MM-DD>-<short-slug>.md` holding exactly the block
you would otherwise have appended to the changelog:

```markdown
## 2026-12-07: Short summary in the imperative

- What was wrong, concretely, and what it cost the user.
- What changed.
```

The date in the filename must match the date in the `##` heading. Use the date
the work landed. Follow the Self-Contained Principle in `CLAUDE.md`: the entry
has to make sense to someone who has not read the pull request.

Only significant changes need an entry (new features, breaking changes, important
fixes), the same bar as before.

Check your fragment before pushing:

```bash
python scripts/changelog.py check
```

## At release time

```bash
python scripts/changelog.py release
```

This appends every fragment to `docs/CHANGELOG.md` in date order, oldest first,
and deletes the fragments it consumed. Commit that result as part of the release.
