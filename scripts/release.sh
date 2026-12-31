#!/bin/bash

if [ $# -eq 0 ]; then
    echo "Usage: $0 <version>"
    echo "Example: $0 0.1.1"
    exit 1
fi

VERSION=$1

# Update version
./scripts/bump_version.sh $VERSION

# Fold this release's changelog fragments into docs/CHANGELOG.md and delete them.
# Pull requests add docs/changelog.d/<date>-<slug>.md rather than editing the
# changelog, so this is the step that actually writes it. See
# docs/changelog.d/README.md.
python3 scripts/changelog.py release || exit 1

# Commit and push
git add . && git commit -m "chore: bump version to $VERSION" && git push

# Create release (triggers CI)
gh release create v$VERSION --generate-notes
