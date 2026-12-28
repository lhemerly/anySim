#!/usr/bin/env bash
# Download a completed VM dataset into a new local directory. Never close a user's session.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=${1:?Usage: benchmarks/colab/fetch.sh SESSION NEW_DIRECTORY}
dest=${2:?Specify a new, empty destination for the raw files}
if [[ -e $dest ]]; then
    echo "Destination exists. Choose a fresh directory." >&2
    exit 1
fi
colab exec -s "$session" --timeout 180 -f benchmarks/colab/export.py
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
colab download -s "$session" /content/anysim-export/SHA256SUMS "$stage/SHA256SUMS"
while read -r digest part; do
    [[ $part =~ ^batch-[0-9]{3}\.bin$ && $digest =~ ^[0-9a-f]{64}$ ]] || exit 1
    for attempt in 1 2 3; do
        if colab download -s "$session" "/content/anysim-export/$part" "$stage/$part" && \
           (cd "$stage" && printf '%s  %s\n' "$digest" "$part" | sha256sum --check --quiet); then
            break
        fi
        printf 'Part %s failed on attempt %d\n' "$part" "$attempt" >&2
    done
done < "$stage/SHA256SUMS"
(cd "$stage" && sha256sum --check SHA256SUMS && cat batch-*.bin > results.tar)
python3 - "$stage/results.tar" "$dest" <<'PY'
import sys, tarfile
from pathlib import Path

with tarfile.open(sys.argv[1]) as tar:
    names = set()
    for item in tar.getmembers():
        path = Path(item.name)
        if (path.is_absolute() or ".." in path.parts or item.name in names
                or path.suffix not in (".json", ".npz")
                or not (item.isfile() or (item.islnk() and item.linkname in names))):
            raise ValueError(item.name)
        names.add(item.name)
    if not names or len(names) % 2:
        raise ValueError("expected result pairs")
    tar.extractall(sys.argv[2], filter="data")
print("Downloaded", len(names)//2, "result pairs.")
PY
