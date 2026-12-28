"""Package only completed timing pairs from the ephemeral VM for Colab CLI download."""

import hashlib
import tarfile
from pathlib import Path


def package(root: Path, target: Path):
    checked = {}
    paths = sorted(root.rglob("*.json"))
    if not paths:
        raise ValueError("no benchmark results")
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "results.tar"
    with tarfile.open(archive, "w") as stream:
        for meta in paths:
            for path in (meta, meta.with_suffix(".npz")):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"missing or invalid measurement file {path}")
                digest = hashlib.sha256(path.read_bytes()).digest()
                name = path.relative_to(root).as_posix()
                if digest in checked:
                    # Several independent timing groups have exactly the same replay.
                    entry = stream.gettarinfo(str(path), arcname=name)
                    entry.type = tarfile.LNKTYPE
                    entry.size = 0
                    entry.linkname = checked[digest]
                    stream.addfile(entry)
                else:
                    stream.add(path, arcname=name)
                    checked[digest] = name
    entries = []
    with archive.open("rb") as f:
        while chunk := f.read(12 * 1024 * 1024):
            filename = f"batch-{len(entries):03d}.bin"
            (target / filename).write_bytes(chunk)
            entries.append(f"{hashlib.sha256(chunk).hexdigest()}  {filename}")
    (target / "SHA256SUMS").write_text("\n".join(entries) + "\n")
    print(len(paths), "measurement pairs in", len(entries), "parts", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    package(Path("/content/anysim/results"), Path("/content/anysim-export"))
