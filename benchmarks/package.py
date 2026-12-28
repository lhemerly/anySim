"""Build the reproducible comparison archive from the portable engine and verified pairs."""

import hashlib
import json
import tarfile
from pathlib import Path


class PublicArchive(tarfile.TarFile):
    """Omit local account and group names and make data files readable on extraction."""

    def addfile(self, tarinfo, fileobj=None):
        tarinfo.uname = tarinfo.gname = ""
        tarinfo.uid = tarinfo.gid = 0
        tarinfo.mode = 0o755 if tarinfo.isdir() or tarinfo.mode & 0o111 else 0o644
        super().addfile(tarinfo, fileobj)


BUILD = Path("build")
BENCH = Path("benchmarks")
RESULTS = BENCH / "results"
root = "anysim/"
archive = BUILD / "anysim-comparison.tar.gz"
COLAB = BENCH / "colab"
for reports in (RESULTS, COLAB / "results"):
    if not json.loads((reports / "summary.json").read_text())["complete"]:
        raise RuntimeError(f"Refusing to package a partial measurement set in {reports}")

# All evidence paths come from the verification manifest. Secondary copies of
# identical NPZ replays use in-archive hard links. Stock MJX diagnostics have
# a separate manifest. Exclude caches, external wheels and development logs.
with PublicArchive.open(archive.with_suffix(".tmp"), "w:gz", compresslevel=5) as dest:
    with tarfile.open(BUILD / "anysim-linux-x86_64.tar.gz") as core:
        for entry in core:
            dest.addfile(entry, core.extractfile(entry) if entry.isfile() else None)
    for path in [
        BENCH / "package.py",
        BENCH / "crosscheck.py",
        BENCH / "run.sh",
        BENCH / "setup.sh",
        BENCH / "verify.sh",
        BENCH / "fixtures",
        BENCH / "env",
        BUILD / "matchbench",
        BUILD / "stabilize.spv",
        BUILD / "gait.spv",
    ]:
        dest.add(path, arcname=root + str(path))
    for directory in (BENCH / "adapters", COLAB):
        for path in sorted(directory.glob("*")):
            if path.is_file() and path.suffix in (".py", ".c", ".in", ".js", ".sh"):
                dest.add(path, arcname=root + str(path))
    prior = {}
    entries = (RESULTS / "SHA256SUMS").read_text().splitlines()
    diagnostic_manifest = RESULTS / "mjx-stock" / "SHA256SUMS"
    if diagnostic_manifest.exists():
        entries.extend(diagnostic_manifest.read_text().splitlines())
    for manifest in ("SHA256SUMS", "DIAGNOSTIC-SHA256SUMS"):
        for line in (COLAB / "results" / manifest).read_text().splitlines():
            digest, relative = line.split("  ", 1)
            entries.append(f"{digest}  colab/{relative}")
    for line in entries:
        digest, relative = line.split("  ", 1)
        base = BUILD / "comparison"
        source = base / relative
        if not source.resolve().is_relative_to(base.resolve()) or source.suffix not in (".json", ".npz"):
            raise ValueError(relative)
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Measurement changed after verification: {relative}")
        arcname = root + str(source)
        if digest in prior:
            entry = dest.gettarinfo(str(source), arcname=arcname)
            entry.type = tarfile.LNKTYPE
            entry.size = 0
            entry.linkname = prior[digest]
            dest.addfile(entry)
        else:
            dest.add(source, arcname=arcname)
            prior[digest] = arcname
archive.with_suffix(".tmp").replace(archive)
for path in [archive, BUILD / "anysim-linux-x86_64.tar.gz"]:
    path.with_suffix(".gz.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n"
    )
    print(path, path.stat().st_size)
