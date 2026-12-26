"""Build the flat Klone snapshot from an organized checkout and private prompt design."""
import argparse
import hashlib
from pathlib import Path
import shutil

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parents[1]
MANIFEST = PILOT / "placement.sha256"
DEFAULT_DESIGN = ROOT / "amr_audit_20261222/snapshot.BdZIir/amr_placement_20261222_v1/design.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(name):
    if name.startswith("test_"):
        return ROOT / "tests" / name
    return ROOT / "src" / name


def stage(dest, design=DEFAULT_DESIGN):
    if sha(MANIFEST) != "37c54ab3c4964a35df73b3879f9a4c960b50996aaaa86a945f743552badfc2f3":
        raise ValueError("Wrong historical code manifest")
    files = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split()
        if name == "design.json":
            path = design
        elif name.endswith((".py", "LICENSE")):
            path = source(name)
        else:
            continue
        if sha(path) != digest:
            raise ValueError(f"Checksum mismatch in {path}")
        files[name] = path

    for name in ("fresh_objectives.py", "fresh_train.py", "fresh.sbatch", "fresh_protocol.md",
                 "fresh_score.py", "check_fresh_cpu.py", "audit_fresh.py"):
        files[name] = PILOT / name
    for name in ("test_fresh.py", "quality_reward.py"):
        files[name] = source(name)

    dest.mkdir()
    for name, path in files.items():
        (dest / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest / name)
    manifest = dest / "code.sha256"
    manifest.write_text("".join(f"{sha(dest / k)}  {k}\n" for k in sorted(files)))
    print(dest, sha(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN,
                        help="Archived pilot design.json (contains private prompts)")
    args = parser.parse_args()
    if not args.design.is_file():
        parser.error("Supply the archived design.json with --design. It is excluded from Git.")
    stage(args.destination, args.design)
