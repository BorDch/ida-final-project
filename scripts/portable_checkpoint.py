"""Build and verify a separate, path-portable copy of saved SECOM evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "results/experiments"
PORTABLE = PROJECT / "portable_evidence/results/experiments"
MANIFEST = PROJECT / "portable_evidence/provenance.json"


def digest(path: Path) -> str:
    """Return a file's SHA-256 without changing it."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_paths() -> list[Path]:
    """Select fingerprinted evidence and the final Batch 001 run chain."""

    selected = set()
    for group, name in (
        ("batch_002", "artifact_fingerprints_final.json"),
        ("deep_validation_001", "artifact_fingerprints.json"),
    ):
        base = SOURCE / group
        fingerprints = json.loads((base / name).read_text())["sha256"]
        selected.update(base / relative for relative in fingerprints)

    selected.update((SOURCE / "pca_correction_001").iterdir())
    report = SOURCE / "batch_001/reports/20261205T143657Z-2ff102c6"
    selected.update(path for path in report.rglob("*") if path.is_file())
    with (report / "attempts.csv").open(newline="") as stream:
        for attempt in csv.DictReader(stream):
            historical = Path(attempt["run_dir"])
            run_dir = SOURCE / "batch_001" / historical.parts[-2] / historical.parts[-1]
            selected.update(path for path in run_dir.parent.rglob("*") if path.is_file())

    selected.update((SOURCE / "batch_002" / name) for name in (
        "artifact_fingerprints_final.json", "candidate_manifest.json",
    ))
    selected.add(SOURCE / "deep_validation_001/artifact_fingerprints.json")
    return sorted(selected)


def portable_bytes(path: Path) -> tuple[bytes, str]:
    """Replace only this checkout's root in run-directory references."""

    original = path.read_bytes()
    root = str(PROJECT).encode()
    if root not in original:
        return original, "byte-identical copy"

    relative = path.relative_to(SOURCE).as_posix()
    allowed = (
        relative == "batch_001/reports/20261205T143657Z-2ff102c6/attempts.csv"
        or relative == "batch_002/attempt_log.csv"
        or relative.startswith("batch_002/events/")
        or relative.startswith("batch_002/audit_checkpoints/")
        or relative.startswith("batch_002/reports/") and relative.endswith("/attempt_log.csv")
    )
    if not allowed:
        raise ValueError(f"Unexpected machine path in {path}")

    result = original.replace(root + b"/", b"portable_evidence/")
    if root in result or b"/home/" in result:
        raise ValueError(f"Unresolved machine path in {path}")
    return result, "run_dir references changed to portable_evidence-relative paths"


def build() -> None:
    """Create copies and a correspondence manifest; never write source files."""

    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)

    records = []
    for original in selected_paths():
        if not original.is_file() or original.is_symlink():
            raise ValueError(f"Unavailable regular file: {original}")
        relative = original.relative_to(SOURCE)
        copy = PORTABLE / relative
        content, transformation = portable_bytes(original)
        copy.parent.mkdir(parents=True, exist_ok=True)
        with copy.open("xb") as stream:
            stream.write(content)
        records.append({
            "original": original.relative_to(PROJECT).as_posix(),
            "historical_sha256": digest(original),
            "portable": copy.relative_to(PROJECT).as_posix(),
            "portable_sha256": digest(copy),
            "transformation": transformation,
            "reason": "remove machine-specific run root" if content != original.read_bytes()
                      else "retain scientific bytes",
        })

    MANIFEST.write_text(json.dumps({"schema_version": 1, "files": records}, indent=2) + "\n")
    print(f"Created {len(records)} portable copies; {sum(r['transformation'] != 'byte-identical copy' for r in records)} transformed")


def verify(require_originals: bool) -> None:
    """Check every portable hash and exact equivalence after path normalization."""

    records = json.loads(MANIFEST.read_text())["files"]
    assert len(records) == len({item["portable"] for item in records})
    for item in records:
        portable = PROJECT / item["portable"]
        assert portable.is_file()
        assert digest(portable) == item["portable_sha256"], portable
        assert b"/home/" not in portable.read_bytes(), portable
        if require_originals:
            original = PROJECT / item["original"]
            assert digest(original) == item["historical_sha256"], original
            expected, transformation = portable_bytes(original)
            assert portable.read_bytes() == expected, portable
            assert item["transformation"] == transformation, portable

    for group, filename in (
        ("batch_002", "artifact_fingerprints_final.json"),
        ("deep_validation_001", "artifact_fingerprints.json"),
    ):
        reference = json.loads((PORTABLE / group / filename).read_text())["sha256"]
        mapped = {Path(item["portable"]).relative_to(Path("portable_evidence/results/experiments") / group).as_posix(): item
                  for item in records if Path(item["portable"]).is_relative_to(Path("portable_evidence/results/experiments") / group)}
        for name, historical_hash in reference.items():
            assert mapped[name]["historical_sha256"] == historical_hash

    print(f"Verified {len(records)} portable hashes and historical correspondence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--with-originals", action="store_true")
    arguments = parser.parse_args()
    if arguments.action == "build":
        build()
    else:
        verify(arguments.with_originals)
