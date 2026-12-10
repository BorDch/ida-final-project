"""Small, integrity-checked checkpoints for future nested validation runs."""

import hashlib
import json
import os
import resource
import uuid
from pathlib import Path


GIB = 1024 ** 3


def canonical_hash(value: dict) -> str:
    """Hash a JSON-compatible configuration independent of key order."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path: Path) -> str:
    """Hash an artifact in bounded chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_virtual_memory_limit(gib: int = 4) -> dict:
    """Cap this process's virtual address space without raising existing limits.

    RLIMIT_AS is an allocation limit, not a guarantee about resident memory.
    Some environments may not support it; callers must record the outcome.
    """

    if gib < 1:
        raise ValueError("Memory limit must be positive")
    if not hasattr(resource, "RLIMIT_AS"):
        return {"applied": False, "reason": "RLIMIT_AS unavailable"}
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = gib * GIB
    effective = min(soft, limit) if soft != resource.RLIM_INFINITY else limit
    resource.setrlimit(resource.RLIMIT_AS, (effective, hard))
    return {"applied": True, "kind": "virtual_address_space",
            "soft_bytes": effective, "previous_soft_bytes": soft,
            "resident_peak_guaranteed": False}


def start_run(root: Path, identity: dict, resume: bool) -> str:
    """Create a unique run or validate an existing run's exact identity."""

    identity_hash = canonical_hash(identity)
    if resume:
        saved = json.loads((root / "identity.json").read_text())
        if saved["hash"] != identity_hash or saved["configuration"] != identity:
            raise ValueError("Checkpoint configuration identity mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "identity.json").write_text(json.dumps(
            {"configuration": identity, "hash": identity_hash}, indent=2
        ) + "\n")
    return identity_hash


def save_fold(root: Path, fold: int, identity_hash: str, artifacts: dict) -> None:
    """Publish a complete fold directory atomically, without overwriting."""

    if fold < 1 or (root / f"fold_{fold}").exists():
        raise ValueError("Fold is invalid or already completed")
    temporary = root / f".fold_{fold}_{uuid.uuid4().hex}.tmp"
    temporary.mkdir(exist_ok=False)
    hashes = {}
    for name, value in artifacts.items():
        if Path(name).name != name or name == "complete.json":
            raise ValueError("Artifact name must be a simple filename")
        path = temporary / name
        path.write_text(value)
        hashes[name] = file_hash(path)
    (temporary / "complete.json").write_text(json.dumps({
        "fold": fold, "identity_hash": identity_hash, "sha256": hashes,
    }, indent=2) + "\n")
    os.rename(temporary, root / f"fold_{fold}")


def load_fold(root: Path, fold: int, identity_hash: str) -> dict | None:
    """Return verified fold artifacts, or None if the fold is absent."""

    directory = root / f"fold_{fold}"
    if not directory.exists():
        return None
    complete = json.loads((directory / "complete.json").read_text())
    if complete["fold"] != fold or complete["identity_hash"] != identity_hash:
        raise ValueError("Checkpoint fold identity mismatch")
    artifacts = {}
    for name, digest in complete["sha256"].items():
        path = directory / name
        if Path(name).name != name or file_hash(path) != digest:
            raise ValueError(f"Checkpoint artifact integrity failure: {name}")
        artifacts[name] = path.read_text()
    return artifacts
