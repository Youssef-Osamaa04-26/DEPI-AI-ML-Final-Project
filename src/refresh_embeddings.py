"""Rebuild the vector index only when data/processed/chunks.jsonl changed (owner: Abanob).

Run from the project root:
    python -m src.refresh_embeddings            # rebuild only if the file changed
    python -m src.refresh_embeddings --force    # rebuild no matter what

How it works:
  1. Compute a SHA-256 hash of chunks.jsonl.
  2. Compare it with the hash saved after the last successful build.
  3. Different (or no saved hash)? -> call build_index() from src/retrieval.py (BoRHoM).
     Same? -> skip.
The new hash is saved ONLY after build_index() succeeds, so a failed build is retried next time.
"""
import argparse
import hashlib
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
HASH_PATH = ROOT / "data" / "processed" / ".chunks.sha256"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("refresh_embeddings")


def file_hash(path: Path) -> str:
    """SHA-256 of the file content, read in blocks so large files are fine."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def has_changed(current: str) -> bool:
    """True if there is no saved hash or it differs from the current one."""
    if not HASH_PATH.exists():
        return True
    return HASH_PATH.read_text().strip() != current


def refresh(chunks_path: Path = CHUNKS_PATH, force: bool = False) -> bool:
    """Rebuild the index if needed. Returns True if a rebuild happened."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} not found. Amr's ingestion must run first.")

    current = file_hash(chunks_path)
    if not force and not has_changed(current):
        log.info("chunks.jsonl unchanged -> skipping rebuild.")
        return False

    log.info("chunks.jsonl changed (or --force) -> rebuilding index...")
    try:
        from src.retrieval import build_index  # BoRHoM's function; imported here on purpose
    except ImportError as e:
        raise RuntimeError("src/retrieval.py with build_index() is not available yet.") from e

    build_index()
    HASH_PATH.write_text(current)  # saved only after a successful build
    log.info("Index rebuilt and hash saved.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild the index if chunks.jsonl changed.")
    parser.add_argument("--force", action="store_true", help="rebuild even if nothing changed")
    args = parser.parse_args()
    try:
        refresh(force=args.force)
    except (FileNotFoundError, RuntimeError) as e:
        log.error(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
