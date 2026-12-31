"""List input files used by a run, relative to the repository when possible."""

from pathlib import Path

from src.paths import ROOT


def file_identity(path: Path) -> dict:
    """Record the path and file size in bytes."""
    path = Path(path).resolve()
    name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return dict(path=str(name), bytes=path.stat().st_size)


def capture_provenance(inputs=()) -> dict:
    """Keep a short inventory alongside the effective configuration."""
    return dict(inputs=[file_identity(path) for path in dict.fromkeys(inputs)])
