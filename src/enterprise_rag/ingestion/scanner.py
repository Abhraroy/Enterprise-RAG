from dataclasses import dataclass
from pathlib import Path


@dataclass
class PDFFile:
    """Represents a locally discovered PDF file."""

    file_path: Path
    relative_path: Path
    file_name: str
    title: str
    size_bytes: int
    content_type: str = "application/pdf"


def _build_pdf_file(path: Path, base_dir: Path | None = None) -> PDFFile:
    rel_path = path.relative_to(base_dir) if base_dir is not None else Path(path.name)
    return PDFFile(
        file_path=path,
        relative_path=rel_path,
        file_name=path.name,
        title=path.stem,
        size_bytes=path.stat().st_size,
    )


def scan_pdf_files(source: str | Path) -> list[PDFFile]:
    """Scan a local directory (recursively) or a single PDF file path and return PDFFile dataclasses.

    Examples (Windows):
        Directory:
            r"C:\\Users\\abhra\\OneDrive\\Desktop\\Enterprise RAG\\Docs\\Project-resources"
        Single PDF file:
            r"C:\\Users\\abhra\\OneDrive\\Desktop\\Enterprise RAG\\Docs\\Project-resources\\sample.pdf"
    """
    target = Path(source).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    if target.is_file():
        if target.suffix.lower() != ".pdf":
            raise ValueError(f"File is not a PDF: {target}")
        return [_build_pdf_file(target)]

    if target.is_dir():
        pdf_paths = sorted(
            path for path in target.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
        )
        return [_build_pdf_file(path, base_dir=target) for path in pdf_paths]

    raise ValueError(f"Path must be a PDF file or directory: {target}")
