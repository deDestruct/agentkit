import json
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_PDF_SIZE_MIB = 150
MAX_PDF_SIZE = MAX_PDF_SIZE_MIB * 1024 * 1024
MAX_OUTPUT_SIZE = 100 * 1024 * 1024


def resolve_pdf_paths(
    source: str | Path, output: str | Path, *, require_json: bool = False
) -> tuple[Path, Path]:
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()

    if not source.is_file():
        raise ValueError(f"Not a regular file: {source}")
    if source == output:
        raise ValueError("path and --out must be different")
    if require_json and output.suffix.lower() != ".json":
        raise ValueError("--out must end in .json")
    check_output_available(output)
    return source, output


def check_output_available(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")


def read_pdf(source: Path) -> bytes:
    with source.open("rb") as stream:
        data = stream.read(MAX_PDF_SIZE + 1)

    if not data:
        raise ValueError(f"File is empty: {source}")
    if len(data) > MAX_PDF_SIZE:
        raise ValueError(f"PDF exceeds {MAX_PDF_SIZE_MIB} MiB limit: {source}")
    return data


def encode_json(result: object) -> bytes:
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    return (text + "\n").encode("utf-8")


def write_json_output(output: Path, result: object) -> None:
    payload = encode_json(result)
    if len(payload) > MAX_OUTPUT_SIZE:
        raise ValueError("Output JSON exceeds 100 MiB limit")

    output.parent.mkdir(parents=True, exist_ok=True)
    write_output(output, payload)


def write_output(output: Path, data: bytes) -> None:
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=output.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(data)

        output.hardlink_to(temporary_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
