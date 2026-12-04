import os
import tempfile
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

MAX_FILE_SIZE = 100 * 1024 * 1024
MAX_PIXELS = 50_000_000
INPUT_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif",
}
OUTPUT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def prepare_image_paths(
    source: str | Path, output: str | Path, quality: int | None
) -> tuple[Path, Path, str, dict[str, int]]:
    source = Path(source).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Not a regular file: {source}")

    requested = Path(output).expanduser()
    # Resolve the parent so an existing symlink at the final path stays visible.
    output = requested.parent.resolve() / requested.name
    if source == output:
        raise ValueError("path and --out must be different")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    output_format = OUTPUT_FORMATS.get(output.suffix.lower())
    if output_format is None:
        raise ValueError(f"Unsupported output format for --out: {output.suffix!r} (use {', '.join(OUTPUT_FORMATS)})")
    if quality is not None:
        if type(quality) is not int:
            raise TypeError("--quality must be an integer (1..95, JPEG only)")
        if not 1 <= quality <= 95:
            raise ValueError("--quality must be between 1 and 95")
        if output_format != "JPEG":
            raise ValueError("--quality only for JPEG (--out .jpg or .jpeg)")

    save_options = {}
    if output_format == "JPEG":
        save_options["quality"] = 90 if quality is None else quality
    return source, output, output_format, save_options


@contextmanager
def open_image(
    source: Path,
    *,
    max_file_size: int,
    max_pixels: int,
    pixel_error: str = "Invalid dimensions or source pixel limit exceeded",
) -> Generator[Image.Image]:
    # Pillow reads the same bytes whose size was checked.
    with source.open("rb") as stream:
        data = stream.read(max_file_size + 1)
    if not 0 < len(data) <= max_file_size:
        raise ValueError("Source file must be between 1 byte and 100 MiB")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with BytesIO(data) as buffer, Image.open(buffer) as image:
                width, height = image.size
                if width < 1 or height < 1 or width * height > max_pixels:
                    raise ValueError(pixel_error)
                yield image
    except (
        UnidentifiedImageError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"Invalid or unsafe image: {source}") from exc


def load_single_frame(image: Image.Image) -> None:
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Multi-frame images are not supported")
    image.load()


@contextmanager
def stage_output(
    output: Path,
    *,
    max_file_size: int,
) -> Generator[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".agentkit-", ignore_cleanup_errors=True
    ) as temporary_dir:
        temporary = Path(temporary_dir) / "result.tmp"
        yield temporary
        if not 0 < temporary.stat().st_size <= max_file_size:
            raise ValueError("Output file must be between 1 byte and 100 MiB")

        # Publish the complete file without replacing an existing entry.
        os.link(temporary, output)


def publish_image(
    image: Image.Image,
    output: Path,
    output_format: str,
    save_options: dict[str, int],
    *,
    max_file_size: int,
) -> None:
    with stage_output(output, max_file_size=max_file_size) as temporary:
        image.save(temporary, format=output_format, **save_options)
