import math
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

from agentkit.image._io import (
    MAX_FILE_SIZE,
    MAX_PIXELS,
    load_single_frame,
    open_image,
    prepare_image_paths,
    publish_image,
)


def _validate_scale(scale: float) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("--scale must be a number (finite, > 0)")
    try:
        scale = float(scale)
    except OverflowError as exc:
        raise ValueError("--scale is too large (must be finite)") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("--scale must be finite and positive")
    return scale


def _resize_dimensions(
    image: Image.Image, scale: float, max_pixels: int
) -> tuple[int, int]:
    width, height = image.size
    scaled = (width * scale, height * scale)
    if not all(math.isfinite(value) for value in scaled):
        raise ValueError("Resulting dimensions are too large (reduce --scale)")
    new_width, new_height = map(round, scaled)
    if new_width < 1 or new_height < 1:
        raise ValueError("Resulting dimensions are too small (increase --scale)")
    if new_width * new_height > max_pixels:
        raise ValueError(f"Resulting image exceeds pixel limit ({max_pixels}; reduce --scale)")
    return new_width, new_height


def _resize_pixels(
    image: Image.Image, size: tuple[int, int], *, require_jpeg: bool = False
) -> Image.Image:
    with ExitStack() as stack:
        # Pillow forces NEAREST for palette and bilevel images.
        if image.mode in ("P", "PA"):
            mode = (
                "RGBA" if image.mode == "PA" or "transparency" in image.info else "RGB"
            )
            image = stack.enter_context(image.convert(mode))
        elif image.mode == "1":
            image = stack.enter_context(image.convert("L"))

        if require_jpeg and (
            image.mode not in ("RGB", "L") or "transparency" in image.info
        ):
            raise ValueError("JPEG requires RGB or L without transparency")

        return image.resize(size, Image.Resampling.LANCZOS)


def resize_image(
    source: str | Path,
    output: str | Path,
    scale: float,
    *,
    quality: int | None = None,
) -> dict[str, str]:
    scale = _validate_scale(scale)
    source, output, output_format, save_options = prepare_image_paths(
        source, output, quality
    )

    with open_image(
        source,
        max_file_size=MAX_FILE_SIZE,
        max_pixels=MAX_PIXELS,
        pixel_error="Source image exceeds pixel limit",
    ) as image:
        size = _resize_dimensions(image, scale, MAX_PIXELS)
        load_single_frame(image)
        with _resize_pixels(image, size, require_jpeg=output_format == "JPEG") as resized:
            publish_image(
                resized, output, output_format, save_options, max_file_size=MAX_FILE_SIZE
            )

    return {"status": "ok", "output": str(output)}
