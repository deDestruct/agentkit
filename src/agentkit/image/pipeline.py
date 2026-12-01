from collections.abc import Callable, Sequence
from functools import partial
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
from agentkit.image.annotate import (
    _annotate_pixels,
    _check_annotation_bounds,
    _validate_annotation,
)
from agentkit.image.crop import _check_crop_bounds, _validate_box
from agentkit.image.resize import _resize_dimensions, _resize_pixels, _validate_scale
from agentkit.image.rotate import _rotate_pixels, _validate_angle

STEP_SYNTAX = {
    "crop": "crop x1 y1 x2 y2 (integers)",
    "resize": "resize scale (number > 0)",
    "rotate": "rotate angle (90, 180 or 270)",
    "annotate": "annotate shape x1 y1 x2 y2 color",
}

type Transform = Callable[[Image.Image], Image.Image]


def _crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    _check_crop_bounds(image, box)
    return image.crop(box)


def _resize(image: Image.Image, scale: float) -> Image.Image:
    return _resize_pixels(image, _resize_dimensions(image, scale, MAX_PIXELS))


def _annotate(
    image: Image.Image,
    shape: str,
    coordinates: tuple[int, int, int, int],
    color: str,
) -> Image.Image:
    _check_annotation_bounds(image, shape, coordinates)
    return _annotate_pixels(image, shape, coordinates, color)


def _parse_step(value: str) -> tuple[str, Transform]:
    if not isinstance(value, str):
        raise ValueError("--step must be text")
    tokens = value.split()
    name = tokens[0] if tokens else ""
    if name not in STEP_SYNTAX:
        raise ValueError(f"--step must be one of: {', '.join(STEP_SYNTAX)}")

    try:
        match tokens:
            case ["crop", x1, y1, x2, y2]:
                box = (int(x1), int(y1), int(x2), int(y2))
                _validate_box(box)
                return name, partial(_crop, box=box)
            case ["resize", scale]:
                return name, partial(_resize, scale=_validate_scale(float(scale)))
            case ["rotate", angle]:
                degrees = int(angle)
                _validate_angle(degrees)
                return name, partial(_rotate_pixels, angle=degrees)
            case ["annotate", shape, x1, y1, x2, y2, color]:
                coordinates = (int(x1), int(y1), int(x2), int(y2))
                _validate_annotation(shape, coordinates, color)
                return name, partial(
                    _annotate, shape=shape, coordinates=coordinates, color=color
                )
    except ValueError as exc:
        raise ValueError(f"{exc} (use {STEP_SYNTAX[name]})") from exc

    raise ValueError(f"--step expects {STEP_SYNTAX[name]}")


def pipeline_image(
    source: str | Path,
    output: str | Path,
    steps: Sequence[str],
    *,
    quality: int | None = None,
) -> dict[str, str]:
    if isinstance(steps, str) or not steps:
        raise ValueError("Provide at least one --step")

    transforms: list[tuple[str, Transform]] = []
    for index, value in enumerate(steps, start=1):
        try:
            transforms.append(_parse_step(value))
        except ValueError as exc:
            raise ValueError(f"Step {index}: {exc}") from exc

    source, output, output_format, save_options = prepare_image_paths(
        source, output, quality
    )
    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as original:
        load_single_frame(original)
        current = original
        try:
            for index, (name, transform) in enumerate(transforms, start=1):
                previous = current
                try:
                    current = transform(previous)
                except (ValueError, TypeError, OSError) as exc:
                    raise ValueError(f"Step {index} ({name}): {exc}") from exc
                previous.close()

            has_alpha = "A" in current.getbands() or "transparency" in current.info
            if output_format == "JPEG" and (
                current.mode not in ("RGB", "L") or has_alpha
            ):
                raise ValueError(
                    "--out JPEG requires RGB or grayscale without transparency"
                )
            if output_format == "BMP" and has_alpha:
                raise ValueError("Use --out PNG, WEBP or TIFF to preserve transparency")
            publish_image(
                current,
                output,
                output_format,
                save_options,
                max_file_size=MAX_FILE_SIZE,
            )
        finally:
            if current is not original:
                current.close()

    return {"status": "ok", "output": str(output)}
