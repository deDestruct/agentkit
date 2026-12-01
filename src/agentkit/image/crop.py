from pathlib import Path

from PIL import Image

from agentkit.image._coordinates import RECTANGLE_ORDER, rectangle_bounds
from agentkit.image._io import (
    MAX_FILE_SIZE,
    MAX_PIXELS,
    load_single_frame,
    open_image,
    prepare_image_paths,
    publish_image,
)


def _validate_box(box: tuple[int, int, int, int]) -> None:
    if (
        not isinstance(box, (tuple, list))
        or len(box) != 4
        or any(type(value) is not int for value in box)
    ):
        raise TypeError("Box must contain exactly four integers (x1 y1 x2 y2)")
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0:
        raise ValueError(f"Coordinates cannot be negative ({RECTANGLE_ORDER})")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop rectangle ({RECTANGLE_ORDER})")


def _check_crop_bounds(image: Image.Image, box: tuple[int, int, int, int]) -> None:
    width, height = image.size
    if box[2] > width or box[3] > height:
        raise ValueError(f"Crop exceeds image bounds ({rectangle_bounds(width, height)})")


def crop_image(
    source: str | Path,
    output: str | Path,
    box: tuple[int, int, int, int],
    *,
    quality: int | None = None,
) -> dict[str, str]:
    _validate_box(box)
    source, output, output_format, save_options = prepare_image_paths(
        source, output, quality
    )

    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as image:
        _check_crop_bounds(image, box)
        load_single_frame(image)
        with image.crop(tuple(box)) as cropped:
            if output_format == "JPEG" and (
                cropped.mode not in ("RGB", "L") or "transparency" in cropped.info
            ):
                raise ValueError("JPEG requires RGB or grayscale without transparency")
            publish_image(
                cropped,
                output,
                output_format,
                save_options,
                max_file_size=MAX_FILE_SIZE,
            )

    return {"status": "ok", "output": str(output)}
