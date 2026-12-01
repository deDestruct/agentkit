from pathlib import Path

from PIL import ImageDraw

from agentkit.image._coordinates import RECTANGLE_ORDER, rectangle_bounds
from agentkit.image._io import (
    MAX_FILE_SIZE,
    MAX_PIXELS,
    load_single_frame,
    open_image,
    prepare_image_paths,
    publish_image,
)

STROKE_WIDTH = 4

SHAPES = ("rectangle", "line")
PALETTE = {
    "red": "#FF0000",
    "green": "#00C853",
    "blue": "#2962FF",
    "yellow": "#FFD600",
    "orange": "#FF6D00",
    "purple": "#AA00FF",
    "black": "#000000",
    "white": "#FFFFFF",
}


def annotate_image(
    source: str | Path,
    output: str | Path,
    shape: str,
    coordinates: tuple[int, int, int, int],
    color: str,
    *,
    quality: int | None = None,
) -> dict[str, str]:
    if not isinstance(shape, str) or shape not in SHAPES:
        raise ValueError("Shape must be rectangle or line")
    if not isinstance(color, str) or color not in PALETTE:
        raise ValueError(f"Color must be one of: {', '.join(PALETTE)}")
    if (
        not isinstance(coordinates, (tuple, list))
        or len(coordinates) != 4
        or any(type(value) is not int for value in coordinates)
    ):
        raise TypeError("Coordinates must contain exactly four integers (x1 y1 x2 y2)")

    x1, y1, x2, y2 = coordinates
    if min(x1, y1, x2, y2) < 0:
        raise ValueError("Coordinates cannot be negative (x1, y1, x2, y2 >= 0)")
    if shape == "rectangle" and (x2 <= x1 or y2 <= y1):
        raise ValueError(f"Rectangle requires {RECTANGLE_ORDER}")
    if shape == "line" and (x1, y1) == (x2, y2):
        raise ValueError("Line endpoints must be different ((x1, y1) != (x2, y2))")
    if type(STROKE_WIDTH) is not int or STROKE_WIDTH < 1:
        raise ValueError("Stroke width must be a positive integer")

    source, output, output_format, save_options = prepare_image_paths(
        source, output, quality
    )

    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as image:
        width, height = image.size
        # Rectangles use crop's exclusive right/bottom boundaries.
        if shape == "rectangle" and (x2 > width or y2 > height):
            raise ValueError(f"Rectangle exceeds image bounds ({rectangle_bounds(width, height)})")
        if shape == "line" and (max(x1, x2) >= width or max(y1, y2) >= height):
            raise ValueError(
                f"Line coordinates must be within 0..{width - 1} (x1, x2) "
                f"and 0..{height - 1} (y1, y2)"
            )
        load_single_frame(image)

        has_alpha = "A" in image.getbands() or "transparency" in image.info
        if has_alpha and output_format in ("JPEG", "BMP"):
            raise ValueError("Use PNG, WEBP or TIFF to preserve transparency")

        # Convert grayscale/palette images so every palette color is usable.
        with image.convert("RGBA" if has_alpha else "RGB") as annotated:
            draw = ImageDraw.Draw(annotated)
            points = (x1, y1, x2, y2)
            if shape == "rectangle":
                draw.rectangle(
                    (x1, y1, x2 - 1, y2 - 1),
                    fill=None,
                    outline=PALETTE[color],
                    width=min(STROKE_WIDTH, (min(x2 - x1, y2 - y1) + 1) // 2),
                )
            else:
                draw.line(points, fill=PALETTE[color], width=STROKE_WIDTH)
            publish_image(
                annotated,
                output,
                output_format,
                save_options,
                max_file_size=MAX_FILE_SIZE,
            )

    return {"status": "ok", "output": str(output)}
