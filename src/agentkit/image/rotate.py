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

ANGLES = (90, 180, 270)

# Pillow rotates counter-clockwise, so clockwise angles map to the inverse
# constants. Arbitrary angles and interpolation are intentionally unsupported.
TRANSPOSE = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def _validate_angle(angle: int) -> None:
    if type(angle) is not int:
        raise TypeError("Angle must be an integer")
    if angle not in ANGLES:
        raise ValueError("Angle must be one of: 90, 180, 270")


def _rotate_pixels(image: Image.Image, angle: int) -> Image.Image:
    rotated = image.transpose(TRANSPOSE[angle])
    if rotated.width < 1 or rotated.height < 1:
        rotated.close()
        raise ValueError("Invalid rotation result")
    return rotated


def rotate_image(
    source: str | Path,
    output: str | Path,
    angle: int,
    *,
    quality: int | None = None,
) -> dict[str, str]:
    _validate_angle(angle)
    source, output, output_format, save_options = prepare_image_paths(
        source, output, quality
    )

    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as image:
        load_single_frame(image)
        with _rotate_pixels(image, angle) as rotated:
            if output_format == "JPEG" and (
                rotated.mode not in ("RGB", "L") or "transparency" in rotated.info
            ):
                raise ValueError("JPEG requires RGB or grayscale without transparency")
            publish_image(
                rotated,
                output,
                output_format,
                save_options,
                max_file_size=MAX_FILE_SIZE,
            )

    return {"status": "ok", "output": str(output)}
