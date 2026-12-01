import json
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from PIL import Image

from agentkit.image.annotate import annotate_image
from agentkit.image.crop import crop_image
from agentkit.image.resize import resize_image
from agentkit.image.rotate import rotate_image

type RunCLI = Callable[..., CompletedProcess[str]]


def test_pipeline_applies_steps_in_order_and_writes_only_final_image(
    run_cli: RunCLI, rgb_png: Path, tmp_path: Path
) -> None:
    output = tmp_path / "pipeline" / "result.png"
    result = run_cli(
        "image",
        "pipeline",
        rgb_png,
        "--step",
        "crop 1 0 4 2",
        "--step",
        "rotate 90",
        "--step",
        "resize 2",
        "--step",
        "annotate rectangle 0 0 2 2 white",
        "--out",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"status": "ok", "output": str(output)}
    assert list(output.parent.iterdir()) == [output]

    cropped = tmp_path / "cropped.png"
    rotated = tmp_path / "rotated.png"
    resized = tmp_path / "resized.png"
    expected = tmp_path / "expected.png"
    crop_image(rgb_png, cropped, (1, 0, 4, 2))
    rotate_image(cropped, rotated, 90)
    resize_image(rotated, resized, 2)
    annotate_image(resized, expected, "rectangle", (0, 0, 2, 2), "white")
    with Image.open(output) as actual, Image.open(expected) as reference:
        assert actual.size == (4, 6)
        assert actual.tobytes() == reference.tobytes()


@pytest.mark.parametrize(
    ("step", "message"),
    [
        ("crop 0 0 3 2", "Step 2 (crop): Crop exceeds image bounds"),
        ("resize tiny", "use resize scale (number > 0)"),
        ("sample 0 0", "Step 2: --step must be one of"),
    ],
)
def test_pipeline_invalid_step_leaves_no_output(
    run_cli: RunCLI, rgb_png: Path, tmp_path: Path, step: str, message: str
) -> None:
    output = tmp_path / "pipeline" / "result.png"
    result = run_cli(
        "image",
        "pipeline",
        rgb_png,
        "--step",
        "rotate 90",
        "--step",
        step,
        "--out",
        output,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    error = json.loads(result.stderr)
    assert error["status"] == "error"
    assert message in error["error"]
    assert not output.parent.exists()


def test_pipeline_does_not_replace_an_existing_output(
    run_cli: RunCLI, rgb_png: Path, tmp_path: Path
) -> None:
    output = tmp_path / "result.png"
    output.write_bytes(b"existing")
    result = run_cli(
        "image", "pipeline", rgb_png, "--step", "rotate 90", "--out", output
    )

    assert result.returncode == 1
    assert json.loads(result.stderr)["type"] == "FileExistsError"
    assert output.read_bytes() == b"existing"
