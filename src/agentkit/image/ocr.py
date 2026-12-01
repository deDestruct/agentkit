import json
import math
from contextlib import nullcontext
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TypedDict

from PIL import Image

from agentkit.image._coordinates import RECTANGLE_ORDER, rectangle_bounds
from agentkit.image._io import (
    MAX_FILE_SIZE,
    MAX_PIXELS,
    load_single_frame,
    open_image,
    stage_output,
)
from agentkit.image._ocr_warnings import collect_ocr_warnings

OCR_EXTRAS = {"rapidocr": "ocr", "rapidocrlite": "ocr-lite"}
type Region = tuple[int, int, int, int]


class OCRLine(TypedDict):
    text: str
    confidence: float
    box: Region


def _select_backend(requested: str) -> str:
    if requested != "auto" and requested not in OCR_EXTRAS:
        raise ValueError(f"--backend must be auto, {', '.join(OCR_EXTRAS)}")

    installed = []
    for package in OCR_EXTRAS:
        try:
            distribution(package)
        except PackageNotFoundError:
            continue
        installed.append(package)

    if len(installed) > 1:
        raise ValueError(
            "Both OCR backends share the rapidocr module. Install only [ocr] or [ocr-lite]."
        )
    if not installed and requested == "auto":
        raise ValueError(
            "OCR backend missing. Install AgentKit with [ocr] or [ocr-lite]."
        )
    if requested != "auto" and requested not in installed:
        raise ValueError(
            f"OCR backend {requested} missing. Install AgentKit with [{OCR_EXTRAS[requested]}]."
        )
    return installed[0]


def _local_file(value: str | Path, argument: str, suffix: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != suffix or not path.is_file():
        raise ValueError(f"{argument} requires a local {suffix} file: {path}")
    return path


def _recognize(
    backend: str,
    image: Image.Image,
    parameters: dict[str, object],
    origin: tuple[int, int],
) -> list[OCRLine]:
    try:
        engine = import_module("rapidocr").RapidOCR(params=parameters)
        result = engine(image, use_det=True, use_cls=False, use_rec=True)
        if result.txts is None or len(result.txts) == 0:
            return []

        width, height = image.size
        left, top = origin
        lines: list[OCRLine] = []
        for text, score, points in zip(
            result.txts, result.scores, result.boxes, strict=True
        ):
            xs, ys = zip(*points, strict=True)
            box = (
                left + min(width, max(0, math.floor(min(xs)))),
                top + min(height, max(0, math.floor(min(ys)))),
                left + min(width, max(0, math.ceil(max(xs)))),
                top + min(height, max(0, math.ceil(max(ys)))),
            )
            confidence = float(score)
            if not math.isfinite(confidence):
                raise ValueError("OCR returned a non-finite confidence score")
            lines.append({"text": text, "confidence": confidence, "box": box})
        return lines
    except Exception as exc:
        raise ValueError(f"{backend} OCR failed: {exc}") from exc


def ocr_image(
    source: str | Path,
    *,
    det_model: str | Path,
    rec_model: str | Path,
    dictionary: str | Path,
    backend: str = "auto",
    region: Region | None = None,
    rec_size: tuple[int, int] | None = None,
    output: str | Path | None = None,
) -> dict[str, object]:
    backend = _select_backend(backend)
    detector = _local_file(det_model, "--det-model", ".onnx")
    recognizer = _local_file(rec_model, "--rec-model", ".onnx")
    dictionary = _local_file(dictionary, "--dict", ".txt")
    parameters: dict[str, object] = {
        "Det.model_path": str(detector),
        "Rec.model_path": str(recognizer),
        "Rec.rec_keys_path": str(dictionary),
        "Global.model_root_dir": str(detector.parent),
        "Global.use_cls": False,
        "Global.log_level": "error",
    }
    if rec_size is not None:
        width, height = rec_size
        if min(width, height) < 1 or width * height > MAX_PIXELS:
            raise ValueError(
                f"--rec-size WIDTH HEIGHT requires positive integers and at most {MAX_PIXELS} pixels"
            )
        parameters["Rec.rec_img_shape"] = [3, height, width]

    source = Path(source).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"path must be a regular image file: {source}")
    if output is not None:
        requested = Path(output).expanduser()
        output = requested.parent.resolve() / requested.name
        if output.suffix.lower() != ".json":
            raise ValueError("--out must end in .json")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")

    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as image:
        origin = (0, 0)
        if region is not None:
            x1, y1, x2, y2 = region
            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                raise ValueError(f"--region requires {RECTANGLE_ORDER}")
            if x2 > image.width or y2 > image.height:
                raise ValueError(
                    f"--region exceeds image bounds ({rectangle_bounds(image.width, image.height)})"
                )
            origin = (x1, y1)
        load_single_frame(image)
        with (
            (
                image.crop(region) if region is not None else nullcontext(image)
            ) as selected,
            selected.convert("RGB") as pixels,
        ):
            pixels.info.clear()
            lines = _recognize(backend, pixels, parameters, origin)

    result = {
        "status": "ok",
        "backend": backend,
        "text": "\n".join(line["text"] for line in lines),
        "lines": lines,
    }
    warnings = collect_ocr_warnings(line["text"] for line in lines)
    if warnings:
        result["warnings"] = warnings
    if output is None:
        return result
    with stage_output(output, max_file_size=MAX_FILE_SIZE) as temporary:
        payload = json.dumps(
            result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        temporary.write_text(payload + "\n", encoding="utf-8")
    return {"status": "ok", "backend": backend, "output": str(output)}
