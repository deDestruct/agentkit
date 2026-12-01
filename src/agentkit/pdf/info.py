import math
from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium

from agentkit.pdf._io import read_pdf, resolve_pdf_paths, write_json_output


def get_pdf_info(
    source: str | Path,
    output: str | Path,
) -> dict[str, str]:
    source, output = resolve_pdf_paths(source, output, require_json=True)
    data = read_pdf(source)

    try:
        with pdfium.PdfDocument(data) as document:
            page_count = len(document)

            if page_count < 1:
                raise ValueError("PDF document contains no pages")

            pages = []

            for index in range(page_count):
                with closing(document[index]) as page:
                    width, height = page.get_size()
                    rotation = page.get_rotation()

                    if (
                        not math.isfinite(width)
                        or not math.isfinite(height)
                        or width <= 0
                        or height <= 0
                    ):
                        raise ValueError(
                            f"Invalid dimensions on page {index + 1}"
                        )

                    if rotation not in (0, 90, 180, 270):
                        raise ValueError(
                            f"Invalid rotation on page {index + 1}"
                        )

                    if width > height:
                        orientation = "landscape"
                    elif height > width:
                        orientation = "portrait"
                    else:
                        orientation = "square"

                    with closing(page.get_textpage()) as textpage:
                        char_count = textpage.count_chars()

                    if char_count < 0:
                        raise ValueError(
                            f"Failed to count characters on page {index + 1}"
                        )

                    pages.append({
                        "page": index + 1,
                        "width_pt": width,
                        "height_pt": height,
                        "orientation": orientation,
                        "rotation": rotation,
                        "has_text": char_count > 0,
                        "char_count": char_count,
                    })

            result = {
                "path": str(source),
                "format": "PDF",
                "size_bytes": len(data),
                "page_count": page_count,
                "pdf_version": document.get_version(),
                "metadata": document.get_metadata_dict(skip_empty=True),
                "pages": pages,
            }

    except pdfium.PdfiumError as exc:
        raise ValueError(
            f"Invalid, unsupported or password-protected PDF: {source}"
        ) from exc

    write_json_output(output, result)

    return {
        "status": "ok",
        "output": str(output),
    }
