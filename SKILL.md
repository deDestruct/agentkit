---
name: agentkit
description: Analyzes images and inspects PDF and DOCX files with AgentKit. Use for exact pixel colors, color-region coordinates, screenshot differences, image crops or transforms, OCR on images, document text or structure, or page rendering.
---

# AgentKit

Run the matching AgentKit command for supported file operations. For exact colors, coordinates, or differences, check the command's result before reporting a finding.

## Tool discovery

Use `agentkit --help` to discover command groups. Check command-specific help for argument order or flags, for example `agentkit image find --help`.

## Tool selection

### Images

| Requested result | Command |
| --- | --- |
| Exact RGBA at known coordinates or color statistics for a box | `image sample --points` or `--region`. Read JSON from stdout. Use `--neighbors` with `--points` for a 3×3 neighborhood. |
| Coordinates of regions that match a given color | `image find --color`. Read `components[].box` from the returned JSON file. Use `--region` to search within a known area. |
| An image of a known rectangle | `image crop`. Open the output image to inspect the contents. |
| Pixel changes between two images of the same size | `image diff`. Read the JSON summary for counts or open the PNG to see where changes occurred. |
| Text visible in a screenshot or image | Run `image ocr-models` to see saved profiles and languages. Run `image ocr` with the default profile or select one with `--model`. Use `--region` for a known area. Line boxes use original image coordinates. |
| Image size, mode, or format | `image info`. |
| Coordinate labels to help pick a point or box | `image grid`. |

- `image resize` — resize an image while preserving its aspect ratio.
- `image rotate` — rotate an image clockwise by 90, 180 or 270 degrees.
- `image annotate` — add geometric annotations.
- `image pipeline` — apply several known edits to one input and save the final image. Repeat `--step` for `crop`, `rotate`, `resize`, or `annotate`. For example, `agentkit image pipeline screen.png --step "crop 10 20 90 60" --step "resize 2" --out detail.png`. Each step sees the result of the previous step.
- `image sheet` — combine multiple images for visual inspection. Use `--background black` for a dark sheet or `--background white` for the default white background.

**Example. Find and show a colored marker.**

1. If the color is unknown and a point on the marker is known, run `agentkit image sample screen.png --points "12,24"`. Read the RGB channels from `points[0].rgba`.
2. Search for the color with `agentkit image find screen.png marker.json --color "#D62828"`. Read the matching component's box from the JSON report.
3. Use the box directly as crop coordinates. Both commands use exclusive right and bottom edges. For `[10,20,90,60]`, run `agentkit image crop screen.png 10 20 90 60 --out marker.png`. Open the crop to confirm it shows the marker.

### PDF

- `pdf info` — inspect document metadata.
- `pdf text` — extract the available text layer.
- `pdf render` — render pages for visual inspection.

### DOCX

- `docx structure` — inspect document content, formatting, tables and embedded images.
- `docx render` — inspect actual page layout. **Windows only; requires Microsoft Word.**

Select the appropriate structure format:

- `text` — content analysis with minimal context consumption.
- `dsl` — structural and formatting analysis by an LLM.
- `json` — programmatic processing.

## Document analysis

Prefer text extraction for content analysis and page rendering for visual analysis.

When analyzing a document template, inspect its structure and formatting before generating a new document.

After generating a document, render and visually inspect it for layout defects, clipping, incorrect pagination and misplaced elements.

```bash
agentkit docx structure report.docx --out structure --format dsl
agentkit docx render report.docx --out pages
agentkit pdf render report.pdf --out page.png --page 1
```

Open rendered images using the available image-viewing tool. Use contact sheets for overview and individual pages for detailed inspection.

## Output handling

- Check the process exit code.
- Read the JSON response from stdout on success.
- Read the JSON error on stderr. If it gives a parameter constraint, correct the argument before retrying.
- Follow returned paths to access generated files and manifests.
- Use unique output paths. Existing files are not overwritten.
- Avoid repeated extraction or rendering when previous results remain valid.
- Do not load large structural outputs into context unless necessary.

## Limitations

- Maximum input file size is 150 MiB for PDF and 100 MiB for images and DOCX.
- Maximum raster image size: 50 million pixels.
- Image transformations operate on stored pixels: EXIF Orientation is not applied automatically.
- Preservation of output metadata, including EXIF, ICC and DPI, is not guaranteed.
- DOCX rendering is currently Windows-only and requires Microsoft Word. Use trusted documents only.
- Document generation, editing and specialized operations remain the agent's responsibility.
