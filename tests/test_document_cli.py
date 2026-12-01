import json
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess
from zipfile import ZipFile

import pypdfium2 as pdfium
import pytest
from docx import Document

from agentkit.pdf import render

type RunCLI = Callable[..., CompletedProcess[str]]


@pytest.fixture
def pdf_source(tmp_path: Path) -> Path:
    source = tmp_path / "source.pdf"
    with pdfium.PdfDocument.new() as document:
        document.new_page(30, 20).close()
        document.new_page(20, 30).close()
        document.save(source)
    return source


@pytest.mark.parametrize(
    ("command", "arguments", "rule"),
    [
        ("render", ("--dpi", "601"), "--dpi must be an integer (1..600)"),
        ("text", ("--page", "3"), "--page 3 is out of range (1..2)"),
        ("render", ("--page", "1"), "--out must end in .png when --page is set"),
    ],
)
def test_pdf_cli_argument_errors_include_compact_rules(
    run_cli: RunCLI,
    pdf_source: Path,
    tmp_path: Path,
    command: str,
    arguments: tuple[str, ...],
    rule: str,
) -> None:
    output = tmp_path / "out.json"
    result = run_cli("pdf", command, pdf_source, *arguments, "--out", output)

    assert result.returncode == 1
    assert result.stdout == ""
    assert json.loads(result.stderr) == {
        "status": "error",
        "error": rule,
        "type": "ValueError",
    }
    assert not output.exists()


def test_docx_cli_timeout_error_includes_compact_rule(
    run_cli: RunCLI, tmp_path: Path
) -> None:
    source = tmp_path / "source.docx"
    Document().save(str(source))
    result = run_cli(
        "docx", "render", source, "--out", tmp_path / "pages", "--timeout", "nan"
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert json.loads(result.stderr) == {
        "status": "error",
        "error": "--timeout must be finite and > 0 seconds",
        "type": "ValueError",
    }


@pytest.mark.parametrize("command", ["info", "text", "render"])
def test_pdf_cli_publishes_artifacts_without_overwriting(
    run_cli: RunCLI, pdf_source: Path, tmp_path: Path, command: str
) -> None:
    output = tmp_path / "new" / ("page.png" if command == "render" else "data.json")
    extra_args = {
        "info": (),
        "text": ("--page", "2", "--boxes"),
        "render": ("--page", "2", "--dpi", "72"),
    }
    args = ("pdf", command, pdf_source, "--out", output, *extra_args[command])

    process = run_cli(*args)

    assert process.returncode == 0, process.stderr
    expected = {"status": "ok", "output": str(output)}
    manifest = output
    if command == "render":
        manifest = output.with_suffix(".json")
        expected["result"] = str(manifest)
    assert json.loads(process.stdout) == expected

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["page_count"] == 2
    if command == "info":
        assert [page["orientation"] for page in data["pages"]] == [
            "landscape",
            "portrait",
        ]
    else:
        assert data["count"] == 1
        assert data["pages"][0]["page"] == 2
        if command == "text":
            assert data["pages"][0]["boxes"] == []
        else:
            assert data["pages"][0]["output"] == str(output)
            assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    artifacts = {path: path.read_bytes() for path in output.parent.iterdir()}
    assert artifacts.keys() == {output, manifest}
    retry = run_cli(*args)
    assert retry.returncode == 1
    assert json.loads(retry.stderr)["type"] == "FileExistsError"
    assert {path: path.read_bytes() for path in output.parent.iterdir()} == artifacts


def test_pdf_render_preserves_error_when_output_directory_cannot_be_removed(
    monkeypatch: pytest.MonkeyPatch, pdf_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "pages"
    unrelated = output / "unrelated.txt"
    render_page = render._render_page

    def fail_on_second_page(
        document: pdfium.PdfDocument, page_number: int, dpi: int, output: Path
    ) -> dict[str, str | int]:
        if page_number == 2:
            unrelated.write_text("keep", encoding="utf-8")
            raise ValueError("render failed")
        return render_page(document, page_number, dpi, output)

    monkeypatch.setattr(render, "_render_page", fail_on_second_page)

    with pytest.raises(ValueError, match="render failed"):
        render.render_pdf(pdf_source, output, dpi=72)

    assert list(output.iterdir()) == [unrelated]


def test_pdf_render_rolls_back_png_if_manifest_appears_during_publication(
    monkeypatch: pytest.MonkeyPatch, pdf_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "page.png"
    manifest = output.with_suffix(".json")
    hardlink_to = Path.hardlink_to

    def publish(path: Path, target: Path) -> None:
        if path == manifest:
            path.write_bytes(b"other writer")
        hardlink_to(path, target)

    monkeypatch.setattr(Path, "hardlink_to", publish)

    with pytest.raises(FileExistsError):
        render.render_pdf(pdf_source, output, dpi=72, page=1)

    assert manifest.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {pdf_source, manifest}


def test_docx_structure_reports_invalid_xml_as_json(
    run_cli: RunCLI, tmp_path: Path
) -> None:
    valid = tmp_path / "valid.docx"
    source = tmp_path / "broken.docx"
    output = tmp_path / "structure"
    Document().save(str(valid))
    with ZipFile(valid) as original, ZipFile(source, "w") as broken:
        for name in original.namelist():
            contents = (
                b"<broken" if name == "word/document.xml" else original.read(name)
            )
            broken.writestr(name, contents)

    process = run_cli("docx", "structure", source, "--out", output)

    assert process.returncode == 1
    assert process.stdout == ""
    error = json.loads(process.stderr)
    assert error["status"] == "error"
    assert error["type"] == "ValueError"
    assert "XML" in error["error"]
    assert not output.exists()
