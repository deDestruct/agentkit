import re
from collections.abc import Iterable
from typing import TypedDict

_LATIN = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f"
_CYRILLIC = "\u0400-\u0481\u048a-\u052f"
_LETTERS = _LATIN + _CYRILLIC
_CAPITALS = "A-Z\u00c0-\u00d6\u00d8-\u00de\u0400-\u042f"

_HAS_LATIN = re.compile(f"[{_LATIN}]")
_HAS_CYRILLIC = re.compile(f"[{_CYRILLIC}]")
_MIXED_WORD = re.compile(
    rf"\b[0-9_]*(?:[{_LATIN}][{_LATIN}0-9_]*[{_CYRILLIC}]"
    rf"|[{_CYRILLIC}][{_CYRILLIC}0-9_]*[{_LATIN}])\w*"
)

_NAME = rf"[{_CAPITALS}][{_LETTERS}]+"
_INITIALS = rf"[{_CAPITALS}]\.(?:[ \t]*[{_CAPITALS}](?:\.|(?!\w)))?"
_INITIAL_CONTEXT = re.compile(
    rf"\b(?:{_NAME}(?:[ \t]+|\.[ \t]*){_INITIALS}"
    rf"|{_INITIALS}[ \t]+{_NAME}|{_INITIALS})"
)
_EMBEDDED_NUMBER_SIGN = re.compile(
    rf"\b(?:[{_LETTERS}]+№[{_LETTERS}]+|[{_LATIN}]+№[0-9]+)\w*"
)


class OCRWarning(TypedDict):
    line: int
    code: str
    text: str


def collect_ocr_warnings(lines: Iterable[str]) -> list[OCRWarning]:
    warnings: list[OCRWarning] = []
    for line, text in enumerate(lines, start=1):
        if _HAS_CYRILLIC.search(text) and _HAS_LATIN.search(text):
            for match in _MIXED_WORD.finditer(text):
                warnings.append(
                    {"line": line, "code": "mixed_script", "text": match[0]}
                )
            if "." in text:
                for match in _INITIAL_CONTEXT.finditer(text):
                    fragment = match[0]
                    if _HAS_LATIN.search(fragment) and _HAS_CYRILLIC.search(fragment):
                        warnings.append(
                            {"line": line, "code": "mixed_initials", "text": fragment}
                        )
        if "№" in text:
            for match in _EMBEDDED_NUMBER_SIGN.finditer(text):
                warnings.append(
                    {"line": line, "code": "embedded_number_sign", "text": match[0]}
                )
    return warnings
