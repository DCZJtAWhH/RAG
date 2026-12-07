from enum import Enum, auto
from typing import Annotated
from unicodedata import normalize

from pydantic import StringConstraints


RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, strict=True)]


class TextProblem(Enum):
    INVALID_ENCODING = auto()
    NULL_CHARACTER = auto()
    BYTE_LIMIT = auto()


def check_text(value: str, max_bytes: int, *, normalize_for_model: bool = False) -> TextProblem | None:
    try:
        byte_length = len(value.encode("utf-8"))
        if normalize_for_model:
            byte_length = max(byte_length, len(normalize("NFKC", value).encode("utf-8")))
    except UnicodeEncodeError:
        return TextProblem.INVALID_ENCODING
    if "\0" in value:
        return TextProblem.NULL_CHARACTER
    if byte_length > max_bytes:
        return TextProblem.BYTE_LIMIT
    return None


def format_retrieval_text(questions: list[str], answer: str) -> str:
    return "\n".join([*(f"问：{question}" for question in questions), f"答：{answer}"])
