import io
import logging

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
MIN_TEXT_CHARS = 200


class DocumentError(ValueError):
    pass


def validate_pdf_bytes(data: bytes, max_bytes: int) -> None:
    if not data:
        raise DocumentError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise DocumentError(f"The file exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    if not data[:1024].lstrip().startswith(PDF_MAGIC):
        raise DocumentError("The file is not a valid PDF document.")


def extract_text_from_pdf_bytes(data: bytes, max_pages: int = 6) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("Encrypted PDFs are not supported.")
        page_count = len(reader.pages)
    except PdfReadError as exc:
        raise DocumentError("The PDF could not be read; it may be corrupted.") from exc

    if page_count == 0:
        raise DocumentError("The PDF has no pages.")
    if page_count > max_pages:
        raise DocumentError(f"The PDF has {page_count} pages; at most {max_pages} are supported for a resume.")

    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            logger.warning("Text extraction failed for one PDF page; skipping it.")
            continue
        if text:
            pages.append(text)

    text = "\n".join(pages)
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise DocumentError(
            "Very little text could be extracted. The PDF may be a scanned image; "
            "please upload a text-based PDF."
        )
    return text


def extract_text_from_pdf(path: str, max_pages: int = 6) -> str:
    with open(path, "rb") as handle:
        return extract_text_from_pdf_bytes(handle.read(), max_pages=max_pages)
