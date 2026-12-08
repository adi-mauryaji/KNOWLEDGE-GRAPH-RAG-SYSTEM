from llama_index.core import SimpleDirectoryReader, Document
import hashlib
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)

def page_number(label: object, physical: int = 0) -> int:
    """Where a chunk sits in the PDF, for a citation the reader can check.

    A page label is whatever the document prints, not an index. Most are arabic and are the
    best locator there is - it is the number on the page. The rest are not: llama.pdf labels
    its body 1..16 and its appendix I..XI, and int("I") raises, which is what failed its
    chunk stage. Reading roman as its value would be worse than the crash in one way - page
    "I" and page "1" would both cite as page 1, confidently wrong - so a label that is not a
    plain number falls back to the page's physical position in the file, which is where a
    reader checking the citation would actually scroll. 0 only when even that is unknown.
    """
    text = str(label or "").strip()
    return int(text) if text.isdigit() else physical

class PDFLoader:
    def load(self, file_path: str, doc_id: str ) -> list[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        logger.info(f"Loading PDF: {path.name}")

        reader = SimpleDirectoryReader(
            input_files=[str(file_path)],
            filename_as_id=True,
            required_exts=[".pdf"]
        )

        documents = reader.load_data()

        # Enrich metadata
        for i, doc in enumerate(documents):
            doc.metadata.update({
                "doc_id": doc_id,
                "file_hash": self.compute_hash(file_path),
                "total_pages": len(documents),
                # the page's position in the file, the fallback locator in page_number()
                "page_index": i + 1,
            })

        logger.info(f"Loaded {len(documents)} pages from {path.name}")
        return documents
    
    def compute_hash(self, file_path: str) -> str:            # md5 hash for duplicate detection jaise bhandare me ek hota hai phechanne wala
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()