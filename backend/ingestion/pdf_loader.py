from core.file_hash import file_hash
from llama_index.core import SimpleDirectoryReader, Document
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)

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
                # The page's position in the file, and the only page number used downstream.
                # A PDF also carries a page LABEL - what the page prints - and it is not a
                # reliable locator: int("I") raises on llama.pdf, whose appendix is numbered
                # in roman, and bert.pdf labels 1..11 then restarts 1..5 for its appendix, so
                # "page 1" names two different pages. Both crashed or mislabelled the chunk
                # stage. Measured over the 41-document corpus, the label equals this position
                # in 39 of 41 documents, and in the two where it does not it is either
                # ambiguous or unparseable - so the label adds nothing and is dropped. A PDF
                # whose printed numbering is offset (a book chapter starting at page 247)
                # would be cited by position rather than by its printed number; none of the
                # corpus is, and a reader checking a citation jumps to a position anyway.
                "page_index": i + 1,
            })

        logger.info(f"Loaded {len(documents)} pages from {path.name}")
        return documents
    
    def compute_hash(self, file_path: str) -> str:
        """Content fingerprint for duplicate detection. Delegates to core.file_hash so the
        upload seam (which has the bytes) and this (which has a path) cannot drift apart."""
        return file_hash(file_path)