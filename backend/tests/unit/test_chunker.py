import pytest
from ingestion.chunker import Chunker, ChunkingStrategy
from llama_index.core import Document

class TestChunker:

    def setup_method(self):
        # Runs before EVERY test method — fresh chunker each time
        self.chunker = Chunker(
            strategy = ChunkingStrategy.RECURSIVE,
            chunk_size = 512,
            chunk_overlap = 50
        )

    def test_basic_chunking(self):
        doc = Document(text="word"*2000)
        nodes = self.chunker.chunk([doc])
        assert len(nodes) > 1
        assert all(len(node.text) <= 512*5 for node in nodes) 

    def test_metadata_preserved(self):
        doc = Document(
           text = "text_content" * 100,
           metadata = {"doc_id": "test-123", "page_label":"5"} 
        )
        nodes = self.chunker.chunk([doc])
        for node in nodes:
            assert "doc_id" in node.metadata

    def test_overlap_exists(self):
        #Adjacent chunks should share some content
        doc = Document(text = " ".join([f"sentence_{i}" for i in range(200)]))
        nodes = self.chunker.chunk([doc])

        if len(nodes) > 1:
            chunk1_words = set(nodes[0].text.split()[-20:])
            chunk2_words = set(nodes[1].text.split()[:20])
            assert len(chunk1_words & chunk2_words) > 0

    def test_chunking_ignores_metadata(self):
        """Chunk boundaries are a function of the text and the settings, never of the metadata.

        `SentenceSplitter` is metadata-aware: it splits at
        `chunk_size - len(tokenizer(metadata_str))` so that a chunk plus its metadata
        header still fits a context window. This pipeline embeds `node.text` and never
        the metadata string (`IngestionService._chunk`), so that reservation bought
        nothing and cost ~80 of the 512 tokens -- and it made the chunk count a
        function of the `doc_id`'s digits (ADR-023).
        """
        text = " ".join(f"sentence number {i} with a few filler words" for i in range(2000))
        bare = self.chunker.chunk([Document(text=text)])
        tagged_doc = Document(text=text)
        tagged_doc.metadata = {
            "page_label": "1",
            "file_path": "backend/uploads/default/01a25e95-a98f-776f-914a-3733ae92c695.pdf",
            "doc_id": "01a25e95-a98f-776f-914a-3733ae92c695",
            "file_hash": "9b3e7624e345673193afa34e1d00b24d",
            "total_pages": 17,
            "page_index": 1,
        }
        tagged = self.chunker.chunk([tagged_doc])

        assert [n.text for n in tagged] == [n.text for n in bare]

    def test_chunk_count_independent_of_doc_id(self):
        """The same document re-uploaded must chunk the same way.

        A re-upload mints a fresh uuid7, which lands in `doc_id` and again inside
        `file_path`. Those two ids tokenize to different lengths, which moved the
        effective chunk size: t5.pdf's own text gave 178, 179, 181, 182 and 183 chunks
        over 12 runs that differed in nothing else (ADR-023).
        """
        text = " ".join(f"sentence number {i} with a few filler words" for i in range(2000))
        ids = [
            "01a25e95-a98f-776f-914a-3733ae92c695",
            "01a25e95-a98f-7a57-94cc-b3271a5c99d7",
            "01a25e95-a98f-735c-8213-c750278a8942",
            "01a25e95-a98f-763e-8040-933535fb95c0",
        ]
        def chunk_with(doc_id: str) -> int:
            doc = Document(text=text)
            doc.metadata = {"doc_id": doc_id, "file_path": f"backend/uploads/default/{doc_id}.pdf"}
            return len(self.chunker.chunk([doc]))

        counts = {chunk_with(i) for i in ids}

        assert len(counts) == 1, f"chunk count varies with doc_id: {sorted(counts)}"

    def test_metadata_is_not_mutated_by_chunking(self):
        """Chunking reads the documents it is given; it does not rewrite them."""
        doc = Document(text="word " * 2000)
        doc.metadata = {"doc_id": "test-123"}
        before = dict(doc.metadata), list(doc.excluded_embed_metadata_keys), list(doc.excluded_llm_metadata_keys)

        self.chunker.chunk([doc])

        assert (dict(doc.metadata), list(doc.excluded_embed_metadata_keys),
                list(doc.excluded_llm_metadata_keys)) == before

    def test_empty_document(self):
        doc = Document(text="")
        nodes = self.chunker.chunk([doc])
        assert len(nodes) == 0
    

    
