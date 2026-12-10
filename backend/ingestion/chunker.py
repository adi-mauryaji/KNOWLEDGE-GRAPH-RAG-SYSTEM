from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document, TextNode
from collections.abc import Sequence
from enum import Enum
from typing import cast

class ChunkingStrategy(str, Enum):
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"

class Chunker:

    def __init__(
            self,
            strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
            chunk_size: int = 512,
            chunk_overlap: int = 50,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: list[Document]) -> list[TextNode]:
        if self.strategy == ChunkingStrategy.RECURSIVE:
            return self._recursive_chunk(documents)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return self._sentence_chunk(documents)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
    @staticmethod
    def _metadata_blind(documents: list[Document]) -> list[Document]:
        """Copies whose metadata is hidden from the splitter's own size budget.

        `SentenceSplitter` is metadata-aware: it splits at
        `chunk_size - len(tokenizer(metadata_str))`, where `metadata_str` is the longer
        of the EMBED and LLM renderings, so that a chunk plus its metadata header still
        fits a context window. Nothing in this pipeline prepends that header --
        `IngestionService._chunk` stores `node.text` -- so the reservation bought no
        room and cost real text: in production, where `LocalBlobStore` resolves the blob to
        an ABSOLUTE path, the metadata measured 122 tokens and 512 meant **390**. Measured
        again after the fix: the 44-document corpus re-chunked 3984 -> 3074, -22.8%, and
        3984 x 390/512 predicts 3035. Worse, the metadata holds a fresh
        uuid7 twice (`doc_id`, and again inside `file_path`), two ids of equal length
        tokenize to different lengths, and so the boundaries moved on re-upload. That
        is why one file re-chunked to 188 where the same bytes had given 183 the same
        day: t5.pdf's own text gives 178 to 183 chunks over 12 runs differing in
        nothing but the id, and `1910.01719v1.pdf` itself re-ingested 188 -> 144 (ADR-023).

        Excluding every key empties `metadata_str`, so the budget is the configured
        `chunk_size` and the split is a function of the text and the settings alone.
        `node.metadata` is untouched -- only the EMBED/LLM renderings are, and this
        pipeline reads neither -- and the copies keep `id_`, which
        `_postprocess_parsed_nodes` needs to map each node back to its page.
        """
        blind = []
        for doc in documents:
            hidden = doc.model_copy()
            keys = list(doc.metadata.keys())
            hidden.excluded_embed_metadata_keys = keys
            hidden.excluded_llm_metadata_keys = keys
            blind.append(hidden)
        return blind

    @staticmethod
    def _unblind(nodes: Sequence[BaseNode]) -> list[TextNode]:
        """Drop the exclusions the split borrowed, so the nodes render metadata normally.

        `SentenceSplitter` is typed `-> List[BaseNode]` but builds `TextNode`s
        (`build_nodes_from_splits`), so the cast states a fact the stub loses. It used to
        be two unchecked returns in this file; now it is one place.
        """
        for node in nodes:
            node.excluded_embed_metadata_keys = []
            node.excluded_llm_metadata_keys = []
        return cast(list[TextNode], list(nodes))

    def _recursive_chunk(self, documents: list[Document]) -> list[TextNode]:
        splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            paragraph_separator="\n\n",
        )

        nodes = self._unblind(splitter.get_nodes_from_documents(self._metadata_blind(documents)))
        nodes = [node for node in nodes if node.text.strip()]

        for i, node in enumerate(nodes):
            node.metadata["chunk_index"] = i
            node.metadata["chunk_total"] = len(nodes)

        return nodes
    
    def _sentence_chunk(self, documents: list[Document]) -> list[TextNode]:
        splitter = SentenceSplitter(chunk_size=256, chunk_overlap=20)
        return self._unblind(splitter.get_nodes_from_documents(self._metadata_blind(documents)))
    