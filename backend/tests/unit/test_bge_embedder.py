"""BAAI model card: the retrieval instruction goes on queries only, never on passages (issue 6)."""
from unittest.mock import MagicMock, patch

import numpy as np

from embeddings import bge_embedder


def make():
    with patch.object(bge_embedder, "SentenceTransformer") as model_cls:
        model = model_cls.return_value
        model.get_sentence_embedding_dimension.return_value = 2
        model.encode.side_effect = lambda x, **kw: np.zeros((len(x), 2)) if isinstance(x, list) else np.zeros(2)
        return bge_embedder.BGEEmbedder("test-model"), model


def test_queries_get_the_instruction():
    embedder, model = make()
    embedder.embed_text("who made bert")
    assert model.encode.call_args.args[0] == bge_embedder.QUERY_INSTRUCTION + "who made bert"


def test_passages_are_embedded_as_they_are():
    embedder, model = make()
    embedder.embed_batch(["BERT was created by Google."])
    assert model.encode.call_args.args[0] == ["BERT was created by Google."]
