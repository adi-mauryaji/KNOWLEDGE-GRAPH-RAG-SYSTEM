"""`Extractor.warm` on both adapters (ADR-051).

Why this exists: `warm` had been on `GLiNERExtractor` since ADR-042 and its docstring said
the worker called it. Nothing called it. `main.py` warmed only the reranker and `worker.py`
warmed nothing, so after every restart the first chunk of the first upload paid the model
load inline - ~350 MB off disk, 3.0-4.7 s when the machine is idle and 992 s once on a host
with 459 MB free, where the load thrashes. A method nobody calls is not a feature, and the
only thing that keeps this one called is a test that fails when it stops happening.

The contract that `warm` exists at all on both adapters is `test_ports.py`'s, which reads
the port and fails any adapter missing a member. What is here is what warming must MEAN:
it loads, it loads once, it does not change what extraction returns, and on the adapter
with no model to load it costs nothing - least of all one of 500 daily API calls.
"""
from unittest.mock import MagicMock, patch

from graph.entity_extractor import EntityExtractor
from test_gliner_extractor import extractor, fake


SPANS = [{"text": "BERT", "label": "technology", "score": 0.91},
         {"text": "Google", "label": "organization", "score": 0.88}]


def test_warm_loads_the_model():
    """The load is the whole point: after warming, extracting must not have to load."""
    x = extractor(spans=SPANS)
    loads = []
    with patch.object(x, "_load", side_effect=lambda: loads.append(1) or fake(x)):
        x.warm()
    assert loads == [1], "warm() did not load the model"


def test_warm_twice_does_not_reload_the_model():
    """`_load` is called per chunk, so warming must leave the model in place rather than
    merely having loaded one. A second warm that reloads would mean every chunk does too."""
    x = extractor(spans=SPANS)
    first = fake(x)
    x.warm()
    x.warm()
    assert x._model is first, "warming replaced a model that was already loaded"


def test_warming_does_not_change_what_extraction_returns():
    """Guard against a warm that leaves state behind - a model in the wrong mode, a cached
    span. The entities after warming must be the entities without it."""
    cold = extractor(spans=SPANS).extract("BERT was created by Google.", "c1")
    warm_x = extractor(spans=SPANS)
    warm_x.warm()
    warm = warm_x.extract("BERT was created by Google.", "c1")

    assert [(e.name, e.type) for e in warm.entities] == [(e.name, e.type) for e in cold.entities]
    assert [e.name for e in warm.entities] == ["BERT", "Google"]


def test_warm_is_idempotent_for_extraction_count():
    """A warm that scored a probe chunk would show up as an extra call on the model. The
    local adapter has no reason to run one: loading the weights IS the cost being paid."""
    x = extractor(spans=SPANS)
    x.warm()
    assert fake(x).calls == [], "warming ran a prediction the first chunk already pays for"
    x.extract("BERT.", "c1")
    assert len(fake(x).calls) == 1


@patch("graph.entity_extractor.OpenAI")
def test_llm_extractor_warm_makes_no_api_call(mock_openai):
    """The no-op has a reason, and it is the quota. On the free tier every call is one of
    500 a day (ADR-028); a warm that sent a probe would spend one at every restart, and a
    restart loop would spend them all. It must stay a method that does nothing."""
    client = MagicMock()
    mock_openai.return_value = client

    EntityExtractor().warm()

    assert client.chat.completions.create.call_args_list == [], \
        "warming the LLM extractor called the provider"


@patch("graph.entity_extractor.OpenAI")
def test_llm_extractor_warm_returns_none_and_does_not_raise(mock_openai):
    """Whatever starts ingestion warms its extractor without knowing which one it got, so
    the no-op has to be safe to call - including with no usable key behind it."""
    mock_openai.return_value = MagicMock()
    assert EntityExtractor().warm() is None
