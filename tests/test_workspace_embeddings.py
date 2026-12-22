import numpy as np

from src.retrieval.embeddings import workspace_embedding_model


def test_workspace_embedding_ranks_inflected_research_terms():
    model = workspace_embedding_model()
    passages = [
        "Participants registered online and received a completion certificate.",
        "The ibuprofen trial compared treated patients with a placebo group.",
        "The study calculated annual changes in industrial emissions.",
    ]
    vectors = np.array(list(model.embed(passages)))
    query = next(model.query_embed("Which comparison group did the ibuprofen study use?"))

    assert np.argmax(vectors @ query) == 1
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)


def test_workspace_embedding_matches_word_forms_and_unicode():
    model = workspace_embedding_model()
    relevant, unrelated = model.embed(("The warranty lasts two years.", "The notebooks come in green."))
    question = next(model.query_embed("How long do warranties last?"))

    assert relevant @ question > unrelated @ question
    assert np.array_equal(*model.embed(("café", "CAFE\u0301")))


def test_workspace_embedding_accepts_empty_questions():
    model = workspace_embedding_model()
    vectors = list(model.embed(("", "The and a", "?!")))

    assert all(vector.dtype == np.float32 and not vector.any() for vector in vectors)
    assert list(model.embed(())) == []
