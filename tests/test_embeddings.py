import numpy as np
import pytest

from agentmem import CallableEmbedder, HashingEmbedder, get_embedder


def test_hashing_shape_norm_determinism():
    e = HashingEmbedder(256)
    a = e.embed(["hello world", "привет мир"])
    b = e.embed(["hello world", "привет мир"])
    assert a.shape == (2, 256)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, b)


def test_hashing_similarity_ordering():
    e = HashingEmbedder()
    q, near, far = e.embed(["память агента", "память агентов и поиск", "рецепт борща со сметаной"])
    assert q @ near > q @ far


def test_empty_text_is_zero_vector():
    v = HashingEmbedder(64).embed([""])[0]
    assert np.all(v == 0)


def test_callable_embedder_validates_shape():
    good = CallableEmbedder(lambda xs: [[1.0, 0.0, 0.0]] * len(xs), dim=3, name="fake")
    assert good.embed(["a", "b"]).shape == (2, 3)
    bad = CallableEmbedder(lambda xs: [[1.0, 0.0]] * len(xs), dim=3, name="bad")
    with pytest.raises(ValueError):
        bad.embed(["a"])


def test_get_embedder_specs():
    assert get_embedder().name == "hashing-512"
    assert get_embedder("hashing:128").dim == 128
    with pytest.raises(ValueError):
        get_embedder("nope")
