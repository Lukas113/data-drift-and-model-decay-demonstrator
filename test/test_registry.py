import pytest

from ddmd_demonstrator.registry import Registry


def test_class_is_registered() -> None:
    r = Registry()

    assert len(r) == 0

    @r.register("A")
    class A:
        pass

    assert len(r) == 1
    assert r["A"] == A
    assert "A" in r

    @r.register("B")
    class B:
        pass

    assert len(r) == 2
    assert r["B"] == B
    assert "B" in r


def test_non_unique_identifier() -> None:
    r = Registry()

    @r.register("A")
    class A:
        pass

    with pytest.raises(Exception, match="unique"):
        # second registration with the same identifier must raise exception
        @r.register("A")
        class B:
            pass
