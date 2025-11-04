from ddmd_demonstrator.main import get_greeting


def test_get_greeting():
    assert get_greeting() == "hello world!"
