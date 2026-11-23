from src.preprocessing import clean_text


def test_removes_url_and_mention():
    cleaned = clean_text("Hello @someone see https://example.com this!")
    assert "example.com" not in cleaned
    assert "@someone" not in cleaned
    assert "Hello" in cleaned


def test_empty_and_whitespace():
    assert clean_text("   ") == ""
    assert clean_text("a   b") == "a b"


def test_keeps_words():
    assert clean_text("I am so happy today") == "I am so happy today"
