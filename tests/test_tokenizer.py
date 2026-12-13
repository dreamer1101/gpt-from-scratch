import pytest

from gpt.tokenizer import CharTokenizer


def test_vocab_size_is_65():
    tok = CharTokenizer.from_file()
    assert tok.vocab_size == 65


def test_roundtrip():
    tok = CharTokenizer.from_file()
    text = "ROMEO:\nHello, world!  "
    assert tok.decode(tok.encode(text)) == text


def test_unknown_char_raises():
    tok = CharTokenizer.from_file()
    with pytest.raises(ValueError, match="不在词表"):
        tok.encode("中文")
