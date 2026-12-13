"""中文语料与中文 tokenizer 的测试。"""
from pathlib import Path

import pytest

from gpt.data import download_corpus
from gpt.tokenizer import CharTokenizer

ZH_SAMPLE = "第一回 灵根育孕源流出　心性修持大道生\n却说那花果山，山中有一块仙石。"


def test_chinese_char_roundtrip():
    tok = CharTokenizer(ZH_SAMPLE)
    assert tok.decode(tok.encode(ZH_SAMPLE)) == ZH_SAMPLE
    assert tok.vocab_size == len(set(ZH_SAMPLE))


def test_chinese_unknown_char_raises():
    tok = CharTokenizer("你好")
    with pytest.raises(ValueError, match="不在词表"):
        tok.encode("再见")


def test_xiyouji_corpus_stats():
    path = Path("xiyouji.txt")
    if not path.exists():
        pytest.skip("xiyouji.txt 尚未生成，先运行 scripts/build_xiyouji.py")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("第一回")
    assert text.rstrip().endswith("《西游记》至此终。")
    assert 700_000 <= len(text) <= 760_000, len(text)
    assert 4_000 <= len(set(text)) <= 5_000, len(set(text))


def test_download_corpus_from_file_url(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("你好，世界", encoding="utf-8")
    dst = tmp_path / "dst.txt"
    out = download_corpus(src.as_uri(), dst)
    assert out == dst
    assert dst.read_text(encoding="utf-8") == "你好，世界"
