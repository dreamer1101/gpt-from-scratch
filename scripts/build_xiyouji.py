"""下载《西游记》100 回并合并为 xiyouji.txt（UTF-8）。

数据来源：https://github.com/gazhikaba/xiyouji_txt（公版文本，源自 ctext.org）。
用法：
    python scripts/build_xiyouji.py
"""
import io
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data import XIYOUJI_ZIP_URL, fetch_bytes


def chapter_key(name: str) -> int:
    """文件名形如 '001 灵根育孕源流出....txt'，提取回目数字用于排序。"""
    match = re.search(r"(\d{3})", name)
    return int(match.group(1)) if match else 10**6


def main() -> None:
    blob = fetch_bytes(XIYOUJI_ZIP_URL)
    archive = zipfile.ZipFile(io.BytesIO(blob))
    names = [n for n in archive.namelist() if n.lower().endswith(".txt")]
    chapters = [
        archive.read(name).decode("utf-8") for name in sorted(names, key=chapter_key)
    ]
    text = "\n\n".join(chapter.strip() for chapter in chapters) + "\n"
    out = Path("xiyouji.txt")
    out.write_text(text, encoding="utf-8")
    print(
        f"写入 {out}：{len(text)} 字符，{len(chapters)} 回，唯一字符 {len(set(text))}"
    )


if __name__ == "__main__":
    main()
