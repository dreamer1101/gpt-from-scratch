"""下载四大名著语料，合并《三国演义》《水浒传》《西游记》为 classics.txt。

数据来源：https://github.com/tennessine/corpus（UTF-8 简体，公版文本）。
用法：
    python scripts/build_classics.py
"""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data import CLASSICS_ZIP_URL, fetch_bytes

BOOKS = ("《三国演义》", "《水浒传》", "《西游记》")


def identify_book(text: str) -> str | None:
    """按首行书名识别是哪一部（语料文件首行为《书名》作者）。"""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    for book in BOOKS:
        if first_line.startswith(book):
            return book
    return None


def main() -> None:
    blob = fetch_bytes(CLASSICS_ZIP_URL, timeout=300)
    archive = zipfile.ZipFile(io.BytesIO(blob))
    parts: dict[str, str] = {}
    for name in archive.namelist():
        if not name.lower().endswith(".txt"):
            continue
        text = archive.read(name).decode("utf-8")
        book = identify_book(text)
        if book is not None:
            parts[book] = text.strip()

    missing = [book for book in BOOKS if book not in parts]
    if missing:
        raise RuntimeError(f"压缩包里缺少这些书：{missing}")

    combined = "\n\n".join(parts[book] for book in BOOKS) + "\n"
    out = Path("classics.txt")
    out.write_text(combined, encoding="utf-8")
    detail = "，".join(f"{book}{len(parts[book])} 字" for book in BOOKS)
    print(f"写入 {out}：{len(combined)} 字符（{detail}），唯一字符 {len(set(combined))}")


if __name__ == "__main__":
    main()
