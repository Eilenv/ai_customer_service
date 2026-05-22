"""从 test_product.txt 初始化向量数据库。运行：python -m src.seed_data"""

from pathlib import Path

from src.rag.retriever import build_vectorstore


def load_and_chunk(filepath: str) -> list[str]:
    raw = Path(filepath).read_text(encoding="utf-8")
    lines = raw.strip().split("\n")
    chunks: list[str] = []
    buf: list[str] = []
    section_title = ""

    for line in lines:
        line = line.strip()
        if not line:
            if buf:
                chunks.append(f"{section_title}\n" + "\n".join(buf) if section_title else "\n".join(buf))
                buf = []
                section_title = ""
            continue

        # 编号行视为段落标题或新条目
        if line[0].isdigit() and "." in line[:4]:
            if buf:
                chunks.append(f"{section_title}\n" + "\n".join(buf) if section_title else "\n".join(buf))
                buf = []
            section_title = line
            continue

        if line.startswith("Q：") or line.startswith("Q:"):
            if buf:
                chunks.append(f"{section_title}\n" + "\n".join(buf) if section_title else "\n".join(buf))
                buf = []
            section_title = line
            continue

        buf.append(line)

    if buf:
        chunks.append(f"{section_title}\n" + "\n".join(buf) if section_title else "\n".join(buf))

    return [c for c in chunks if len(c) > 20]


def seed():
    filepath = Path(__file__).parent.parent / "test_product.txt"
    docs = load_and_chunk(str(filepath))
    store = build_vectorstore(docs)
    print(f"知识库初始化完成：{len(docs)} 个文档块已导入 Chroma（源文件：{filepath}）")
    for i, d in enumerate(docs, 1):
        print(f"  [{i}] {d[:60]}...")


if __name__ == "__main__":
    seed()
