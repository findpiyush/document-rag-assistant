from pypdf import PdfWriter
from data_loader import load_all_documents


def test_loads_supported_files_with_relative_source(tmp_path):
    (tmp_path / "a.txt").write_text("plain text file")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "b.md").write_text("# heading\nsome markdown")
    (tmp_path / "c.csv").write_text("name,value\nx,1\ny,2\n")
    (tmp_path / "skip.xyz").write_text("not a supported type")
    (tmp_path / "skip.png").write_bytes(b"\x89PNG")

    docs = load_all_documents(str(tmp_path))
    sources = {d.metadata["source"] for d in docs}

    assert sources == {"a.txt", "notes/b.md", "c.csv"}
    assert len([d for d in docs if d.metadata["source"] == "c.csv"]) == 2  # one doc per row
    assert all(d.metadata["page"] is None for d in docs)


def test_pdf_pages_are_numbered_from_one(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    with open(tmp_path / "two_pages.pdf", "wb") as f:
        writer.write(f)

    docs = load_all_documents(str(tmp_path))

    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert all(d.metadata["source"] == "two_pages.pdf" for d in docs)


def test_broken_pdf_is_skipped(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "ok.txt").write_text("still loads")

    docs = load_all_documents(str(tmp_path))

    assert [d.metadata["source"] for d in docs] == ["ok.txt"]
