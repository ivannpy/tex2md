"""Print the text layer and the outline of a PDF as JSON. Run by ``tex2md.verify.pdftext`` with the Python of
marker's environment, the only one that has pypdfium2 (this package itself has no dependencies):

    python -I _dump.py FILE.pdf   ->   {"pages": ["text of page 1", ...], "toc": [{"level", "title", "page"}, ...]}

The text is what pdfium gives, untouched: lines end in "\\r\\n" and a hyphen at the end of a line is "\\x02".
"""
import json
import sys


def main(path):
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(path)
    pages = [doc[i].get_textpage().get_text_bounded() for i in range(len(doc))]
    toc = [{"level": item.level, "title": item.title, "page": (item.page_index or 0) + 1} for item in doc.get_toc()]
    json.dump({"pages": pages, "toc": toc}, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1])
