"""article/article.md -> article/article.pdf, using Microsoft Edge to print.

Handles only the Markdown the article uses: headings, paragraphs, tables,
images, numbered lists, block quotes, **bold** and [placeholders].
Placeholders still to be filled in are highlighted yellow.
"""
import html
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "article" / "article.md"
PAGE = ROOT / "article" / "article.html"
PDF = ROOT / "article" / "article.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
@page { size: A4; margin: 18mm 17mm; }
body { font: 10.5pt/1.42 Cambria, Georgia, serif; color: #111; margin: 0; }
h1 { font-size: 17pt; line-height: 1.2; text-align: center; margin: 0 0 8pt; }
h2 { font-size: 12.5pt; margin: 13pt 0 5pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 9pt 0 3pt; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; orphans: 3; widows: 3; }
p.byline, p.note { text-align: center; color: #555; }
table { border-collapse: collapse; margin: 3pt auto 9pt; font: 8.5pt Calibri, Arial, sans-serif;
        break-inside: avoid; }
th { border-top: 1.2pt solid #111; border-bottom: .6pt solid #111; }
th, td { padding: 2pt 6pt; text-align: center; }
tbody tr:last-child td { border-bottom: 1.2pt solid #111; }
p.caption { font-size: 9pt; text-align: left; break-after: avoid; }
p.figcaption { font-size: 9pt; text-align: left; }
figure { margin: 6pt 0 8pt; break-inside: avoid; }
img { width: 100%; max-height: 120mm; object-fit: contain; }
ol { padding-left: 16pt; font-size: 9.5pt; } li { margin-bottom: 2pt; overflow-wrap: anywhere; }
mark { background: #ffe66b; }
"""


def inline(text):
    text = html.escape(text, quote=False)
    text = text.replace("-&gt;", "\u2192")
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # placeholders such as [Your name]; citation numbers like [4, 5] are not touched
    text = re.sub(r"\[((?:Your|your|Author|university)[^\]]*)\]", r"<mark>[\1]</mark>", text)
    return text


def convert(markdown):
    # A heading may be followed directly by text, so give every heading its own block.
    markdown = re.sub(r"(?m)^(#{1,3} .*)$", r"\1\n", markdown)
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", markdown) if b.strip()]
    out, i = [], 0
    while i < len(blocks):
        block = blocks[i]
        lines = block.split("\n")
        if m := re.match(r"(#{1,3}) (.*)", lines[0]):
            level = len(m[1])
            out.append(f"<h{level}>{inline(m[2])}</h{level}>")
        elif lines[0].startswith("|"):
            cells = [[inline(c.strip()) for c in l.strip().strip("|").split("|")] for l in lines]
            head = "".join(f"<th>{c}</th>" for c in cells[0])
            body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                           for r in cells[2:])
            table = f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
            # keep the caption paragraph on the same page as its table
            if out and out[-1].startswith('<p class="caption">'):
                out[-1] = f'<div style="break-inside:avoid">{out[-1]}{table}</div>'
            else:
                out.append(table)
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)", block):
            caption = inline(" ".join(blocks[i + 1].split("\n")))
            out.append(f'<figure><img src="{m[2]}" alt="{html.escape(m[1])}">'
                       f'<p class="figcaption">{caption}</p></figure>')
            i += 1
        elif re.match(r"\d+\. ", lines[0]):
            items = re.split(r"\n(?=\d+\. )", block)
            out.append("<ol>" + "".join(
                f"<li>{inline(' '.join(re.sub(r'^\d+\. ', '', t).split()))}</li>"
                for t in items) + "</ol>")
        elif lines[0].startswith(">"):
            out.append(f'<p class="note">{inline(" ".join(l.lstrip("> ") for l in lines))}</p>')
        else:
            kind = ""
            if block.startswith("**Table"):
                kind = ' class="caption"'
            elif block.startswith("[Your name]"):
                kind = ' class="byline"'
            out.append(f"<p{kind}>{inline(' '.join(lines))}</p>")
        i += 1
    return "\n".join(out)


def main():
    body = convert(SOURCE.read_text(encoding="utf-8"))
    PAGE.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                    f"<title>Article</title><style>{CSS}</style></head><body>{body}</body></html>",
                    encoding="utf-8")
    PDF.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={PDF}", PAGE.as_uri()],
                       check=True, timeout=120, capture_output=True)
    if not PDF.exists():
        raise SystemExit("Edge did not produce a PDF.")
    print("saved", PDF, f"({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
