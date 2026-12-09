# Copyright 2026 Tianyi Ma, Zhengzhou University
# SPDX-License-Identifier: Apache-2.0
"""Build manuscript.docx from manuscript.tex with pandoc.

The MDPI class macros are rewritten into plain LaTeX, figure/table numbers are
resolved here (pandoc does not number them in .docx), and references are
rendered from references.bib with the MDPI citation style (mdpi.csl).

Requires: pip install pypandoc_binary
Usage (from the repository root):
    python3 paper/mdpi-animals/build_docx.py
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent

BACK_MATTER = [
    ("authorcontributions", "Author Contributions"),
    ("funding", "Funding"),
    ("institutionalreview", "Institutional Review Board Statement"),
    ("informedconsent", "Informed Consent Statement"),
    ("dataavailability", "Data Availability Statement"),
    ("acknowledgments", "Acknowledgments"),
    ("conflictsofinterest", "Conflicts of Interest"),
]


def braced(text: str, start: int) -> tuple[str, int]:
    """Return the content of the brace group opening at text[start] and the end index."""
    assert text[start] == "{", text[start:start + 20]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def macro_arg(text: str, name: str) -> str:
    m = re.search(r"\\" + name + r"(\[[^\]]*\])?\{", text)
    if not m:
        raise KeyError(name)
    return braced(text, m.end() - 1)[0]


def replace_macro(text: str, name: str, fn) -> str:
    out, pos = [], 0
    pattern = re.compile(r"\\" + name + r"\{")
    while True:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            return "".join(out)
        arg, end = braced(text, m.end() - 1)
        out.append(text[pos:m.start()])
        out.append(fn(arg))
        pos = end


def number_floats(body: str) -> tuple[str, dict[str, str]]:
    numbers: dict[str, str] = {}
    counters = {"figure": 0, "table": 0}

    def env(m: re.Match) -> str:
        kind, content = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]*)\}", content)
        counters[kind] += 1
        n = str(counters[kind])
        if lab:
            numbers[lab.group(1)] = n
        prefix = "Figure" if kind == "figure" else "Table"
        content = re.sub(r"\\caption\{", r"\\caption{\\textbf{" + prefix + " " + n + r".} ", content,
                         count=1)
        return "\\begin{" + kind + "}" + content + "\\end{" + kind + "}"

    body = re.sub(r"\\begin\{(figure|table)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", env, body,
                  flags=re.S)
    return body, numbers


def to_plain_latex(src: str) -> str:
    head, body = src.split("\\begin{document}", 1)
    body = body.split("\\end{document}", 1)[0]

    title = macro_arg(head, "Title")
    address = macro_arg(head, "address")
    corres = macro_arg(head, "corres")
    simple = macro_arg(head, "simplesumm")
    abstract = macro_arg(head, "abstract")
    keywords = macro_arg(head, "keyword")
    orcid = re.search(r"\\newcommand\{\\orcidauthorA\}\{([^}]*)\}", head).group(1)

    body = re.sub(r"\\begin\{adjustwidth\}\{[^}]*\}\{[^}]*\}|\\end\{adjustwidth\}", "", body)
    body = re.sub(r"\\reftitle\{References\}", r"\\section*{References}", body)
    body = re.sub(r"\\bibliography\{[^}]*\}", "", body)
    body = re.sub(r"\\PublishersNote\{\}", "", body)
    body = re.sub(r"\\vspace\{[^}]*\}", "", body)
    for macro, heading in BACK_MATTER:
        body = replace_macro(body, macro, lambda a, h=heading: f"\\section*{{{h}}}\n{a}\n")
    m = re.search(r"\\abbreviations\{Abbreviations\}\{", body)
    if m:
        arg, end = braced(body, m.end() - 1)
        arg = arg.replace("\\\\\n\\noindent", "")
        body = body[:m.start()] + "\\section*{Abbreviations}\n" + arg + body[end:]

    body, numbers = number_floats(body)
    body = re.sub(r"\\ref\{([^}]*)\}", lambda m: numbers.get(m.group(1), "??"), body)
    body = re.sub(r"\\begin\{tabularx\}\{\\textwidth\}\{([^}]*)\}",
                  lambda m: "\\begin{tabular}{" + m.group(1).replace("X", "l").replace("C", "c")
                  + "}", body)
    body = body.replace("\\end{tabularx}", "\\end{tabular}")
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}./]+)\}",
                  lambda m: "\\includegraphics" + (m.group(1) or "") + "{figures/" + m.group(2)
                  + ".png}", body)

    front = (
        "\\section*{" + title + "}\n\n"
        "Tianyi Ma *\n\n"
        + address.strip() + "\n\n"
        "ORCID: " + orcid + "\n\n"
        "* " + corres.strip() + "\n\n"
        "\\section*{Simple Summary}\n" + simple.strip() + "\n\n"
        "\\section*{Abstract}\n" + abstract.strip() + "\n\n"
        "\\textbf{Keywords:} " + keywords.strip() + "\n\n"
    )
    doc = front + body
    doc = replace_macro(doc, "placeholder", lambda a: "\\textbf{[" + a + "]}")
    doc = replace_macro(doc, "file", lambda a: "\\texttt{" + a.replace("_", "\\_") + "}")
    doc = re.sub(r"\\label\{[^}]*\}", "", doc)
    return "\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n" + doc \
        + "\n\\end{document}\n"


def plain_text(latex: str) -> str:
    t = re.sub(r"~?\\cite\{[^}]*\}", "", latex)
    t = t.replace("~", " ").replace("\\ ", " ")
    t = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def write_front_matter(src: str) -> None:
    head = src.split("\\begin{document}", 1)[0]
    parts = {
        "Title": macro_arg(head, "Title"),
        "Simple Summary": macro_arg(head, "simplesumm"),
        "Abstract": macro_arg(head, "abstract"),
        "Keywords": macro_arg(head, "keyword"),
    }
    lines = ["# Front matter for the MDPI submission form", "",
             "Exported from `manuscript.tex` by `build_docx.py`. Paste each block into the "
             "matching field of the submission system.", ""]
    for name, text in parts.items():
        body = plain_text(text)
        count = f" ({len(body.split())} words)" if name in ("Simple Summary", "Abstract") else ""
        lines += [f"## {name}{count}", "", body, ""]
    (HERE / "front-matter.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    src = (HERE / "manuscript.tex").read_text(encoding="utf-8")
    write_front_matter(src)
    plain = to_plain_latex(src)
    with tempfile.NamedTemporaryFile("w", suffix=".tex", dir=HERE, delete=False,
                                     encoding="utf-8") as tmp:
        tmp.write(plain)
        tmp_path = Path(tmp.name)
    try:
        pypandoc.convert_file(
            str(tmp_path), "docx", format="latex",
            outputfile=str(HERE / "manuscript.docx"),
            extra_args=[
                "--citeproc",
                f"--bibliography={HERE / 'references.bib'}",
                f"--csl={HERE / 'mdpi.csl'}",
                f"--resource-path={HERE}",
                "--number-sections",
                "--metadata=link-citations:false",
            ],
            cworkdir=str(HERE),
        )
    finally:
        tmp_path.unlink()
    print(f"wrote {HERE / 'manuscript.docx'}")


if __name__ == "__main__":
    main()
