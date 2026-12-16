"""Convert Markdown academic report to official Word .docx format (Times New Roman 13pt, A4, 1.5 line spacing)."""
from __future__ import annotations

import re
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


def add_page_number_footer(doc: Document) -> None:
    """Add centered dynamic page numbering in Word footer."""
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        fldChar1 = OxmlElement("w:fldChar")
        fldChar1.set(qn("w:fldCharType"), "begin")
        instrText = OxmlElement("w:instrText")
        instrText.set(qn("xml:space"), "preserve")
        instrText.text = "PAGE"
        fldChar2 = OxmlElement("w:fldChar")
        fldChar2.set(qn("w:fldCharType"), "end")
        run._r.append(fldChar1)
        run._r.append(instrText)
        run._r.append(fldChar2)


def configure_styles(doc: Document) -> None:
    """Apply Vietnamese academic A4 formatting: Times New Roman 13pt, 1.5 line spacing."""
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.2)
        section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(13)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    for level, size in [(1, 16), (2, 14), (3, 13)]:
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Times New Roman"
        h._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        h.paragraph_format.space_after = Pt(6)


def latex_to_readable(expr: str) -> str:
    """Convert inline LaTeX tokens into clean Unicode math text for Word."""
    s = expr
    # Regex cleanups
    while r"\frac" in s:
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if new_s == s:
            new_s = re.sub(r"\\frac\s*([a-zA-Z0-9]+)\s*([a-zA-Z0-9]+)", r"(\1)/(\2)", s)
            if new_s == s:
                s = s.replace(r"\frac", "")
                break
        s = new_s

    while r"\sqrt" in s:
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
        if new_s == s:
            s = s.replace(r"\sqrt", "√")
            break
        s = new_s

    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\mathcal\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1̂", s)
    s = re.sub(r"\\mathbb\{R\}", "ℝ", s)
    s = re.sub(r"\\mathbb\{N\}", "ℕ", s)
    s = re.sub(r"\\mathbb\{I\}", "𝕀", s)
    s = re.sub(r"\\overline\{([^{}]+)\}", r"|\1|", s)

    repls = [
        (r"\begin{cases}", ""), (r"\end{cases}", ""), (r"\begin", ""), (r"\end", ""),
        (r"\left", ""), (r"\right", ""), (r"\Big", ""), (r"\quad", "  "),
        (r"\hat{y}", "ŷ"), (r"\bar{y}", "ȳ"), (r"\bar{v}", "v̄"), (r"\bar", ""),
        (r"\hat{p}", "p̂"), (r"\hat", ""),
        (r"\alpha", "α"), (r"\beta", "β"), (r"\gamma", "γ"), (r"\lambda", "λ"),
        (r"\sigma", "σ"), (r"\varepsilon", "ε"), (r"\epsilon_{noise}", "ε_noise"), (r"\epsilon", "ε"),
        (r"\eta", "η"), (r"\pi", "π"), (r"\Delta", "Δ"), (r"\Phi", "Φ"), (r"\Theta", "Θ"),
        (r"\varphi", "φ"), (r"\theta", "θ"), (r"\partial", "∂"), (r"\sum", "∑"),
        (r"\lceil", "⌈"), (r"\rceil", "⌉"), (r"\times", "×"), (r"\approx", "≈"),
        (r"\le", "≤"), (r"\ge", "≥"), (r"\in", "∈"), (r"\pm", "±"), (r"\rightarrow", "→"),
        (r"\dots", "…"), (r"\cdot", "·"), (r"\%", "%"), (r"\_", "_"), (r"\#", "#"),
        (r"\{", "{"), (r"\}", "}"), (r"\ ", " "), (r"\,", " "),
        (r"\ln", "ln"), (r"\sin", "sin"), (r"\cos", "cos"), (r"\exp", "exp"),
        (r"\max", "max"), (r"\min", "min"), (r"\nabla", "∇"), (r"\Omega", "Ω"),
        (r"\mu", "μ"), (r"\Sigma", "Σ"), (r"^\circ", "°"), (r"\circ", "°"),
    ]
    for k, v in repls:
        s = s.replace(k, v)
    s = s.replace("{", "").replace("}", "")
    return s


def add_math_runs(paragraph, text: str, font_size: Pt | None = None, italic: bool = False) -> None:
    """Render Unicode math with Word superscript (^) and subscript (_) formatting."""
    tokens = re.split(r"(\^[A-Za-z0-9\-.*()+]+|_[A-Za-z0-9\-.*(),]+)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("^") and len(tok) > 1:
            r = paragraph.add_run(tok[1:])
            r.font.superscript = True
        elif tok.startswith("_") and len(tok) > 1:
            r = paragraph.add_run(tok[1:])
            r.font.subscript = True
        else:
            r = paragraph.add_run(tok)
        if italic:
            r.italic = True
        if font_size:
            r.font.size = font_size


def add_formatted_runs(paragraph, text: str) -> None:
    """Parse **bold**, *italic*, `code`, and inline $math$ spans cleanly."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$\n]+\$)")
    parts = pattern.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            add_formatted_runs_inner(paragraph, part[2:-2], bold=True)
        elif part.startswith("*") and part.endswith("*"):
            add_formatted_runs_inner(paragraph, part[1:-1], italic=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(11)
        elif part.startswith("$") and part.endswith("$"):
            add_math_runs(paragraph, latex_to_readable(part[1:-1]), italic=True)
        else:
            paragraph.add_run(part)


def add_formatted_runs_inner(paragraph, text: str, bold: bool = False, italic: bool = False) -> None:
    pattern = re.compile(r"(\$[^$\n]+\$|`[^`]+`)")
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            before = len(paragraph.runs)
            add_math_runs(paragraph, latex_to_readable(part[1:-1]), italic=True)
            for r in paragraph.runs[before:]:
                r.bold = bold
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(11)
            r.bold = bold
        else:
            r = paragraph.add_run(part)
            r.bold = bold
            r.italic = italic


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    rows = []
    for line in table_lines:
        stripped = line.strip().strip("|")
        cells = [c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", stripped)]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)

    if not rows:
        return

    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx]
        for c_idx in range(n_cols):
            val = row_data[c_idx] if c_idx < len(row_data) else ""
            cell = row.cells[c_idx]
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            add_formatted_runs(p, val)
            for run in p.runs:
                run.font.size = Pt(11)
                if r_idx == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            if r_idx == 0:
                set_cell_shading(cell, "1B365D")
            elif r_idx % 2 == 1:
                set_cell_shading(cell, "F5F7FA")

    doc.add_paragraph("")


def markdown_to_docx(md_path: str | Path, docx_path: str | Path, base_dir: str | Path | None = None) -> None:
    md_file = Path(md_path)
    base = Path(base_dir) if base_dir else md_file.parent
    lines = md_file.read_text(encoding="utf-8").splitlines()

    doc = Document()
    configure_styles(doc)
    add_page_number_footer(doc)

    in_code = False
    code_buf: list[str] = []
    table_buf: list[str] = []
    img_pattern = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")

    def flush_table():
        nonlocal table_buf
        if table_buf:
            add_markdown_table(doc, table_buf)
            table_buf = []

    for raw_line in lines:
        line = raw_line.rstrip()

        if line.strip().startswith("```"):
            flush_table()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.left_indent = Cm(0.5)
                run = p.add_run("\n".join(code_buf))
                run.font.name = "Consolas"
                run.font.size = Pt(9.5)
            continue

        if in_code:
            code_buf.append(line)
            continue

        if line.strip().startswith("|") and "|" in line.strip()[1:]:
            table_buf.append(line)
            continue
        else:
            flush_table()

        if line.strip() == "---pagebreak---":
            doc.add_page_break()
            continue

        if line.strip() in {"---", "***"}:
            continue

        img_match = img_pattern.match(line.strip())
        if img_match:
            caption, rel_path = img_match.groups()
            img_path = Path(rel_path)
            if not img_path.is_absolute():
                img_path = (base / rel_path).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(img_path), width=Inches(6.0))
                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r_cap = p_cap.add_run(caption)
                    r_cap.italic = True
                    r_cap.font.size = Pt(11)
            continue

        if not line.strip():
            continue

        if line.startswith("# "):
            h = doc.add_heading("", level=1)
            add_formatted_runs(h, line[2:].strip())
        elif line.startswith("## "):
            h = doc.add_heading("", level=2)
            add_formatted_runs(h, line[3:].strip())
        elif line.startswith("### "):
            h = doc.add_heading("", level=3)
            add_formatted_runs(h, line[4:].strip())
        elif line.startswith("#### "):
            p = doc.add_paragraph()
            r = p.add_run(line[5:].strip())
            r.bold = True
        elif line.strip().startswith(">EQ: "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            eq_clean = latex_to_readable(line.strip()[5:].strip())
            add_math_runs(p, eq_clean, font_size=Pt(12.5), italic=True)
            for r in p.runs:
                r.font.name = "Cambria Math"
        elif line.strip().startswith(">CENTER: "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, line.strip()[9:].strip())
        elif line.strip().startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_formatted_runs(p, line.strip()[2:].strip())
            for r in p.runs:
                r.italic = True
        elif re.match(r"^\s*[-*]\s+", line):
            clean = re.sub(r"^\s*[-*]\s+", "", line)
            p = doc.add_paragraph(style="List Bullet")
            add_formatted_runs(p, clean)
        elif re.match(r"^\s*\d+\.\s+", line):
            clean = re.sub(r"^\s*\d+\.\s+", "", line)
            p = doc.add_paragraph(style="List Number")
            add_formatted_runs(p, clean)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_formatted_runs(p, line.strip())

    flush_table()
    doc.save(docx_path)
    print(f"Saved Word document: {docx_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        markdown_to_docx(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
