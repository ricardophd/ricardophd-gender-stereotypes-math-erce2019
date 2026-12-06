# -*- coding: utf-8 -*-
"""Helpers: number formatting, tables (markdown), docx post-processing, page break."""
import re, subprocess, os
import docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MINUS = '−'


def f(x, d=1):
    s = f'{x:.{d}f}'
    if s.startswith('-') and float(s) != 0:
        s = MINUS + s[1:]
    elif s.startswith('-'):
        s = s[1:]
    return s


def ci(e, d=1):
    return f"{f(e['est'], d)} [{f(e['lo'], d)}, {f(e['hi'], d)}]"


def ci3(est, lo, hi, d=1):
    return f"{f(est, d)} [{f(lo, d)}, {f(hi, d)}]"


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


PAGEBREAK = '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'


def styled(style, text):
    return f'\n::: {{custom-style="{style}"}}\n{text}\n:::\n'


def pipe_table(header, rows, align=None):
    align = align or ['l'] + ['c'] * (len(header) - 1)
    sep = {'l': ':---', 'c': ':---:', 'r': '---:'}
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(sep[a] for a in align) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(out)


def _borders(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn('w:tcBorders'))
    if b is None:
        b = OxmlElement('w:tcBorders'); tcPr.append(b)
    for edge, val in kw.items():
        el = b.find(qn('w:' + edge))
        if el is None:
            el = OxmlElement('w:' + edge); b.append(el)
        el.set(qn('w:val'), val); el.set(qn('w:sz'), '8'); el.set(qn('w:space'), '0'); el.set(qn('w:color'), '000000')


def postprocess(path_in, path_out, table_pt=9):
    d = docx.Document(path_in)
    for t in d.tables:
        t.autofit = True
        rows = t.rows
        for ri, r in enumerate(rows):
            for cell in r.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.first_line_indent = Inches(0)
                    for run in p.runs:
                        run.font.size = Pt(table_pt)
                        run.font.name = 'Times New Roman'
                if ri == 0:
                    _borders(cell, top='single', bottom='single')
                if ri == len(rows) - 1:
                    _borders(cell, bottom='single')
    d.save(path_out)


def pandoc(md, ref, out):
    cmd = ['pandoc', md, '-f', 'markdown+tex_math_dollars+raw_attribute+fenced_divs+pipe_tables+smart', '-t', 'docx',
           '--reference-doc', ref, '-o', out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stderr


def count_words(text):
    t = re.sub(r'\$\$.*?\$\$', ' ', text, flags=re.S)
    t = re.sub(r'\$[^$]*\$', ' x ', t)
    t = re.sub(r'[#*_`|>:-]{1,}', ' ', t)
    return len(re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'’.,%±−-]*", t))
