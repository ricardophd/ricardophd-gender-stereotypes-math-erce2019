"""Creates reference.docx (APA 7 styles for pandoc): Times New Roman 12 pt, double-spaced, 1-inch margins, US Letter."""
import sys
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn

src, dst = sys.argv[1], sys.argv[2]
d = docx.Document(src)
for s in d.sections:
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)


def style(name, size=12, bold=False, italic=False, align=None, spacing=2.0, first=None, left=None, after=0, before=0, keep=False, hanging=None):
    st = next(x for x in d.styles if x.name == name)
    f = st.font
    f.name = 'Times New Roman'; f.size = Pt(size); f.bold = bold; f.italic = italic
    f.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = rpr.makeelement(qn('w:rFonts'), {}); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rf.set(qn(a), 'Times New Roman')
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    pf = st.paragraph_format
    pf.line_spacing = spacing
    pf.space_after = Pt(after); pf.space_before = Pt(before)
    if align is not None:
        pf.alignment = align
    if first is not None:
        pf.first_line_indent = Inches(first)
    if left is not None:
        pf.left_indent = Inches(left)
    if hanging is not None:
        pf.left_indent = Inches(hanging); pf.first_line_indent = Inches(-hanging)
    pf.keep_with_next = keep
    pf.widow_control = True


L, C = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER
style('Normal', align=L, first=0.5)
style('Body Text', align=L, first=0.5)
style('First Paragraph', align=L, first=0.5)
style('Compact', size=10, spacing=1.0, first=0, align=L)
style('Title', bold=True, align=C, first=0, keep=True)
style('Subtitle', bold=True, align=C, first=0)
style('Author', align=C, first=0)
style('Date', align=C, first=0)
style('Abstract Title', bold=True, align=C, first=0, keep=True)
style('Abstract', align=L, first=0)
style('Bibliography', spacing=1.0, first=0, hanging=0.5, after=6, align=L)
style('Heading 1', bold=True, align=C, first=0, keep=True)
style('Heading 2', bold=True, align=L, first=0, keep=True)
style('Heading 3', bold=True, italic=True, align=L, first=0, keep=True)
style('Heading 4', bold=True, align=L, first=0.5, keep=True)
style('Block Text', align=L, first=0, left=0.5)
style('Table Caption', size=12, spacing=1.0, first=0, align=L, after=6, keep=True)
style('Image Caption', size=12, spacing=1.0, first=0, align=L, after=6)
style('Captioned Figure', spacing=1.0, first=0, align=C)
style('Figure', spacing=1.0, first=0, align=C)
style('Footnote Text', size=10, spacing=1.0, first=0)
d.save(dst)
print('saved', dst)
