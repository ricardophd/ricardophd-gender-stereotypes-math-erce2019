# -*- coding: utf-8 -*-
"""Cover letter (docx) for Investigations in Mathematics Learning."""
import sys, json
import docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

REPO = 'https://github.com/ricardophd/ricardophd-gender-stereotypes-math-erce2019'
out = sys.argv[1]
d = docx.Document()
s = d.sections[0]
s.page_width, s.page_height = Inches(8.5), Inches(11)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
st = d.styles['Normal']
st.font.name = 'Times New Roman'; st.font.size = Pt(12)
st.paragraph_format.space_after = Pt(8)
st.paragraph_format.line_spacing = 1.15


def P(t, bold=False, align=None):
    p = d.add_paragraph()
    r = p.add_run(t); r.bold = bold
    if align:
        p.alignment = align
    return p


P('Ricardo León Gómez Yepes\nDepartment of Education Policy and Research, College of Education\nUniversidad de Antioquia, Medellín, Colombia\nrleon.gomez@udea.edu.co')
P('December 2026')
P('The Editor\nInvestigations in Mathematics Learning')
P('Dear Editor,')
P('Please consider the enclosed original article, "When families say girls learn mathematics more easily, it is boys who fall behind: Beliefs and the primary-school mathematics gap in Latin America," for publication in Investigations in Mathematics Learning.')
P('Girls and boys differ little on average in primary-school mathematics, yet the size and direction of the difference change across countries, and the gender beliefs of adults are a frequently proposed explanation. The study uses the 2019 Regional Comparative and Explanatory Study (ERCE), which covers about 80,000 students in each of grades 3 and 6 in 16 Latin American countries, a region that is rarely represented in the literature on this question. Bayesian two-level models with school weights, plausible values and multiple imputation of missing covariates estimate whether the gap within a school differs with what families believe about who learns mathematics more easily, whether the beliefs of teachers are also associated with it, and how much of the association overlaps with the way families judge their own child.')
P('The manuscript is original and is not under consideration elsewhere. In the interest of full disclosure, the author has prepared a companion manuscript that applies the same design, models and software to reading achievement in the same ERCE 2019 data (Gómez Yepes, 2026, cited in the text as an unpublished manuscript that is being prepared for another journal). The two papers address different outcomes and different research questions, and their results and interpretations are not interchangeable. The description of the statistical methods is necessarily similar, and I have kept it concise so that readers can consult the analysis code, which is public. Text overlap that a similarity check may report is confined to the description of the method and the ERCE sampling design.')
P(f'The manuscript follows the journal instructions: American spelling, APA 7 style, double spacing, an unstructured abstract, and a separate list of declarations. The analysis code and aggregate results are available at {REPO}, and the ERCE 2019 data are public through UNESCO-LLECE. The data are a secondary analysis of anonymized records, and no new ethics review was required. A generative AI assistant was used for code, drafting and formatting, as the declaration in the manuscript describes.')
P('I understand that at least one author must join the Research Council on Mathematics Learning after acceptance, and I am prepared to do so. I declare no conflicts of interest.')
P('Sincerely,')
P('Ricardo León Gómez Yepes')
d.save(out)
print('saved', out)
