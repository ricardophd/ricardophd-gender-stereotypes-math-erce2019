# -*- coding: utf-8 -*-
"""Builds manuscript.md and manuscript.docx for Investigations in Mathematics Learning.
Usage: python build_manuscript.py <results_math.json> <figures folder> <out folder>"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refs
from refs import c, n
from build_tools import *
import text_static as TS
import text_results as TR

RES, FIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
R = json.load(open(RES))
D, M = R['descriptives'], R['models']
REPO = 'https://github.com/ricardophd/ricardophd-gender-stereotypes-math-erce2019'

# ---------------------------------------------------------------- tables
NAMES = [
    ('girl', 'Girl'),
    ('fam_girls', 'Family: girls easier'),
    ('fam_boys', 'Family: boys easier'),
    ('girl:fam_girls', 'Girl × girls easier'),
    ('girl:fam_boys', 'Girl × boys easier'),
    ('ses', 'Student ISECF'),
    ('ease', 'Child’s ease (per point)'),
    ('girl:ease', 'Girl × child’s ease'),
    ('school_girl', 'School share of girls'),
    ('school_ses', 'School mean ISECF'),
    ('school_fam_girls', 'School share: girls easier'),
    ('school_fam_boys', 'School share: boys easier'),
    ('school_ease', 'School mean child’s ease'),
]


def coef_lookup(G, m):
    return {t['name']: t for t in G[m]['coef']}


def table1():
    d3, d6 = D['3'], D['6']
    def two(a, b, k=1):
        return f'{pct(a, k)} / {pct(b, k)}'
    rows = [
        ['Families: boys / no difference / girls (%)', f"{pct(d3['share_boys'])} / {pct(d3['share_none'])} / {pct(d3['share_girls'])}", f"{pct(d6['share_boys'])} / {pct(d6['share_none'])} / {pct(d6['share_girls'])}"],
        ['"Girls easier": parents of girls / boys (%)', two(d3['girls_parent_girls'], d3['boys_parent_girls']), two(d6['girls_parent_girls'], d6['boys_parent_girls'])],
        ['"Boys easier": parents of girls / boys (%)', two(d3['girls_parent_boys'], d3['boys_parent_boys']), two(d6['girls_parent_boys'], d6['boys_parent_boys'])],
        ['Teachers: girls / boys easier (school share, %)', two(d3['teacher_girls'], d3['teacher_boys']), two(d6['teacher_girls'], d6['teacher_boys'])],
        ['Mathematics, girls / boys', f"{d3['math_girls']:.0f} / {d3['math_boys']:.0f}", f"{d6['math_girls']:.0f} / {d6['math_boys']:.0f}"],
        ['Mathematics, family response observed / missing', f"{d3['math_observed_fam']:.0f} / {d3['math_missing_fam']:.0f}", f"{d6['math_observed_fam']:.0f} / {d6['math_missing_fam']:.0f}"],
        ['Missing: family belief (%)', pct(d3['miss_fam']), pct(d6['miss_fam'])],
        ['Missing: child rating (%)', pct(d3['miss_ease']), pct(d6['miss_ease'])],
        ['Missing: ISECF (%)', pct(d3['miss_ses']), pct(d6['miss_ses'])],
        ['Missing: teacher belief (%)', pct(d3['miss_teacher']), pct(d6['miss_teacher'])],
        ['Listwise loss, M1 / M2 / M3 / M4 (%)',
         ' / '.join(pct(d3[f'listwise_M{k}']) for k in (1, 2, 3, 4)), ' / '.join(pct(d6[f'listwise_M{k}']) for k in (1, 2, 3, 4))],
    ]
    return pipe_table(['Statistic', 'Grade 3', 'Grade 6'], rows)


def table2():
    cols = [('3', 'M2'), ('3', 'M4'), ('6', 'M2'), ('6', 'M4')]
    L = {k: coef_lookup(M[g], m) for k, (g, m) in zip(range(4), cols)}
    rows = []
    for key, lab in NAMES:
        r = [lab]
        for i in range(4):
            t = L[i].get(key)
            r.append(ci(t) if t else '')
        rows.append(r)
    def tv(i, k, nm):
        G = M[cols[i][0]][cols[i][1]]
        v = G[k]
        return ci3(*v) if isinstance(v, list) else f(v, 2)
    r = ['Residual SD σ'] + [f(M[g][m]['sigma']) for g, m in cols]; rows.append(r)
    rows.append(['School intercept SD τ₀'] + [ci3(*M[g][m]['tau0']) for g, m in cols])
    rows.append(['School gap SD τ₁'] + [ci3(*M[g][m]['tau1']) for g, m in cols])
    rows.append(['Correlation ρ'] + [f(M[g][m]['rho'], 2) for g, m in cols])
    rows.append(['Students'] + [f"{M[g][m]['n']:,}" for g, m in cols])
    rows.append(['Schools'] + [f"{M[g][m]['J']:,}" for g, m in cols])
    return pipe_table(['Term', 'G3, M2', 'G3, M4', 'G6, M2', 'G6, M4'], rows)


def table3():
    cols = [('3', 'M2'), ('3', 'M4'), ('6', 'M2'), ('6', 'M4')]
    rows = []
    for k, lab in [('none', 'No difference'), ('girls', 'Girls easier'), ('boys', 'Boys easier')]:
        rows.append([lab] + [ci(M[g][m]['gaps'][k]) for g, m in cols])
    return pipe_table(['Family belief', 'G3, M2', 'G3, M4', 'G6, M2', 'G6, M4'], rows)


def build():
    body_parts = []
    A = TR.abstract(R)
    intro = TS.intro()
    method = TS.method(D).replace('### ', '## ')
    results = TR.results(R)
    discussion = TR.discussion(R)

    main = '\n\n'.join([intro, '# Method\n\n' + method, '# Results\n\n' + results, '# Discussion\n\n' + discussion])
    words = count_words(main)
    abs_words = count_words(A)

    title = TS.TITLE
    tp = []
    tp.append(styled('Title', title))
    tp.append(styled('Author', f'Running title: {TS.RUNNING}'))
    tp.append(styled('Author', 'Ricardo León Gómez Yepes'))
    tp.append(styled('Author', 'Department of Education Policy and Research, College of Education, Universidad de Antioquia, Medellín, Colombia'))
    tp.append(styled('Author', 'ORCID: 0000-0002-2528-544X'))
    tp.append(styled('Abstract', '**Corresponding author:** Ricardo León Gómez Yepes, Calle 67 # 53-108, Bloque 9, Medellín, Colombia. Email: rleon.gomez@udea.edu.co'))
    tp.append(styled('Abstract', f'**Word count:** {words:,} words in the main text (Introduction to Discussion) and {abs_words} in the abstract.'))
    tp.append(styled('Abstract', '**Article type:** Original article'))
    tp.append(PAGEBREAK)

    ab = [styled('Abstract Title', 'Abstract'), styled('Abstract', A), styled('Abstract', f'*Keywords:* {TS.KEYWORDS}'), PAGEBREAK]

    decl = f"""
# Acknowledgments

None.

# Declaration of Interest Statement

The author reports there are no competing interests to declare.

# Funding

This research received no specific grant from any funding agency. The Universidad de Antioquia provided access to institutional resources.

# Declaration of Generative AI Use

A generative AI assistant (Claude, Anthropic) was used to write and run data-processing and model-fitting code, to draft the manuscript text and to format references and files. The author specified the research questions, the design and the models, reviewed and revised the text, code and results, and takes full responsibility for the content.

# Data Availability Statement

The data that support the findings of this study are openly available from UNESCO-LLECE as the ERCE 2019 databases {c('llecedata')}. They are not redistributed by the author. The code that builds the analysis files, fits the models and produces the result tables, together with aggregate results, is openly available at {REPO}.
""".strip()

    bib = refs.bibliography()
    reflist = '# References\n\n' + '\n\n'.join(styled('Bibliography', b).strip() for b in bib)

    tabs = []
    T = [('Table 1', 'Descriptive Statistics and Missing Data', table1(),
          'Descriptive statistics are weighted, with countries counting equally, and missing-data percentages are unweighted. M3 in grade 6 covers 15 countries.'),
         ('Table 2', 'Coefficients (Score Points) and Standard Deviations, With 95% Intervals', table2(),
          'Student-level rows are within-school associations, and rows beginning "School" are between-school associations. "Girl" is the gap (girls minus boys) where families see no difference, averaged over countries. Intercepts and country effects are omitted. Intervals for τ₀ and τ₁ are posterior intervals. G3 = grade 3; G6 = grade 6.'),
         ('Table 3', 'Adjusted Within-School Gap (Girls Minus Boys) by Family Belief, With 95% Intervals', table3(),
          'M4 gaps are evaluated at the scale midpoint of the child rating. Negative values indicate higher scores for boys.')]
    for lab, cap, tab, note in T:
        tabs.append(styled('Table Caption', f'**{lab}**\n\n*{cap}*') + '\n' + tab + '\n\n' + styled('Compact', f'*Note.* {note}') + PAGEBREAK)

    figs = []
    for i, fn in enumerate(['Figure1_sampling_process.png', 'Figure2_outcome_model_diagram.png', 'Figure3_imputation_diagram.png', 'Figure4_country_gaps.png'], 1):
        figs.append(styled('Figure', f'**Figure {i}**') + f'\n![]({os.path.join(FIG, fn)}){{width=6.3in}}\n' + PAGEBREAK)
    caps = '# Figure Captions\n\n' + '\n\n'.join(styled('Image Caption', t).strip() for t in TR.captions())

    md = '\n'.join(tp + ab + [main.replace('# Method', '# Method', 1)])
    # APA: title repeated above introduction
    md = md.replace(main, styled('Title', title) + '\n' + main)
    md += '\n\n' + decl + PAGEBREAK + reflist + PAGEBREAK + ''.join(tabs) + ''.join(figs) + caps
    open(os.path.join(OUT, 'manuscript.md'), 'w', encoding='utf-8').write(md)
    pandoc(os.path.join(OUT, 'manuscript.md'), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference.docx'),
           os.path.join(OUT, '_raw.docx'))
    postprocess(os.path.join(OUT, '_raw.docx'), os.path.join(OUT, 'Gender_beliefs_math_gap_ERCE2019_manuscript.docx'))
    os.remove(os.path.join(OUT, '_raw.docx'))
    print('words main', words, 'abstract', abs_words, 'unused refs', refs.unused())


if __name__ == '__main__':
    build()
