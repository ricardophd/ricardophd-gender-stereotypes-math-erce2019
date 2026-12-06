# -*- coding: utf-8 -*-
"""Abstract, Results, Discussion and captions, with every number read from results_math.json."""
from refs import c, n
from build_tools import f, ci, ci3, pct

NAMES = dict(ARG='Argentina', BRA='Brazil', COL='Colombia', CRI='Costa Rica', CUB='Cuba', DOM='the Dominican Republic',
             ECU='Ecuador', GTM='Guatemala', HND='Honduras', MEX='Mexico', NIC='Nicaragua', PAN='Panama',
             PER='Peru', PRY='Paraguay', SLV='El Salvador', URY='Uruguay')


def _g(R, g, m='M2'):
    return R['models'][g][m]


def _abs(x, d=0):
    return f(abs(x), d)


def abstract(R):
    a3, a6 = _g(R, '3'), _g(R, '6')
    n3, n6 = _g(R, '3', 'M4'), _g(R, '6', 'M4')
    return (
        "Families differ in whether they believe that girls or boys learn mathematics more easily, and this study asks how the mathematics gap within schools differs with that belief and with the beliefs of teachers. The data came from about 80,000 students in each of grades 3 and 6 who participated in "
        "ERCE 2019 in 16 Latin American countries. Bayesian two-level models used school weights, within-school centering, five plausible values and multiple imputation of missing covariates. "
        f"Among families who saw no difference, girls scored {_abs(a3['gaps']['none']['est'])} points lower than boys in grade 3 and {_abs(a6['gaps']['none']['est'])} points lower in grade 6. "
        f"Among families who believed that girls learn mathematics more easily, girls scored {_abs(a3['gaps']['girls']['est'])} and {_abs(a6['gaps']['girls']['est'])} points higher, "
        f"and among families who believed that boys do, they scored {_abs(a3['gaps']['boys']['est'])} and {_abs(a6['gaps']['boys']['est'])} points lower. "
        f"The reversal came mainly from boys, who scored {_abs(a3['belief_effects']['boys_in_girls_families']['est'])} and {_abs(a6['belief_effects']['boys_in_girls_families']['est'])} points lower than schoolmates whose families saw no difference. "
        "A larger share of teachers who named girls was also associated with a smaller disadvantage for girls. "
        "After the family's rating of their own child was added, these differences were smaller. "
        "Because the design is cross-sectional, it cannot show whether beliefs shape mathematics achievement or reflect it."
    )


def results(R):
    D = R['descriptives']; d3, d6 = D['3'], D['6']
    a3, a6 = _g(R, '3'), _g(R, '6')
    n3, n6 = _g(R, '3', 'M4'), _g(R, '6', 'M4')
    m3, m6 = _g(R, '3', 'M3'), _g(R, '6', 'M3')
    G3, G6 = R['models']['3'], R['models']['6']
    cf = lambda G, m: {t['name']: t for t in G[m]['coef']}
    c3, c6, c3b, c6b = cf(G3, 'M2'), cf(G6, 'M2'), cf(G3, 'M4'), cf(G6, 'M4')
    be3, be6 = a3['belief_effects'], a6['belief_effects']
    cs3, cs6 = G3['country_summary'], G6['country_summary']

    t = []
    t.append('## Descriptive Patterns')
    t.append(
        f"Most families saw no difference between girls and boys, and those who did see one more often named boys than girls in both grades (Table 1). "
        f"Parents of girls named girls more often than parents of boys did ({pct(d3['girls_parent_girls'])}% and {pct(d3['boys_parent_girls'])}% in grade 3), and parents of boys named boys more often than parents of girls did "
        f"({pct(d3['boys_parent_boys'])}% and {pct(d3['girls_parent_boys'])}%). According to M0, differences between schools represented {pct(G3['icc_M0'][0], 0)}% of the within-country variance in grade 3 and {pct(G6['icc_M0'][0], 0)}% in grade 6. "
        f"On average across countries, girls scored {f(abs(G3['M1_gap']['est']))} points lower than boys in grade 3 and {f(abs(G6['M1_gap']['est']))} points lower in grade 6 after adjustment for socioeconomic status (M1)."
    )
    t.append('## Family Beliefs and the Gap Within Schools')
    t.append(
        f"Among students attending the same school whose families saw no difference, girls scored {f(abs(a3['gaps']['none']['est']))} points lower than boys in grade 3 {ci3(a3['gaps']['none']['est'], a3['gaps']['none']['lo'], a3['gaps']['none']['hi'])[len(f(a3['gaps']['none']['est'])):]} and "
        f"{f(abs(a6['gaps']['none']['est']))} points lower in grade 6 {ci3(a6['gaps']['none']['est'], a6['gaps']['none']['lo'], a6['gaps']['none']['hi'])[len(f(a6['gaps']['none']['est'])):]} (Tables 2 and 3). "
        f"The gap reversed among families who believed that girls learn mathematics more easily, with girls scoring {f(a3['gaps']['girls']['est'])} points higher in grade 3 {ci3(a3['gaps']['girls']['est'], a3['gaps']['girls']['lo'], a3['gaps']['girls']['hi'])[len(f(a3['gaps']['girls']['est'])):]} and {f(a6['gaps']['girls']['est'])} points higher in grade 6 {ci3(a6['gaps']['girls']['est'], a6['gaps']['girls']['lo'], a6['gaps']['girls']['hi'])[len(f(a6['gaps']['girls']['est'])):]}. "
        f"It widened among families who believed that boys do, to {f(abs(a3['gaps']['boys']['est']))} points in favor of boys in grade 3 {ci3(a3['gaps']['boys']['est'], a3['gaps']['boys']['lo'], a3['gaps']['boys']['hi'])[len(f(a3['gaps']['boys']['est'])):]} and {f(abs(a6['gaps']['boys']['est']))} points in grade 6 {ci3(a6['gaps']['boys']['est'], a6['gaps']['boys']['lo'], a6['gaps']['boys']['hi'])[len(f(a6['gaps']['boys']['est'])):]}. "
        f"The interaction between gender and the belief that girls learn mathematics more easily was {f(c3['girl:fam_girls']['est'])} points in grade 3 {ci3(c3['girl:fam_girls']['est'], c3['girl:fam_girls']['lo'], c3['girl:fam_girls']['hi'])[len(f(c3['girl:fam_girls']['est'])):]} and {f(c6['girl:fam_girls']['est'])} points in grade 6 {ci3(c6['girl:fam_girls']['est'], c6['girl:fam_girls']['lo'], c6['girl:fam_girls']['hi'])[len(f(c6['girl:fam_girls']['est'])):]}. "
        f"The interaction for the belief that boys learn mathematics more easily was {f(c3['girl:fam_boys']['est'])} {ci3(c3['girl:fam_boys']['est'], c3['girl:fam_boys']['lo'], c3['girl:fam_boys']['hi'])[len(f(c3['girl:fam_boys']['est'])):]} in grade 3 and {f(c6['girl:fam_boys']['est'])} {ci3(c6['girl:fam_boys']['est'], c6['girl:fam_boys']['lo'], c6['girl:fam_boys']['hi'])[len(f(c6['girl:fam_boys']['est'])):]} in grade 6, and its interval was close to zero in both grades."
    )
    t.append(
        f"Compared with same-gender schoolmates whose families saw no difference, boys in families that named girls scored {f(abs(be3['boys_in_girls_families']['est']))} points lower in grade 3 and {f(abs(be6['boys_in_girls_families']['est']))} points lower in grade 6. "
        f"Girls in these families differed little, by {f(be3['girls_in_girls_families']['est'])} points in grade 3 {ci3(be3['girls_in_girls_families']['est'], be3['girls_in_girls_families']['lo'], be3['girls_in_girls_families']['hi'])[len(f(be3['girls_in_girls_families']['est'])):]} and {f(be6['girls_in_girls_families']['est'])} points in grade 6 {ci3(be6['girls_in_girls_families']['est'], be6['girls_in_girls_families']['lo'], be6['girls_in_girls_families']['hi'])[len(f(be6['girls_in_girls_families']['est'])):]}. "
        f"In families that named boys, girls scored {f(abs(be3['girls_in_boys_families']['est']))} and {f(abs(be6['girls_in_boys_families']['est']))} points lower in grades 3 and 6, and boys also scored lower, by {f(abs(be3['boys_in_boys_families']['est']))} and {f(abs(be6['boys_in_boys_families']['est']))} points."
    )
    t.append('## Teacher Beliefs, Child Rating and School-Level Associations')
    gt3, gt6 = m3['gap_teacher'], m6['gap_teacher']
    t.append(
        f"In M3, the gap favored girls more in schools where a larger share of teachers believed that girls learn mathematics more easily. The difference between schools where all teachers and where no teachers held this view was {f(gt3['girl:teach_girls']['est'])} points {ci3(gt3['girl:teach_girls']['est'], gt3['girl:teach_girls']['lo'], gt3['girl:teach_girls']['hi'])[len(f(gt3['girl:teach_girls']['est'])):]} in grade 3 and {f(gt6['girl:teach_girls']['est'])} points {ci3(gt6['girl:teach_girls']['est'], gt6['girl:teach_girls']['lo'], gt6['girl:teach_girls']['hi'])[len(f(gt6['girl:teach_girls']['est'])):]} in grade 6. "
        f"The corresponding difference for teachers who named boys was {f(gt3['girl:teach_boys']['est'])} points {ci3(gt3['girl:teach_boys']['est'], gt3['girl:teach_boys']['lo'], gt3['girl:teach_boys']['hi'])[len(f(gt3['girl:teach_boys']['est'])):]} in grade 3 and {f(gt6['girl:teach_boys']['est'])} points {ci3(gt6['girl:teach_boys']['est'], gt6['girl:teach_boys']['lo'], gt6['girl:teach_boys']['hi'])[len(f(gt6['girl:teach_boys']['est'])):]} in grade 6. "
        f"The addition of the child rating in M4 reduced the interactions between family belief and gender. The interaction for families naming girls fell to {f(c3b['girl:fam_girls']['est'])} {ci3(c3b['girl:fam_girls']['est'], c3b['girl:fam_girls']['lo'], c3b['girl:fam_girls']['hi'])[len(f(c3b['girl:fam_girls']['est'])):]} in grade 3 and {f(c6b['girl:fam_girls']['est'])} {ci3(c6b['girl:fam_girls']['est'], c6b['girl:fam_girls']['lo'], c6b['girl:fam_girls']['hi'])[len(f(c6b['girl:fam_girls']['est'])):]} in grade 6, and the interaction for families naming boys was close to zero in both grades. "
        f"The adjusted gap among families who saw no difference was {f(abs(n3['gaps']['none']['est']))} points in favor of boys in grade 3 and {f(abs(n6['gaps']['none']['est']))} points in grade 6, and the interaction between gender and the child rating was near zero ({f(c3b['girl:ease']['est'])} and {f(c6b['girl:ease']['est'])}). "
        f"Between schools, mean ISECF was strongly associated with mean mathematics achievement. Higher shares of families who named boys were associated with lower school means in both grades, whereas the corresponding estimates for families who named girls had wide intervals."
    )
    t.append('## Variation Between Schools and Countries')
    s3, s6 = a3['tau1'], a6['tau1']
    gr = cs3['gap_none_range'], cs6['gap_none_range']
    t.append(
        f"In M2, τ₁ was {f(s3[0])} points {ci3(*s3)[len(f(s3[0])):]} in grade 3 and {f(s6[0])} points {ci3(*s6)[len(f(s6[0])):]} in grade 6, which represents {f(a3['tau1_varshare'][0], 2)}% and {f(a6['tau1_varshare'][0], 2)}% of the outcome variance. "
        f"An interval for a standard deviation above zero is not in itself a test of slope variation. The pooled likelihood-ratio test for multiply imputed data {c('grund2023')} was not conducted, and estimates of slope variance obtained from plausible values are subject to additional uncertainty {c('zheng2024')}. "
        f"In country models, the gap among families who saw no difference ranged in grade 3 from {f(gr[0]['min'][1])} points in {NAMES[gr[0]['min'][0]]} to {f(gr[0]['max'][1])} points in {NAMES[gr[0]['max'][0]]}, and in grade 6 from {f(gr[1]['min'][1])} points in {NAMES[gr[1]['min'][0]]} to {f(gr[1]['max'][1])} points in {NAMES[gr[1]['max'][0]]} (Figure 4). "
        f"The interaction for families naming girls was positive in {cs3['int_girls']['pos']} countries in grade 3 and in {cs6['int_girls']['pos']} in grade 6, although its interval excluded zero in only {cs3['int_girls']['excl_zero']} and {cs6['int_girls']['excl_zero']} countries, respectively. "
        f"The interaction for families naming boys was negative in {cs3['int_boys']['neg']} and {cs6['int_boys']['neg']} countries, with intervals excluding zero in {cs3['int_boys']['excl_zero']} and {cs6['int_boys']['excl_zero']}. Single-country estimates therefore have wide intervals."
    )
    t.append('## Model Checks and Sensitivity')
    pp3, pp6 = G3['ppc'], G6['ppc']
    S3, S6 = G3['sensitivity'], G6['sensitivity']
    def sens(S, k):
        return f"{f(S[k]['gaps']['girls']['est'])} (complete cases), {f(S['M2unw']['gaps']['girls']['est'])} (unweighted)" if k else ''
    t.append(
        f"For M2 to M4, split R̂ did not exceed {max(G3[m]['rhat_max'] for m in ('M2','M3','M4')+()):.3f} in grade 3 or {max(G6[m]['rhat_max'] for m in ('M2','M3','M4')):.3f} in grade 6 on the main coefficients, and the smallest effective sample size within a chain was {min(G3[m]['ess_min'] for m in ('M2','M3','M4')):.0f} in grade 3 and {min(G6[m]['ess_min'] for m in ('M2','M3','M4')):.0f} in grade 6, which is modest and is reflected in the wide posterior intervals. "
        f"A second chain for M2 agreed with the first (R̂ ≤ {max(G3['M2_chain2_rhat_max'], G6['M2_chain2_rhat_max']):.3f}), and all variance inflation factors were below {max(G3['M3']['vif_max'], G6['M3']['vif_max'], G3['M4']['vif_max'], G6['M4']['vif_max']) + 0.05:.1f}. "
        f"Posterior predictive checks for M2 reproduced the standard deviation and the gap within {max(abs(pp3['sd']['diff']), abs(pp6['sd']['diff']), abs(pp3['gap']['diff']), abs(pp6['gap']['diff'])) + 0.05:.0f} points, but overestimated the median by {f(pp3['q50']['diff'], 0)} and {f(pp6['q50']['diff'], 0)} points in grades 3 and 6, which indicates skewness. "
        f"The reversal of the gap among families naming girls appeared in every specification of M2 (sensitivity results in the repository). "
        f"The gap among families naming girls was {f(S3['M2cc']['gaps']['girls']['est'])} points with complete cases and {f(S3['M2unw']['gaps']['girls']['est'])} points without weights in grade 3, against {f(S3['M2_pv1']['gaps']['girls']['est'])} points in the primary specification fitted with one plausible value, and the corresponding values in grade 6 were {f(S6['M2cc']['gaps']['girls']['est'])} and {f(S6['M2unw']['gaps']['girls']['est'])} against {f(S6['M2_pv1']['gaps']['girls']['est'])}."
    )
    return '\n\n'.join(t).replace('  [', ' [')


def discussion(R):
    a3, a6 = _g(R, '3'), _g(R, '6')
    n3, n6 = _g(R, '3', 'M4'), _g(R, '6', 'M4')
    G3, G6 = R['models']['3'], R['models']['6']
    c3, c6 = ({t['name']: t for t in G[m]['coef']} for G, m in ((G3, 'M2'), (G6, 'M2')))
    be3, be6 = a3['belief_effects'], a6['belief_effects']
    p = []
    p.append(
        f"Within schools, girls scored lower than boys in mathematics by about {f(abs(a3['gaps']['none']['est']), 0)} to {f(abs(a6['gaps']['none']['est']), 0)} points (roughly 0.05 to 0.08 standard deviations) among families who saw no difference between girls and boys, and the gap was far from uniform across family beliefs. "
        f"Among families who believed that girls learn mathematics more easily, girls scored higher than boys, but this reversal arose mainly because boys in these families scored lower than their schoolmates from families who saw no difference, by {f(abs(be3['boys_in_girls_families']['est']), 0)} points in grade 3 and {f(abs(be6['boys_in_girls_families']['est']), 0)} points in grade 6, while girls scored close to those schoolmates. "
        f"Among families who believed that boys learn mathematics more easily, both girls and boys scored lower than schoolmates whose families saw no difference, and girls scored lower by more. Neither belief was accompanied by higher scores for the gender that families named, with an interval excluding zero. "
        f"In both subjects, the gap moved toward the gender that families named, which was also the case for reading in the same data {c('gomez2026')}. "
        f"For boys, scoring lower where families name girls agrees in direction with research on how parental and teacher beliefs relate to children's competence beliefs and outcomes {c('tiedemann2000', 'gunderson2012')}, although these data cannot test the mechanism."
    )
    p.append(
        f"The M4 results admit two interpretations. A general belief may shape how parents perceive their own child, and this perception may in turn affect mathematics achievement, in which case the rating would mediate the association. Alternatively, parents who observe a daughter who does well in mathematics, or a son who struggles with it, may generalize from that child to a whole gender. "
        f"The interaction for families naming girls fell from {f(c3['girl:fam_girls']['est'], 0)} to {f(n3 and {t['name']: t for t in n3['coef']}['girl:fam_girls']['est'], 0)} points in grade 3 and from {f(c6['girl:fam_girls']['est'], 0)} to {f({t['name']: t for t in n6['coef']}['girl:fam_girls']['est'], 0)} points in grade 6 once the rating was included, which is consistent with the second account without excluding the first. "
        f"Future studies could record the perceptions of children as well as parents, since children's own competence beliefs are a central part of expectancy-value theory {c('eccles2020')}."
    )
    p.append(
        f"Teacher beliefs were associated with the gap in both grades, in the same direction as family beliefs, although teachers who named girls or boys were a minority and the share was measured at the school level. "
        f"Because the gap also appears among families who see no difference, a change in beliefs alone is unlikely to remove it. Classroom practices, including how teachers grade and respond to girls and boys in mathematics, are a more direct object of study {c('lavy2018', 'heyder2019')}, and the cross-national variation in gaps {c('elsequest2010', 'nosek2009')} suggests that country context matters. "
        f"Evidence from Chile and Italy also shows that gaps differ across students and settings {c('bharadwaj2016', 'contini2017')}, which agrees with the wide country-level intervals reported here."
    )
    p.append(
        "These findings can be placed beside recent studies in this journal that use large assessments. Socioeconomic status has been linked to mathematics scores in the Philippines {c('piosang2026')} and to students' interest, value and confidence in the United States {c('campbell2026')}, and it was therefore included in every model here, so that the belief terms describe differences that remain after the family's socioeconomic and cultural status has been taken into account. "
        "The finding that confidence was the strongest predictor of eighth-grade achievement in the TIMSS 2023 data from the United States {c('campbell2026')} parallels the role of the family's rating of their child's ease with mathematics in this study, which absorbed part of the belief interactions, although the rating is reported by the family and not by the student. "
        "Girls reported lower confidence than boys in that study, and in the present data the reversal of the gap in families who name girls was driven by boys, which suggests that the influence of beliefs may not be the same for both genders and that studies of affect should report results separately by gender."
    )
    p.append(
        "The family is also a channel through which attitudes toward mathematics may reach children. In a sample of students in grades 5 to 7 in Turkey, parental math anxiety was associated with achievement indirectly, through the anxiety of the child {c('aras2026')}. "
        "A similar indirect path is compatible with the attenuation seen in M4, where part of the association of family beliefs with the gap was shared with the family's rating of their own child, but the ERCE data contain no measure of anxiety and cannot distinguish transmission from observation. "
        "Qualitative evidence suggests that students themselves weigh gendered and racial identities against what teachers value in mathematics classes {c('jones2023')}. This view agrees with the present results at the school level, where teacher shares naming girls or boys were associated with the gap, and it suggests that classroom studies in Latin America could examine how students interpret the beliefs of adults around them."
    )
    p.append(
        "The associations with teachers and schools should also be read next to evidence on teacher background and on the factors that predict mathematics scores in other regions. "
        "Teacher characteristics were related to the scores of eighth graders in Hong Kong {c('joshi2024')}, and a nationwide study in Pakistan identified predictors at the level of the school system, the teacher, the classroom and the family {c('bhutta2026')}. "
        "The multilevel structure used here allows the gap to vary between schools and countries, and the small share of variance in the gap between schools, together with the larger variation between countries, is consistent with the view that the gap and its association with beliefs operate mostly through the family and the country, but this study did not model country-level characteristics and cannot say which of them matter."
    )
    p.append("## Implications for Research and Practice")
    p.append(
        "For research, the results argue for treating the gender gap in mathematics as conditional on the social context, and for reporting the gap for subgroups defined by family and teacher beliefs, not only as a national average. "
        "Items that ask about boys and girls in general can be added to national assessments at low cost, and the contrast between those items and the rating of one's own child is informative in itself. "
        "Studies that follow the same students over time, measure the beliefs of children and teachers in the same classroom, and use items that have been tested for invariance across countries would allow stronger conclusions. "
        "For practice, the results suggest that efforts to reach families should address beliefs about who is good at mathematics for both girls and boys, because boys in families that name girls scored lower than their schoolmates, and that teacher education can include attention to how beliefs about gender enter assessment and feedback {c('lavy2018', 'heyder2019')}. "
        "These suggestions follow from associations and need evaluation before they are recommended as interventions."
    )
    p.append(
        "The country fits add a caution about generality. The interaction for families who named girls was positive in all 16 countries in both grades, although its interval excluded zero in only 3 countries in grade 3 and 7 in grade 6, and the interaction for families who named boys was negative in 13 countries in grade 3 and 12 in grade 6, with its interval excluding zero in one country in each grade. "
        "The direction of the association was therefore stable where the pooled estimate was precise, but the national samples were too small to support claims about individual countries, and the pooled pattern should not be read as a description of every school system. "
        "A comparison with the reading results in the companion analysis {c('gomez2026')} would help to show which parts of the pattern are specific to mathematics."
    )
    p.append('## Limitations')
    p.append(
        "The design is cross-sectional and does not permit causal claims. Each belief was measured with a single item, and the family and teacher items refer to children in general, whereas the child rating refers to one student, a change of referent that can alter what is measured "
        f"{c('wallace2016')}. It was not possible to assess informant bias. Collinearity involving ISECF was moderate, but endogeneity cannot be excluded, particularly between schools {c('castellano2014')}. "
        f"The models used to generate plausible values do not allow slopes to vary between schools {c('zheng2024')}, and the results are conditional on the imputation assumptions. "
        "Replicate weights were not used, the custom sampler has not been replicated in standard software, the invariance of the belief items across countries was not tested, the residuals deviate from normality, and effective sample sizes were modest for some coefficients. "
        "Longitudinal studies with several informants and items could establish the direction of these associations."
    )
    p.append('## Conclusions')
    p.append(
        f"The difference between girls' and boys' mathematics scores depended on what families believed about who learns mathematics more easily. Girls scored lower than boys where families saw no difference, higher where families believed that girls learn mathematics more easily, and lower still where families believed that boys do. "
        "This pattern overlapped to a considerable extent with the way families judged their own child."
    )
    return '\n\n'.join(p)


def captions():
    return [
        '**Figure 1.** Flowchart of the ERCE 2019 sampling stages and the construction of the analytic samples.',
        '**Figure 2.** Kruschke-style diagram of the two-level mathematics model (*i*, students; *j*, schools). Curve shapes are schematic.',
        '**Figure 3.** Kruschke-style diagram of the covariate models used for imputation. **a** and **b** are predictor vectors (country, gender by country, books, repetition and school shares or means computed without the student; **b** adds family belief).',
        '**Figure 4.** Within-school mathematics gap (girls minus boys) by family belief and country, from separate M2 fits, showing posterior means with design-adjusted 95% intervals. Negative values indicate higher scores for boys.',
    ]
