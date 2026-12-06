# -*- coding: utf-8 -*-
"""Result-independent text: introduction, method, ethics, AI statement, declarations (American spelling, APA 7)."""
from refs import c, n

TITLE = 'Gender beliefs about learning mathematics and the primary-school mathematics gap in 16 Latin American countries'
RUNNING = 'Gender beliefs and the mathematics gap'
KEYWORDS = 'mathematics achievement; gender gap; gender stereotypes; Bayesian multilevel modeling; Latin America; ERCE 2019'


def intro():
    return f"""
Gender differences in average mathematics scores vary across countries and grades. A meta-analysis of cross-national data found that the differences are small on average and that their size and direction change with the country {c('elsequest2010')}, and national levels of implicit gender–science stereotypes have been related to national differences in science and mathematics achievement {c('nosek2009')}. Studies of single countries have documented gaps in mathematics in primary and lower-secondary school, among them in Chile {c('bharadwaj2016')} and in Italy {c('contini2017')}. The mechanisms behind these gaps remain debated, and one candidate is the belief that mathematics is a domain in which boys are more able, which adults may transmit to children.

According to expectancy-value theory, the beliefs of significant others, such as parents and teachers, shape children's beliefs about their own competence, the value that they attach to a subject and, through these, their achievement {c('eccles2020')}. In elementary school, the gender stereotypes of parents and the beliefs of teachers predicted children's concept of their own mathematical ability {c('tiedemann2000')}. Reviews of the evidence describe how parents and teachers can convey gender-related attitudes toward mathematics to children {c('gunderson2012')}, and teachers' beliefs about mathematical aptitude and brilliance have been examined as an explanation for gender differences in children's mathematical self-concept {c('heyder2019')}. Teachers may also act on such beliefs in assessment. In Israel, teachers' gender biases in primary-school grading had consequences for later mathematics achievement {c('lavy2018')}. The influence can nevertheless run in the other direction, since adults may form beliefs about a gender from the children whom they observe.

Most of this evidence comes from high-income settings, and less is known about the primary schools of Latin America. The Regional Comparative and Explanatory Study (ERCE 2019) asked families and teachers whether boys or girls learn mathematics more easily, or whether there is no difference between them. A recent report used ERCE data to study gender gaps, including parents' perceptions of their own child {c('naslund2024')}, but an automated search of it found no analysis of these two items.

This study therefore asks whether the mathematics gap within schools differs according to the gender-related beliefs of families in grades 3 and 6, and whether the share of teachers who hold such beliefs is associated with the gap in their school. It also examines how much the gap varies between schools and countries, and whether the associations persist when the family's rating of their own child's ease with mathematics is considered. The analysis follows the design of a companion analysis of reading achievement in the same data {c('gomez2026')}, with the items, outcome and interpretation changed to mathematics.
""".strip()


def method(D, extra=None):
    d3, d6 = D['3'], D['6']
    return f"""
### Data and sample

ERCE 2019 assessed students in grades 3 and 6 in 16 countries through a stratified two-stage cluster design {c('unesco2025')}. Within each country, the strata combined the grades offered, the school calendar, urban or rural location and the type of school administration. Schools were selected by systematic sampling with probability proportional to size, very large schools were selected with certainty, and two replacements were identified for each sampled school. One intact class per grade was then drawn at random, as shown in Figure 1. After the exclusion of students with no recorded sex (110 and 59, respectively), the samples comprised {d3['n']:,} students in {d3['J']:,} schools in grade 3 and {d6['n']:,} students in {d6['J']:,} schools in grade 6. The two grades are separate cohorts of students.

### Measures

Mathematics achievement was represented by five plausible values, with a pooled weighted standard deviation of about {round(0.5*(d3['math_sd']+d6['math_sd'])):.0f} points. Recorded student sex was used to code girls as 1 and boys as 0, so that the gap in mathematics, expressed as girls minus boys, is expected to be negative on average. The family belief (item FFIT32_01) had three categories, namely boys learn mathematics "clearly" or "somewhat" more easily, no difference (the reference category) and girls learn it more easily. The teacher belief (PPIT40_01, with the same wording) was expressed as two proportions, the share of mathematics teachers in a school who chose girls and the share who chose boys. All responding teachers were used when no teacher had been identified as teaching mathematics. Because teachers can be linked to students only at the school level, these shares describe schools. Families also rated their own child's ease with mathematics (FFIT24_02) on a scale from 1 to 5, which was centered at 3. Socioeconomic status was measured with ISECF, the ERCE index of family socioeconomic and cultural status, while books at home and grade repetition were used only to predict missing values.

### Weights and plausible values

Secondary analyses of large-scale assessments must respect both the sample design and the plausible values {c('rutkowski2010')}. Each plausible value was therefore analyzed separately, and the results were then combined. For multilevel models, total weights can be divided into school and within-school components {c('stapleton2013')}. The ERCE within-school weight is constant within the sampled class, so that size-scaled student weights equal 1 and only the school weights multiply the contribution of each school to a pseudo-likelihood {c('rabehesketh2006')}. Weights were rescaled to give countries equal influence {c('gonzalez2012')}, since Brazil and Mexico would otherwise have held a large share of the total. The intervals are based on a sandwich covariance matrix with schools as primary sampling units within country strata {c('rabehesketh2006', 'williams2021')}, to which the additional posterior variance due to plausible values, imputation and variance parameters was added without recourse to the replicate weights.

### Models

Although clustered data do not always require a mixed model {c('mcneish2017')}, two-level models of students within schools were chosen here because the research questions concern differences in the gap between schools. Country fixed effects were included for both the intercept and the gap. Student-level predictors, including their products with gender, were centered at school means {c('enders2007', 'hoffman2022')}. School means were centered at country means and entered separately, which avoids conflating the two levels {c('rights2020')}. For student $i$ in school $j$ in country $c$, the model is

$$y_{{ijc}} = \\gamma_{{c}} + (\\beta_{{1}}+\\delta_{{c}})\\,\\tilde{{g}}_{{ijc}} + \\tilde{{\\mathbf{{x}}}}_{{ijc}}'\\boldsymbol{{\\beta}}_{{W}} + \\bar{{\\mathbf{{z}}}}_{{jc}}'\\boldsymbol{{\\beta}}_{{B}} + \\boldsymbol{{\\beta}}_{{CL}}'\\,\\mathbf{{w}}_{{jc}}\\,\\tilde{{g}}_{{ijc}} + u_{{0j}} + u_{{1j}}\\tilde{{g}}_{{ijc}} + e_{{ijc}},\\qquad (1)$$

where $\\tilde{{g}}$ is school-centered gender, $\\tilde{{\\mathbf{{x}}}}$ contains the other school-centered predictors, $\\bar{{\\mathbf{{z}}}}$ the country-centered school means and $\\mathbf{{w}}$ the country-centered teacher shares, while $\\delta_{{c}}$ are country effects that sum to zero. The school effects $(u_{{0j}},u_{{1j}})$ follow a bivariate normal distribution, and the residual $e_{{ijc}}$ is normal with variance $\\sigma^{{2}}$. The weighted log pseudo-likelihood is

$$\\log L_{{w}}(\\theta)=\\sum_{{j}} w_{{j}}\\log\\int\\prod_{{i=1}}^{{n_{{j}}}} f(y_{{ij}}\\mid\\mathbf{{x}}_{{ij}},\\mathbf{{u}}_{{j}},\\theta)\\,\\phi(\\mathbf{{u}}_{{j}};\\mathbf{{0}},\\mathbf{{T}})\\,d\\mathbf{{u}}_{{j}},\\qquad \\sum_{{j\\in c}} w_{{j}}n_{{j}}=\\frac{{n}}{{16}}.\\qquad (2)$$

The random slope for gender was retained despite its expected small size, so that school-level terms are evaluated against the variation between schools. Model M0 included only country, M1 added gender and ISECF, and M2, the primary model, added the family beliefs and their interactions with gender. M3 extended M2 with the teacher shares and cross-level interactions (its coefficients are in the repository), whereas M4 extended M2 with the child rating and its interaction with gender. Variation in the gap is summarized by its standard deviation, $\\tau_{{1}}$, and by the quantity $\\tau_{{1}}^{{2}}\\,\\mathrm{{var}}(\\tilde{{g}})/\\mathrm{{var}}(y)$, following the logic of {n('aguinis2015')}. Figure 2 represents the model in the style of {n('kruschke2015')}, writing the country intercept as $\\beta_{{0}}+\\alpha_{{c}}$.

### Missing data

Listwise deletion would have removed {100*d3['listwise_M2']:.0f}% of students from M2 in grade 3 and {100*d6['listwise_M2']:.0f}% in grade 6 (Table 1). The loss ranged from {100*min(d3['listwise_M2_range'][0], d6['listwise_M2_range'][0]):.0f}% to {100*max(d3['listwise_M2_range'][1], d6['listwise_M2_range'][1]):.0f}% across countries and grades, and students without a family response obtained lower average scores. Missing values were therefore multiply imputed in a manner compatible with the analysis model. Within the sampler, each missing value was drawn from its distribution given the current mathematics model, the school effects and a model for the incomplete covariate, an approach implemented in Blimp {c('keller2023')} that respects the multilevel structure {c('kim2013')}. Multinomial logistic models were used for the family belief and the child rating, with country, gender by country, books, repetition and school shares computed without the student concerned as predictors. A normal regression that also included the family belief was used for ISECF, and teacher shares were drawn from the values observed in other schools of the same country, weighted by their compatibility with the mathematics data. Missing-value indicators were used for books and repetition. Each analysis model had its own imputation (Figure 3). The procedure assumes that data are missing at random given these variables, and it may not recover slope variance well {c('grund2016')}.

### Estimation and checks

The Bayesian workflow followed {n('kaplan2024')}, Chapter 12. In score points, the priors were $N(700,100)$ for the intercept, $N(0,100)$ for country effects on the mean and $N(0,50)$ for all other coefficients, including country differences in the gap. Standard deviations received half-Cauchy$(0,100)$ priors and the correlation an LKJ(2) prior {c('lewandowski2009')}. Imputation priors are documented in the repository. A custom Python sampler permitted joint imputation and estimation, integrating the fixed and school effects analytically and updating variance parameters through random-walk Metropolis steps. Each primary model used one chain per plausible value, with 500 warm-up and 1,600 further iterations, thinned by 4. Estimates are posterior means with design-adjusted 95% intervals (estimate ± 1.96 standard errors).

In addition to convergence, predictive and collinearity checks, the models were refitted with one plausible value using complete cases, no weights, diffuse priors (SD 1,000) or tight priors (SD 10) on the coefficients other than the intercept and the country effects on the mean. The tight specification set the half-Cauchy scale of $\\tau_{{0}}$ and $\\tau_{{1}}$ to 10. Because Uruguay has no teacher item in grade 6, M3 covers 15 countries in that grade.

### Research ethics

This secondary analysis used publicly available, anonymized data, and no attempt was made to identify any person or school. The study followed the Ethical Guidelines for Educational Research of the British Educational Research Association {c('bera2024')}. No new review by an ethics committee was obtained.

### Use of generative artificial intelligence

The author used a generative AI assistant (Claude, Anthropic) to assist with data processing code, the drafting of the manuscript text and the formatting of references and files. The author specified the research questions, the design and the models, and reviewed and revised all text, code and results, and takes full responsibility for the final content.
""".strip()
