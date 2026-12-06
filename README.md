# Gender beliefs and the primary-school mathematics gap, ERCE 2019: analysis code

Code and aggregate results for a Bayesian multilevel study of whether the within-school gender gap in mathematics (grades 3 and 6, 16 Latin American countries) differs with the gender beliefs of families and teachers. The study mirrors an earlier analysis of reading with the same design, models and software.

## Contents

| Folder | Content |
|---|---|
| `code/` | Scripts that build the analysis files, fit the models and summarize the results |
| `results/` | Pooled results (`results_math.json`, `coefficients_math.csv`, `country_gaps_math.csv`) and Figures 2 to 4 |
| `figures/` | Figures used in the manuscript |
| `manuscript/` | Scripts that build the manuscript text, tables and cover letter from `results/` (not needed to reproduce the analysis) |
| `docs/` | Notes on the checking of the references |
| `data/` | Empty. The ERCE 2019 files are not redistributed (see below) |

## Data

The ERCE 2019 databases and questionnaires are published by UNESCO-LLECE (https://www.unesco.org/es/articles/estudio-regional-comparativo-y-explicativo-erce-2019). Download the student, family and teacher files for grades 3 and 6 and place the extracted text files in one folder.

## Workflow

1. `python code/extract_math.py <folder with ERCE txt files> data/` builds `analytic_math_g3.csv.gz` and `analytic_math_g6.csv.gz` (80,312 and 80,827 students before the exclusion of records with no recorded sex).
2. `python code/run_all.py data/ fits/` fits all models and sensitivity analyses (206 fits, about 3 hours on two cores). It can be restarted: finished fits are skipped.
3. `python code/summarize_math.py fits/ data/ results/` pools the plausible values and writes the result tables and Figure 4.
4. `python code/make_diagrams.py` redraws Figures 2 and 3.

## Variables

| Construct | ERCE item |
|---|---|
| Mathematics achievement | plausible values `MAT_1` to `MAT_5` |
| Family belief about who learns mathematics more easily | `FFIT32_01` |
| Family rating of the child's ease in mathematics | `FFIT24_02` |
| Teacher belief (teachers who teach mathematics, `PPIT07_01`) | `PPIT40_01` |
| Socioeconomic and cultural status | `ISECF` |

## Models

M0 (country), M1 (gender and ISECF), M2 (family belief and its interaction with gender), M3 (M2 plus teacher shares and cross-level interactions) and M4 (M2 plus the child rating and its interaction with gender). The gender coefficient is coded girl = 1, so the gap reported as girls minus boys is negative on average in mathematics. Estimation uses a custom Gibbs and Metropolis sampler with imputation inside the sampler, school weights as a pseudo-likelihood, and design-adjusted intervals.

## Expected output

Running steps 1 to 3 on the ERCE 2019 files should reproduce `results/results_math.json` and the two CSV tables up to Monte Carlo error. Estimation is stochastic: each model uses fixed seeds, so repeated runs on the same machine give the same numbers, but a different numpy version may change the last digits.

## Requirements

Python 3.10 or later with numpy, pandas, scipy and matplotlib.

## Citation

See `CITATION.cff`. Please also cite the ERCE 2019 data set.

## License

Code: MIT (see `LICENSE`).
