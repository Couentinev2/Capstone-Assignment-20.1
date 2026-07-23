### Salary Intelligence for JobScroller — Predicting Salary Ranges from Job Listings

**Author:** Quentin Guillaume

#### Executive summary
About 85% of the job listings on JobScroller.net hide a salary, forcing job seekers to apply
blind. This project builds a "Salary Intelligence" model that estimates a salary band for a
listing from its publicly visible attributes — title, seniority, work arrangement, location,
and the skills it mentions — and identifies which of those attributes most strongly drive pay.
On the full dataset of **30,770 salary-labeled listings**, a Random Forest predicts salary
within about **$43k average error** — noticeably better than guessing the market average
(~$53k error) — and its feature-importance ranking gives a plain-English list of what drives
pay, which can power a public feature and guide job seekers.

#### Rationale
When most listings hide pay, job seekers waste hours applying to roles that turn out to pay
far below expectation, and the people hurt most are those without insider knowledge of market
rates — career-changers, early-career applicants, and under-represented groups. If this
question goes unanswered, JobScroller can't compete with sites that offer pay transparency,
and its users keep filtering on incomplete information. Answering it lets the platform attach a
credible estimated salary band to the ~85% of listings that hide one and tell users, in plain
terms, *what a job likely pays even when the posting won't.*

#### Research Question
Can we predict the salary range of a job listing from its publicly visible attributes, and
which of those attributes most strongly drive compensation?

#### Data Sources
The production Supabase `Jobs` table from JobScroller.net, filtered to listings that disclose a
salary. The full "No limit" export contains **36,362 labeled listings**; after cleaning
(de-duplication, currency correction, USD-only, and outlier removal) the analysis set is
**30,770 listings**. The only rich field is `raw_content` (the full job description as HTML) —
`latitude`, `longitude`, and `company_url` are 100% null — so location, seniority, employment
type, and skills are all **engineered from the description text**. (The full CSV is ~306 MB and
exceeds GitHub's 100 MB limit, so the repo ships a 100-row sample, `data/jobs_sample.csv`;
results below are from the full export.)

#### Methodology
- **Data cleaning** — strip the HTML to plain text; drop duplicate postings; correct mislabeled
  currency (many CAD/GBP roles were tagged USD); annualize hourly pay; keep USD; remove salary
  outliers (below \$30k or above \$1M).
- **Feature engineering (from title + text)** — ordinal seniority, work arrangement
  (remote/hybrid/onsite), employment type, US state via a `City, ST` pattern, ten skill flags
  (does the listing mention Python, AWS, AI/ML, Excel, …), a skill count, and description length.
- **Exploratory data analysis** — salary distribution (right-skewed, so modeled in log space),
  salary by seniority and work arrangement, median pay per skill, and a correlation heatmap.
- **Modeling** — the categorical features are one-hot encoded with `pd.get_dummies` and combined
  with the numeric features; the target is `log10(salary_midpoint)`. Five models are compared on
  an 80/20 train/test split, one from each stage of the course: a mean baseline (Dummy), Linear
  Regression (Modules 6–8), Ridge (Modules 9–10), a Decision Tree (Module 14), and a **Random
  Forest** (Module 20). Errors are reported in **dollars (MAE and RMSE)** for interpretability,
  with R² in log space. The Random Forest is also cross-validated (Module 9) and provides an
  **out-of-bag score** and **feature-importance** ranking for the business read-out.

#### Results
On the full 30,770-listing dataset (80/20 train/test split):

| Model | RMSE | MAE | R² (log) |
|---|---:|---:|---:|
| **Random Forest** | **\$64,063** | **\$43,368** | **0.295** |
| Decision Tree | \$65,160 | \$44,281 | 0.257 |
| Ridge | \$65,874 | \$44,977 | 0.252 |
| Linear Regression | \$65,908 | \$44,979 | 0.251 |
| Dummy (predict mean) | \$73,196 | \$53,402 | 0.000 |

Every real model beats the mean-guess baseline, and the Random Forest does best, cutting the
average error from ~$53k to ~$43k (out-of-bag R² = 0.28, confirming the split isn't a fluke).

**Salary drivers (Random Forest feature importance).** The ensemble's feature-importance
ranking — the Module 20 tool for turning a model into business insight — puts **seniority level
first by a wide margin (0.21)**, followed by whether the listing mentions **Excel, Python,** or
**AI/ML**, and how long/detailed the description is. In plain terms: seniority is the single
biggest lever on pay, technical skills add a premium, and support/junior roles sit below market.

#### Next steps
- Tune the models with `GridSearchCV`, and add Gradient Boosting / XGBoost (the boosting side of
  Module 20) to try to beat the Random Forest.
- Use more of the description text (bag-of-words / TF-IDF from Module 18) — the current skill
  flags capture only part of the signal — which should raise accuracy meaningfully.
- Join a cost-of-living index by state, improve location extraction (currently ~24% of listings
  yield a clean `City, ST`), and turn the driver ranking into concrete, dollar-based
  recommendations for JobScroller's public "Salary Intelligence" feature.

#### Outline of project

- [salary_intelligence_eda.ipynb — cleaning, EDA, and baseline models](notebooks/salary_intelligence_eda.ipynb)

##### Contact and Further Information
Quentin Guillaume · quent.guillaume@gmail.com
