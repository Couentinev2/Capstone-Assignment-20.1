### Salary Intelligence for JobScroller — Predicting Salary Ranges from Job Listings

**Author:** Quentin Guillaume

#### Executive summary
About 85% of the job listings on JobScroller.net do not show a salary, so job seekers have to
apply without knowing the pay. This project builds a "Salary Intelligence" model that estimates a
salary range for a listing using the details anyone can see — title, seniority, work arrangement,
location, and the skills it asks for — and shows which of these matter most for pay. On the full
dataset of **30,770 salary-labeled listings**, a Random Forest predicts salary within about
**$43k average error** — clearly better than just guessing the market average (~$53k error). Its
feature-importance ranking also gives a simple, plain-English list of what drives pay, which can
power a public feature and help job seekers.

#### Rationale
When most listings hide the pay, job seekers waste hours applying to jobs that turn out to pay
much less than expected. The people hurt the most are those who don't know the market rates —
career-changers, people early in their careers, and under-represented groups. If we don't answer
this question, JobScroller can't compete with sites that show pay openly, and its users keep
choosing jobs with missing information. Answering it lets the platform add a believable salary
range to the ~85% of listings that hide one, and tell users, in plain words, *what a job probably
pays even when the posting doesn't say.*

#### Research Question
Can we predict the salary range of a job listing from the details anyone can see, and which of
these details matter most for pay?

#### Data Sources
The production Supabase `Jobs` table from JobScroller.net, filtered to listings that show a
salary. The full "No limit" export has **36,362 labeled listings**; after cleaning
(removing duplicates, fixing currency, keeping USD only, and removing outliers) the analysis set
is **30,770 listings**. The only rich field is `raw_content` (the full job description as HTML) —
`latitude`, `longitude`, and `company_url` are 100% empty — so location, seniority, employment
type, and skills are all **built from the description text**. (The full CSV is ~306 MB and is over
GitHub's 100 MB limit, so the repo includes a 100-row sample, `data/jobs_sample.csv`; the results
below come from the full export.)

#### Methodology
- **Data cleaning** — turn the HTML into plain text; remove duplicate postings; fix wrong
  currency labels (many CAD/GBP roles were tagged as USD); turn hourly pay into a yearly number;
  keep USD only; remove salary outliers (below \$30k or above \$1M).
- **Feature engineering (from title + text)** — seniority level, work arrangement
  (remote/hybrid/onsite), employment type, US state from a `City, ST` pattern, ten skill flags
  (does the listing mention Python, AWS, AI/ML, Excel, …), a skill count, and description length.
- **Exploratory data analysis** — salary distribution (right-skewed, so modeled in log space),
  salary by seniority and work arrangement, median pay per skill, and a correlation heatmap.
- **Modeling** — the category features are one-hot encoded with `pd.get_dummies` and combined
  with the numeric features; the target is `log10(salary_midpoint)`. Five models are compared on
  an 80/20 train/test split, one from each stage of the course: a mean baseline (Dummy), Linear
  Regression (Modules 6–8), Ridge (Modules 9–10), a Decision Tree (Module 14), and a **Random
  Forest** (Module 20). Errors are reported in **dollars (MAE and RMSE)** so they are easy to
  understand, with R² in log space. The Random Forest is also cross-validated (Module 9) and gives
  an **out-of-bag score** and a **feature-importance** ranking for the business read-out.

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
average error from ~$53k to ~$43k (out-of-bag R² = 0.28, which confirms the result isn't just
luck).

**Salary drivers (Random Forest feature importance).** The feature-importance ranking — the
Module 20 tool for turning a model into business insight — puts **seniority level first by a large
margin (0.21)**, followed by whether the listing mentions **Excel, Python,** or **AI/ML**, and how
long and detailed the description is. In simple terms: seniority is the biggest driver of pay,
technical skills add a bonus, and support/junior roles sit below the market.

#### Recommendations
- **Show an estimated salary range** on the ~85% of listings that hide pay, shown as a *range*
  (about ±\$43k, the model's average error) with a "based on similar roles" label instead of a
  single number — the error is too big to look more precise than it is.
- **Show the top pay drivers** (seniority first, then key skills like Python and AI/ML) as a
  simple "what raises this role's pay" panel, so job seekers can filter and negotiate.
- **Treat the range as help, not a promise** — flag low-confidence estimates (rare titles, or
  listings with no clean `City, ST`) instead of showing a number for every listing.

#### Next steps
- Tune the models with `GridSearchCV`, and add Gradient Boosting / XGBoost (the boosting side of
  Module 20) to try to beat the Random Forest.
- Use more of the description text (bag-of-words / TF-IDF from Module 18) — the current skill
  flags only capture part of the signal — which should improve accuracy a lot.
- Train on a **wider wage dataset** that includes hourly and service jobs. The current data has
  only salary-showing (mostly professional) listings — median ~$133k, nothing under $30k — so the
  model overestimates jobs outside this range (a dog walker scores ~$100k vs a real $30–40k); it
  should only be trusted for roles similar to its training data.
- Add a cost-of-living index by state, improve location extraction (only ~24% of listings give a
  clean `City, ST` today), and turn the driver ranking into clear, dollar-based recommendations
  for JobScroller's public "Salary Intelligence" feature.

#### Outline of project

- [salary_intelligence_eda.ipynb — cleaning, EDA, and baseline models](salary_intelligence_eda.ipynb)

##### Contact and Further Information
Quentin Guillaume · quent.guillaume@gmail.com
