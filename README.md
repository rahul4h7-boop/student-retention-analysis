# Cohort structure in science-program retention: a topological view

**Question.** Departments track retention with averages — "41% of Agronomy students leave." An
average describes no one. Do students who leave a science program form *distinct paths* with
different shapes, which a program could address differently? And can a topological method see
structure that averages and ordinary clustering miss?

This project is a methodological response to **Boyd, Lazar & Moysey (2023)**, *Big data to support
geoscience recruitment: Novel adoption of topological data analysis in geoscience education*
(GSA Bulletin), which brought **Mapper** into geoscience education research. Here Mapper is
reimplemented from scratch, applied to retention in science/health/technology programs, and — the
part usually left out — **tested against a null model and against ordinary clustering**, so its
value can be stated rather than assumed.

---

## Data

UCI ML Repository #697, *Predict Students' Dropout and Academic Success* (CC BY 4.0; Realinho et
al. 2021): 4,424 anonymised students at a Portuguese polytechnic, 36 features, outcome recorded at
the end of the normal course duration. The analysis focuses on the **1,722 students in the seven
science, health and technology programs** (Agronomy, Biofuel Production Technologies, Equinculture,
Informatics Engineering, Nursing, Oral Hygiene, Veterinary Nursing).

Leaving rates vary far more *within* this group (15% in Nursing to 67% in Biofuel Production
Technologies) than between it and the non-science programs — which is itself the argument for
looking below the program average.

## Q1 — Where does the retention signal actually come from?

Models are validated with **grouped cross-validation by program**, so a model is always tested on
programs it was never fitted on. That is the realistic question: would this transfer to a program
that did not supply the training data?

| Information available | Logistic regression | Gradient boosting |
|---|---|---|
| Admission + prior qualification grades | **0.380** | 0.593 |
| + first-term engagement | 0.860 | 0.851 |
| + second-term engagement | 0.894 | 0.880 |

*(AUC; 0.5 = chance)*

**Admission grades are worthless here — worse than chance.** Logistic regression at AUC 0.38 means
the relationship it learns in one program actively *reverses* in another: admission scales are not
comparable across programs, so a model that learns "higher score → stays" in Nursing gets Biofuel
students backwards. Almost the entire usable signal appears the moment first-term engagement is
observed, and the second term adds little.

For a retention program, the practical reading is that **selection data does not identify who will
struggle; early engagement data does** — and that pooling programs with incomparable grading scales
is actively harmful.

## Q2 — Does the topology show anything averages do not?

**Mapper** (Singh, Mémoli & Carlsson 2007), implemented from scratch in `retention/mapper.py`:

1. project students through a *lens* (here, the first two principal components of first-term
   engagement — 58% of variance);
2. cover the lens range with **overlapping** bins;
3. cluster within each bin, in the original feature space;
4. one node per cluster, an edge wherever two nodes share students.

Because the bins overlap, a student can belong to several nodes, so the result is a *graph* rather
than a partition — it can show a cohort branching into paths, or two paths rejoining.

**Result: 25 nodes, 1 connected component, 96% of students covered.** Node leaving rates run from
**5% to 96%**, against a cohort average of 29%. The shape (`fig3`) is not a set of islands: it is a
**dense core of low-leaving nodes with a thin filament extending out** to the high-leaving extreme.
Retention here is a continuum with a tail, not a set of discrete student types.

**Is that structure real?** Two checks that TDA papers often skip:

* **Null model.** Shuffle every feature independently — keeping all marginal distributions, breaking
  the joint structure — and rerun Mapper 20 times. Observed spread in node leaving rate **0.91**;
  shuffled median **0.18**, 95th percentile 0.28; p = 0.048 (the smallest value 20 permutations can
  produce). The structure is not an artifact of the cover.
* **Stability.** Over 20 bootstrap resamples at 80%, the graph holds its shape: 25 nodes (IQR 2),
  one component, spread 0.91 (IQR 0.03). A parameter sweep over cover resolution and overlap gives
  spreads of 0.88–0.93 throughout.

**But Mapper does not beat ordinary clustering at separating outcomes**, and the honest comparison
says so:

| Method | spread in leaving rate (max − min) |
|---|---|
| k-means, 4 clusters | 0.74 |
| k-means, 8 clusters | 0.81 |
| k-means, 12 clusters | 0.90 |
| **Mapper, 25 nodes** | **0.91** |

k-means with 12 clusters is effectively tied. **If the goal is to carve out a high-risk group, flat
clustering does it just as well and is simpler to explain.** Mapper's contribution is the
*connectivity* — the finding that the high-leaving nodes form a connected filament off a core,
rather than a separate island — which a partition cannot express at all. That is a claim about the
shape of the cohort, not about predictive power, and it should be sold as nothing more.

## Q2b — Who is in the extreme nodes, and the tautology problem

| | cohort | highest-leaving node (n=72, 96% left) | lowest-leaving node (n=190, 5% left) |
|---|---|---|---|
| Admission grade | 128.8 | **134.5** | 127.6 |
| Prior qualification grade | 134.8 | **140.1** | 137.0 |
| 1st-sem units approved | 5.1 | **0.0** | 6.9 |
| 1st-sem evaluations taken | 9.2 | **1.3** | 8.4 |
| Age at enrolment | 22.6 | 25.9 | 19.4 |
| Scholarship holder | 24% | **1%** | 43% |

**The highest-leaving node arrived better qualified than average and then sat almost no
assessments.** Two things follow, one encouraging and one deflating:

* The encouraging one: leaving is **not** explained by weak academic preparation. This group was
  *better* prepared on paper. Whatever drives it — finances, competing work, belonging, program
  fit — is not visible in admissions data, which matches the motivation for engaged-learning and
  belonging interventions rather than admissions screening.
* The deflating one, stated plainly because it bounds what this analysis is worth: a student with
  **zero evaluations taken** has already stopped participating. Predicting that they will leave is
  close to tautological, and a model that "discovers" it has discovered a recording convention.
  The genuinely useful signal must come from the *partially* engaged students in the middle of the
  graph, where leaving rates run 20–60% and where the model is least certain. Any future work
  should be scored on that middle band alone.

## Q3 — Where the model is wrong

Calibration is good overall but **not uniform across student circumstances**:

| Group | n | actual leaving rate | predicted | gap |
|---|---|---|---|---|
| Fees up to date | 1,540 | 24.9% | 27.2% | +2.3 |
| **Has unpaid fees** | 182 | **66.5%** | 53.9% | **−12.6** |
| Scholarship holder | 414 | 9.7% | 14.7% | +5.0 |
| No scholarship | 1,308 | 35.6% | 34.9% | −0.7 |

The model **under-estimates leaving by 12.6 points for students with unpaid fees** — the group in
most difficulty is the one it reads most optimistically, because the financial pressure acts
through a channel the engagement features only partly capture. Per-program AUC is reasonably even
(0.78–0.88), so the weakness is by circumstance, not by program.

## Ethics and scope

This is a study of **cohorts, not individuals**. No per-student score is written to disk and none
should be: a per-student leaving score used administratively can easily become a self-fulfilling
label, and the Q3 audit shows exactly how such a score would misread the students under the most
financial strain. Demographic and socio-economic variables are used only to *describe* the groups
the structural analysis finds and to audit error — never as model inputs. The appropriate use of
this kind of analysis is to decide **where to put support** (which part of the first term, which
kind of engagement), not **whom to flag**.

Two limitations bound every claim above: the data is one Portuguese polytechnic, so nothing here is
established for US institutions; and a student's outcome is observed once, so this is association
in a single cohort, not a causal estimate of anything an intervention would change.

## Running it

```bash
pip install -r requirements.txt
python download_data.py
```

```bash
python run_analysis.py      # ~4 min: baselines, Mapper, null model, bootstraps, figures
```

```bash
python -m pytest tests      # Mapper correctness + dataset contract
```

The Mapper tests are the interesting ones: a ring of points must produce a graph **with a cycle**
(a tree would have one fewer edge than nodes), zero overlap must reduce Mapper to a plain
partition, and the cover must be equalized rather than equal-width.

## Layout

```
retention/data.py     loading, STEM subset, engagement ratios, scope notes
retention/mapper.py   Mapper from scratch: equalized cover, single-linkage, graph, layout
run_analysis.py       Q1–Q4, null model, bootstrap stability, figures
tests/                Mapper correctness (loop recovery, partition limit) + data contract
outputs/              results.json, per-program and per-node tables, 6 figures
```

## References

- Boyd, Lazar & Moysey (2023). Big data to support geoscience recruitment: Novel adoption of
  topological data analysis in geoscience education. *GSA Bulletin*. doi:10.1130/B36889.1
- Singh, Mémoli & Carlsson (2007). Topological methods for the analysis of high dimensional data
  sets and 3D object recognition. *Eurographics Symposium on Point-Based Graphics*.
- Realinho, Machado, Baptista & Martins (2022). Predicting student dropout and academic success.
  *Data* 7(11):146.
