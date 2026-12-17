# Predicting Student Success from Online Learning Platform Activity

I did this project for my Big Data Analytics course at Missouri State University in Fall 2026.

Many students in online courses fail or drop out, and teachers often find out too late. I wanted to see if the way a student uses the online learning platform (how often they log in, how much they click, which kinds of pages they open) can tell us early who is at risk. I also used their demographic information and assignment scores.

I used the Open University Learning Analytics Dataset (OULAD). It has 10.6 million rows of daily click records from 32,593 course registrations. I trained a Decision Tree two times: first with scikit-learn on one machine, then with Spark MLlib as a distributed job. After that, I tested how the Spark job behaves when I change the number of cores and the size of the data.

The accuracy was good, but for me the more interesting part was which features the model actually depends on. I write about that in [What this means for early-warning tools](#what-this-means-for-early-warning-tools).

## Question and setup

| | |
|---|---|
| Task | Binary classification: success (Pass or Distinction) vs. no success (Fail or Withdrawn) |
| Unit of analysis | One student in one course presentation (29,228 registrations with at least one click) |
| Class balance | 52.6% success |
| Model | Decision Tree, max depth 10 |
| Non-distributed | scikit-learn `DecisionTreeClassifier` |
| Distributed | PySpark MLlib `DecisionTreeClassifier` (one global tree trained on data partitioned across cores) |
| Evaluation | One fixed 70/30 split (20,410 train / 8,818 test), shared by both implementations |
| Data | [OULAD, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349), CC BY 4.0 |

## Data and features

OULAD has seven tables. The click log, `studentVle.csv`, holds 10,655,280 rows (433 MB), one per student, per page, per day. All of these rows have to be grouped per student and joined with the other six tables before I can train anything. This is why I used Spark for this step. After that, the training table itself is small (29,228 rows).

In [`code/features.py`](code/features.py) I build 35 features for each student registration:

- **Platform activity (23):** total clicks, number of active days, number of distinct pages visited, and clicks on each of the 20 activity types in the platform (course content, forum, quiz, wiki, resource, and so on).
- **Demographics and enrollment (10):** module, gender, region, highest prior education, IMD band (a deprivation index of the student's home area), age band, disability, number of previous attempts, studied credits, registration date.
- **Coursework (2):** mean score and number of submitted assignments, excluding the final exam.

I left out two columns on purpose. The final exam score mostly decides the final result, and `date_unregistration` only exists for students who withdrew. Using either of them would basically give away the answer.

I turned text columns into fixed number codes (instead of letting Spark learn the codes), so every data subset in the scalability tests gets exactly the same columns.

## Results

### Engagement and outcome

Before training any model, I checked if platform use and success are related at all. They clearly are. The median student who passed clicked about five times more than the median student who failed or withdrew, and was active on about four times as many days.

![Median platform activity by outcome](results/interaction_vs_success.png)

When I split students into four equal groups by number of active days, the success rate goes from 7% in the lowest group to 91% in the highest (0.072, 0.414, 0.721, 0.908).

### Classification

| Implementation | Test accuracy | Training time |
|---|---|---|
| scikit-learn (single process) | 0.8881 | 0.28 s |
| Spark MLlib (local mode, 8 cores) | 0.8960 | 4.69 s |

| Class | scikit-learn P / R / F1 | MLlib P / R / F1 |
|---|---|---|
| Fail/Withdrawn (n = 4,198) | 0.911 / 0.847 / 0.878 | 0.911 / 0.866 / 0.888 |
| Pass/Distinction (n = 4,620) | 0.870 / 0.925 / 0.897 | 0.884 / 0.923 / 0.903 |

Both trees make more mistakes on the students who failed or withdrew, which is the group we most want to catch. scikit-learn predicted 641 of them as passing, and MLlib predicted 562. I think MLlib does a bit better because it puts each number feature into at most 32 bins before it looks for splits, so the tree is less sensitive to small details in the training data. For both libraries, test accuracy is highest around depth 8 (0.893 and 0.897), while training accuracy keeps going up. So deeper trees start to overfit.

<p float="left">
  <img src="results/part2_confusion_matrix.png" width="48%" />
  <img src="results/part2_accuracy_vs_depth.png" width="48%" />
</p>

MLlib was about 17 times slower to train. The training table has fewer than 30,000 rows, so Spark spends more time on startup and scheduling than on building the tree.

### What the model relies on

![Feature importance, MLlib](results/part2_feature_importance.png)

The number of submitted assignments has about 70% of the total importance, and the average score has another 10%. Platform activity (content clicks, active days, wiki and quiz use) adds much less once the model knows the coursework. So in simple words, the model mostly finds students who stopped submitting their work. That is a real signal, but by the time it shows up, the teacher can often see it already.

### Scalability of the Spark pipeline

I ran every setting three times as a fresh Spark job on my laptop (8 logical cores, Spark local mode with `local[n]`) and used the average. The time includes the whole job: reading the click log, grouping, joining and training. To make the smaller datasets, I sampled whole students, so one student's clicks are never split between files ([`code/make_subsets.py`](code/make_subsets.py)).

| Metric | Setting | Result |
|---|---|---|
| Speed-up | 100% data, 1 → 8 cores | 87.5 s → 55.4 s, speed-up 1.58 |
| Size-up | 4 cores, 10% → 100% data | 10× data costs 1.93× time |
| Scale-up | 1 core / 12% → 8 cores / 100% | 1.04 (2 cores), 0.93 (4), 0.74 (6), 0.55 (8) |

<p float="left">
  <img src="results/speed-up.png" width="32%" />
  <img src="results/size-up.png" width="32%" />
  <img src="results/scale-up.png" width="32%" />
</p>

The speed-up is far from linear. Training alone did not get faster at all (0.65 to 0.87), because the training table is small and more cores mostly add overhead. Size-up is better than linear: 10 times more data made the job less than 2 times slower, because a big part of each run is fixed Spark startup time. Scale-up stays close to 1 up to 4 cores and then drops. On one laptop all cores share the same disk and memory, so after 4 cores the extra cores mostly wait for data. I would need a real cluster to see how the algorithm itself scales.

## What this means for early-warning tools

While working on this, I kept thinking about how a model like this would be used by real teachers and students. A few things stood out to me.

First, timing. I built every feature from the whole course, from the first day to the last. So the 89% accuracy tells us how well the model works when the course is already over. For an early-warning tool, the prediction has to come in the first few weeks, when there is still time to help. The most important feature, the number of submitted assignments, only grows as the course goes on, so I expect the accuracy to be lower early in the course. This is the first thing I want to test next.

Second, a warning should tell the teacher something new. If the tool mostly says "this student stopped submitting work," the teacher probably knows that already, and may start to ignore the tool. It would be more useful if it showed signs that are harder to see, like a student who opens course content less and less before they miss an assignment.

Third, the two kinds of mistakes are not equally bad. When the model says a struggling student is fine (641 students with scikit-learn, 562 with MLlib), that student may not get help. When it wrongly says a student is at risk, and the student sees that label, it can be discouraging. Choosing where to put the cut-off is really a decision about who gets attention.

Fourth, the model can use region, IMD band, age and disability. These features had very low importance here, but before using a model like this I would check if it makes more mistakes for some groups than others.

Last, clicks only show that a page was opened. They do not show if the student understood it, and some students study offline from downloaded material. So click data alone gives only part of the picture, and it would be good to combine it with what students and teachers say about their own experience.

I chose a Decision Tree partly because a teacher can follow its rules step by step. I would like to find out whether that kind of explanation actually helps teachers make better decisions.

## Limitations

- I used one random 70/30 split, with no cross-validation. The 0.79-point difference between the two libraries could change with a different split or seed.
- Fail and Withdrawn are in one class, but they probably have different reasons and need different kinds of help.
- I removed registrations with no clicks at all (about 10%), so the model says nothing about students who never used the platform.
- I did not tune the model. I kept depth 10 for both libraries so the comparison is fair.
- All timings are from one laptop in Spark local mode.

## Repository layout

```
01_prepare_features.ipynb     Build the 35-feature table from the 7 raw tables (Spark), exploratory charts
02_part1_sklearn.ipynb        scikit-learn Decision Tree: accuracy, confusion matrix, depth sweep, importances
03_part2_pyspark_mllib.ipynb  The same with Spark MLlib, plus the comparison with Part 1
04_part3_scalability.ipynb    Speed-up, size-up and scale-up experiments and charts
code/
  features.py                 Feature engineering in PySpark, shared by notebooks and the benchmark script
  make_subsets.py             Builds 10%, 20%, ... samples of the click log by whole registrations
  scalability-globalDT.py     One timed end-to-end Spark run (adapted from the course textbook's script)
data/                         Raw OULAD files go here (not tracked, see data/README.md)
results/                      Every figure and number reported above
```

I saved the notebooks with their outputs, so you can read them on GitHub without running anything.

## Reproducing the results

Requirements: Python 3.11, Java 17 (for Spark), about 2 GB of free disk space (raw data plus the click-log samples).

```bash
pip install -r requirements.txt
```

1. Download OULAD and put the seven CSV files in `data/` (see [data/README.md](data/README.md)).
2. Start Jupyter from the main repository folder, because the notebooks look for `code/`, `data/` and `results/` from there.
3. Run the notebooks in order, 01 to 04. Notebook 01 saves `data/features.csv` with the fixed train/test split, and notebooks 02 and 03 read it. Notebook 04 runs about 45 Spark jobs and takes 30 to 90 minutes on a laptop.

The notebooks look for Java under `C:\Program Files\Eclipse Adoptium\` if `JAVA_HOME` is not set. On macOS or Linux, set `JAVA_HOME` before starting Jupyter.

## Data source

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171

The dataset is released under CC BY 4.0 and is not redistributed in this repository. The benchmark script `code/scalability-globalDT.py` is adapted from the global-approach Decision Tree script in Chapter 7 of the course textbook.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)).
