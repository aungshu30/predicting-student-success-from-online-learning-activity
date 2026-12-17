# Data

This folder is where the raw OULAD files go. They are not tracked in git (about 450 MB unzipped).

1. Download the Open University Learning Analytics Dataset from the UCI Machine Learning Repository:
   https://archive.ics.uci.edu/dataset/349
2. Unzip it and place these seven files directly in this folder:

| File | Rows | Contents |
|---|---|---|
| `courses.csv` | 22 | Module, presentation (semester), length in days |
| `assessments.csv` | 206 | Assessment id, type (TMA, CMA, Exam), due date, weight |
| `vle.csv` | 6,364 | Platform page id and its activity type |
| `studentInfo.csv` | 32,593 | Demographics and final result per registration |
| `studentRegistration.csv` | 32,593 | Registration and unregistration dates |
| `studentAssessment.csv` | 173,912 | Score per student per assessment |
| `studentVle.csv` | 10,655,280 | Clicks per student, per page, per day |

Running the notebooks adds two kinds of derived files here:

- `features.csv` (notebook 01): one row per registration with the 35 features, the label and a fixed `is_train` flag.
- `studentVle-<p>.csv` (notebook 04, via `code/make_subsets.py`): samples of the click log containing p% of registrations, used for the size-up and scale-up experiments.

Citation: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171 (CC BY 4.0)
