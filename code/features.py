"""
features.py
Builds one row per student registration from the 7 OULAD tables, using PySpark.
Used by notebook 01 (to save features.csv) and by scalability-globalDT.py (Part 3).

One row = one student in one course presentation (code_module, code_presentation, id_student).
Only registrations with at least one click in the learning platform are kept.
Label: 1 = success (Pass or Distinction), 0 = no success (Fail or Withdrawn).
"""
import pyspark.sql.functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

KEYS = ["code_module", "code_presentation", "id_student"]

# All 20 activity types in vle.csv (fixed list, so every data subset gets the same columns)
ACTIVITY_TYPES = [
    "resource", "subpage", "oucontent", "url", "forumng", "quiz", "page",
    "oucollaborate", "questionnaire", "ouwiki", "dataplus", "externalquiz",
    "homepage", "glossary", "ouelluminate", "dualpane", "repeatactivity",
    "htmlactivity", "sharedsubpage", "folder",
]

# Fixed number codes for text columns (same codes in every run)
CATEGORIES = {
    # number code of code_module (named "module" so the text key code_module is kept)
    "module": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"],
    "gender": ["F", "M"],
    "region": [
        "East Anglian Region", "East Midlands Region", "Ireland", "London Region",
        "North Region", "North Western Region", "Scotland", "South East Region",
        "South Region", "South West Region", "Wales", "West Midlands Region",
        "Yorkshire Region",
    ],
    "highest_education": [
        "No Formal quals", "Lower Than A Level", "A Level or Equivalent",
        "HE Qualification", "Post Graduate Qualification",
    ],
    "imd_band": [
        "0-10%", "10-20", "20-30%", "30-40%", "40-50%",
        "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
    ],
    "age_band": ["0-35", "35-55", "55<="],
    "disability": ["N", "Y"],
}

FEATURES = (
    list(CATEGORIES.keys())
    + ["num_of_prev_attempts", "studied_credits", "date_registration",
       "total_clicks", "active_days", "n_sites"]
    + [f"clicks_{t}" for t in ACTIVITY_TYPES]
    + ["avg_score", "n_assessments"]
)
LABEL = "label"

VLE_SCHEMA = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("id_student", IntegerType()),
    StructField("id_site", IntegerType()),
    StructField("date", IntegerType()),
    StructField("sum_click", IntegerType()),
])


def _encode(col_name, values):
    """Text value -> fixed integer code. Missing or unknown -> -1."""
    pairs = []
    for i, v in enumerate(values):
        pairs += [F.lit(v), F.lit(i)]
    if col_name == "imd_band":
        pairs += [F.lit("10-20%"), F.lit(1)]  # just in case the % is present
    mapping = F.create_map(*pairs)
    return F.coalesce(mapping[F.col(col_name)], F.lit(-1)).cast("int")


def build_features(spark, data_dir, vle_file="studentVle.csv"):
    """Return a Spark DataFrame: KEYS + FEATURES + label."""
    read = lambda name: spark.read.csv(f"{data_dir}/{name}", header=True, inferSchema=True)

    # 1) Click log (the big table): one row per student per site per day
    clicks = spark.read.csv(f"{data_dir}/{vle_file}", header=True, schema=VLE_SCHEMA)
    vle = read("vle.csv").select("id_site", "activity_type")
    clicks = clicks.join(F.broadcast(vle), on="id_site", how="left")

    click_aggs = [
        F.sum("sum_click").alias("total_clicks"),
        F.countDistinct("date").alias("active_days"),
        F.countDistinct("id_site").alias("n_sites"),
    ] + [
        F.sum(F.when(F.col("activity_type") == t, F.col("sum_click")).otherwise(0)).alias(f"clicks_{t}")
        for t in ACTIVITY_TYPES
    ]
    click_feats = clicks.groupBy(KEYS).agg(*click_aggs)

    # 2) Assessment scores (Exam is left out because it decides the final result)
    assessments = read("assessments.csv").select(
        "id_assessment", "code_module", "code_presentation", "assessment_type")
    stu_assess = read("studentAssessment.csv").select(
        "id_assessment", "id_student", F.col("score").cast("double").alias("score"))
    assess_feats = (
        stu_assess.join(F.broadcast(assessments), on="id_assessment")
        .filter(F.col("assessment_type") != "Exam")
        .groupBy(KEYS)
        .agg(F.avg("score").alias("avg_score"),
             F.count("id_assessment").alias("n_assessments"))
    )

    # 3) Demographics + registration date (date_unregistration is NOT used: it leaks the answer)
    info = read("studentInfo.csv")
    reg = read("studentRegistration.csv").select(
        *KEYS, F.col("date_registration").cast("int").alias("date_registration"))

    df = (
        info.join(reg, on=KEYS, how="left")
        .join(click_feats, on=KEYS, how="inner")
        .join(assess_feats, on=KEYS, how="left")
    )

    for c, values in CATEGORIES.items():
        src = "code_module" if c == "module" else c
        df = df.withColumn(c, _encode(src, values))

    df = df.fillna(0, subset=["date_registration", "avg_score", "n_assessments"])
    df = df.withColumn(
        LABEL,
        F.when(F.col("final_result").isin("Pass", "Distinction"), 1.0).otherwise(0.0),
    )
    return df.select(*KEYS, *[F.col(c).cast("double").alias(c) for c in FEATURES], LABEL)
