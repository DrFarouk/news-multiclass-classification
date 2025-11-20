"""Multi-class classification of news headlines using PySpark.

This script  is based on my coursework, using the News Category
dataset to train a multi-class classifier on top of distributed text
features.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, Word2Vec, StringIndexer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

NEWS_DATA_PATH = "hdfs://localhost:9000/AssignmentDatasets/News_Category_Dataset_v3.json"
TEXT_COL = "headline"          # adjust if your column name differs
LABEL_COL = "category"         # adjust if your column name differs
TRAIN_TEST_SPLIT = [0.8, 0.2]


def create_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("News-Multiclass-Classification")
        .getOrCreate()
    )


def load_data(spark: SparkSession):
    df = spark.read.json(NEWS_DATA_PATH)
    df = df.select(
        lower(regexp_replace(col(TEXT_COL), "[^a-zA-Z ]", " ")).alias("text"),
        col(LABEL_COL).alias("label"),
    ).na.drop()
    return df


def build_pipeline():
    tokenizer = Tokenizer(inputCol="text", outputCol="tokens")

    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")

    w2v = Word2Vec(
        inputCol="filtered",
        outputCol="features",
        vectorSize=100,
        minCount=3,
    )

    label_indexer = StringIndexer(inputCol="label", outputCol="labelIndex")

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="labelIndex",
        maxIter=20,
        regParam=0.01,
    )

    pipeline = Pipeline(stages=[tokenizer, remover, w2v, label_indexer, lr])
    return pipeline


def main():
    spark = create_spark()

    try:
        df = load_data(spark)
        train_df, test_df = df.randomSplit(TRAIN_TEST_SPLIT, seed=42)

        pipeline = build_pipeline()
        model = pipeline.fit(train_df)

        predictions = model.transform(test_df)

        evaluator_acc = MulticlassClassificationEvaluator(
            labelCol="labelIndex",
            predictionCol="prediction",
            metricName="accuracy",
        )
        evaluator_f1 = MulticlassClassificationEvaluator(
            labelCol="labelIndex",
            predictionCol="prediction",
            metricName="f1",
        )

        acc = evaluator_acc.evaluate(predictions)
        f1 = evaluator_f1.evaluate(predictions)

        print(f"Test Accuracy: {acc:.4f}")
        print(f"Test Macro F1: {f1:.4f}")

        # Show a few example predictions
        predictions.select("text", "label", "prediction").show(10, truncate=80)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
