"""
Генерация итоговой таблицы сравнения моделей.
"""
import os
import json
import time
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression as SparkLR
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from sklearn.metrics import log_loss, precision_score, recall_score, accuracy_score

base_dir = os.path.join(os.path.dirname(__file__), '..')
results_dir = os.path.join(base_dir, 'results')

# 1. Загружаем метрики Custom SGD
with open(os.path.join(results_dir, 'logreg_test_metrics.json')) as f:
    sgd_metrics = json.load(f)
with open(os.path.join(results_dir, 'best_logreg_model.json')) as f:
    sgd_model = json.load(f)

# 2. Быстро обучаем Spark MLlib LR для точного сравнения
print("Обучение Spark MLlib LogisticRegression для точного сравнения...")
spark = SparkSession.builder.appName("Final_Spark_LR").master("local[4]").config("spark.driver.memory", "4g").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train_df = spark.read.parquet(os.path.join(base_dir, 'data', 'train.parquet'))
test_df = spark.read.parquet(os.path.join(base_dir, 'data', 'test.parquet'))
feature_cols = [c for c in train_df.columns if c not in ['id', 'label']]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_vec", handleInvalid="keep")
train_vec = assembler.transform(train_df)
scaler = StandardScaler(inputCol="features_vec", outputCol="scaled_features", withStd=True, withMean=True)
scaler_model = scaler.fit(train_vec)

train_scaled = scaler_model.transform(train_vec)
test_scaled = scaler_model.transform(assembler.transform(test_df))

start_train = time.time()
spark_lr = SparkLR(featuresCol="scaled_features", labelCol="label", maxIter=20, regParam=0.001, elasticNetParam=0.0)
spark_model = spark_lr.fit(train_scaled)
train_time_lr = time.time() - start_train

start_pred = time.time()
lr_preds = spark_model.transform(test_scaled)
pred_time_lr = time.time() - start_pred

evaluator_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
evaluator_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

lr_pr_auc = evaluator_pr.evaluate(lr_preds)
lr_roc_auc = evaluator_roc.evaluate(lr_preds)

lr_pdf = lr_preds.select("label", "probability").toPandas()
y_true = lr_pdf["label"].values
probs = lr_pdf["probability"].apply(lambda x: x[1]).values
threshold = 0.5
y_pred = (probs >= threshold).astype(int)

lr_metrics = {
    "parameters": "maxIter=20, regParam=0.001, elasticNet=0.0",
    "train_time_seconds": round(train_time_lr, 2),
    "predict_time_seconds": round(pred_time_lr, 2),
    "test_pr_auc": round(float(lr_pr_auc), 4),
    "test_roc_auc": round(float(lr_roc_auc), 4),
    "test_log_loss": round(float(log_loss(y_true, probs)), 4),
    "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    "test_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
}
spark.stop()

# 3. Загружаем метрики Random Forest
with open(os.path.join(results_dir, 'rf_metrics.json')) as f:
    rf_metrics = json.load(f)

# 4. Формируем итоговую таблицу
comparison_data = [
    {
        "Модель": "Custom SGD LogReg",
        "Параметры": f"lr={sgd_model['lr']}, reg={sgd_model['reg']}, iters={sgd_model['iterations']}",
        "PR-AUC": sgd_metrics['pr_auc'],
        "ROC-AUC": sgd_metrics['roc_auc'],
        "Log Loss": sgd_metrics['log_loss'],
        "Точность": sgd_metrics['accuracy'],
        "Полнота": sgd_metrics['recall'],
        "Обучение, с": "N/A (подбор)",
        "Прогноз, с": "N/A"
    },
    {
        "Модель": "Spark MLlib LR",
        "Параметры": lr_metrics['parameters'],
        "PR-AUC": lr_metrics['test_pr_auc'],
        "ROC-AUC": lr_metrics['test_roc_auc'],
        "Log Loss": lr_metrics['test_log_loss'],
        "Точность": lr_metrics['test_accuracy'],
        "Полнота": lr_metrics['test_recall'],
        "Обучение, с": lr_metrics['train_time_seconds'],
        "Прогноз, с": lr_metrics['predict_time_seconds']
    },
    {
        "Модель": "Random Forest",
        "Параметры": f"trees={rf_metrics['numTrees']}, depth={rf_metrics['maxDepth']}, subset={rf_metrics['featureSubsetStrategy']}",
        "PR-AUC": rf_metrics['test_pr_auc'],
        "ROC-AUC": rf_metrics['test_roc_auc'],
        "Log Loss": rf_metrics['test_log_loss'],
        "Точность": rf_metrics['test_accuracy'],
        "Полнота": rf_metrics['test_recall'],
        "Обучение, с": rf_metrics['train_time_seconds'],
        "Прогноз, с": rf_metrics['predict_time_seconds']
    }
]

df_comp = pd.DataFrame(comparison_data)
print("\n" + "="*90)
print("ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ МОДЕЛЕЙ (Тестовая выборка)")
print("="*90)
print(df_comp.to_string(index=False))
print("="*90)

df_comp.to_csv(os.path.join(results_dir, 'final_comparison.csv'), index=False)
print("\n✅ Таблица сохранена: results/final_comparison.csv")
