"""
Обучение и подбор гиперпараметров Random Forest с помощью Spark MLlib.
"""
import os
import time
import json
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from sklearn.metrics import log_loss, precision_score, recall_score, accuracy_score, confusion_matrix

def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    spark = SparkSession.builder \
        .appName("DZ6_RandomForest") \
        .master("local[4]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "8") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    
    print("1. Чтение данных...")
    train_df = spark.read.parquet(os.path.join(base_dir, 'data', 'train.parquet'))
    val_df = spark.read.parquet(os.path.join(base_dir, 'data', 'val.parquet'))
    test_df = spark.read.parquet(os.path.join(base_dir, 'data', 'test.parquet'))
    
    feature_cols = [c for c in train_df.columns if c not in ['id', 'label']]
    
    # Для RF масштабирование не требуется, используем сырые признаки
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="keep")
    train_vec = assembler.transform(train_df).select("id", "label", "features")
    test_vec = assembler.transform(test_df).select("id", "label", "features")
    
    print("2. Настройка сетки гиперпараметров...")
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=42)
    
    # Ограниченная сетка (требование задания)
    param_grid = ParamGridBuilder() \
        .addGrid(rf.numTrees, [10, 20]) \
        .addGrid(rf.maxDepth, [5, 10]) \
        .addGrid(rf.maxBins, [32]) \
        .addGrid(rf.featureSubsetStrategy, ["sqrt", "onethird"]) \
        .build()
    
    # Основная метрика: PR-AUC
    evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    
    # Для ускорения подбора используем 30% обучающей выборки
    print("   Используем 30% обучающей выборки для кросс-валидации (ускорение)...")
    train_sample = train_vec.sample(False, 0.3, seed=42)
    
    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2
    )
    
    print("3. Запуск подбора гиперпараметров (CrossValidator)...")
    start_cv = time.time()
    cv_model = cv.fit(train_sample)
    cv_time = time.time() - start_cv
    print(f"   Подбор завершен за {cv_time:.2f} сек")
    
    # 🔥 ПРАВИЛЬНОЕ получение параметров лучшей модели через extractParamMap
    best_model = cv_model.bestModel
    best_params = best_model.extractParamMap()
    
    best_num_trees = best_params[rf.numTrees]
    best_max_depth = best_params[rf.maxDepth]
    best_max_bins = best_params[rf.maxBins]
    best_subset_strategy = best_params[rf.featureSubsetStrategy]
    
    print(f"   Лучшие параметры: numTrees={best_num_trees}, maxDepth={best_max_depth}")
    print(f"   maxBins={best_max_bins}, featureSubsetStrategy={best_subset_strategy}")
    
    # Сохраняем результаты CV
    cv_results = []
    for params, metric in zip(cv_model.getEstimatorParamMaps(), cv_model.avgMetrics):
        cv_results.append({
            "numTrees": params[rf.numTrees],
            "maxDepth": params[rf.maxDepth],
            "maxBins": params[rf.maxBins],
            "featureSubsetStrategy": params[rf.featureSubsetStrategy],
            "avg_pr_auc": float(metric)
        })
    
    pd.DataFrame(cv_results).to_csv(os.path.join(results_dir, 'rf_cv_results.csv'), index=False)
    print("   Результаты CV сохранены: results/rf_cv_results.csv")
    
    # 4. Финальное обучение на всей обучающей выборке с лучшими параметрами
    print("4. Финальное обучение на полной обучающей выборке...")
    final_rf = RandomForestClassifier(
        featuresCol="features", labelCol="label", seed=42,
        numTrees=best_num_trees,
        maxDepth=best_max_depth,
        maxBins=best_max_bins,
        featureSubsetStrategy=best_subset_strategy,
        subsamplingRate=0.8  # Фиксированное значение
    )
    
    start_train = time.time()
    final_model = final_rf.fit(train_vec)
    train_time = time.time() - start_train
    print(f"   Финальное обучение завершено за {train_time:.2f} сек")
    
    # 5. Оценка на тестовой выборке
    print("5. Оценка на тестовой выборке...")
    start_pred = time.time()
    predictions = final_model.transform(test_vec)
    pred_time = time.time() - start_pred
    print(f"   Предсказание на тесте завершено за {pred_time:.2f} сек")
    
    # Метрики Spark
    test_pr_auc = evaluator.evaluate(predictions)
    roc_evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    test_roc_auc = roc_evaluator.evaluate(predictions)
    
    # Метрики sklearn для log_loss, precision, recall при threshold=0.5
    pred_pdf = predictions.select("label", "probability").toPandas()
    y_true = pred_pdf["label"].values
    probs = pred_pdf["probability"].apply(lambda x: x[1]).values
    
    threshold = 0.5
    y_pred = (probs >= threshold).astype(int)
    
    metrics = {
        "model": "random_forest",
        "numTrees": int(best_num_trees),
        "maxDepth": int(best_max_depth),
        "maxBins": int(best_max_bins),
        "featureSubsetStrategy": str(best_subset_strategy),
        "subsamplingRate": 0.8,
        "cv_time_seconds": round(cv_time, 2),
        "train_time_seconds": round(train_time, 2),
        "predict_time_seconds": round(pred_time, 2),
        "test_pr_auc": round(float(test_pr_auc), 4),
        "test_roc_auc": round(float(test_roc_auc), 4),
        "test_log_loss": round(float(log_loss(y_true, probs)), 4),
        "threshold": threshold,
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    
    with open(os.path.join(results_dir, 'rf_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
        
    # Важности признаков
    importances = final_model.featureImportances.toArray().tolist()
    feature_importances = {col: float(imp) for col, imp in zip(feature_cols, importances)}
    
    rf_details = {
        "parameters": {
            "numTrees": metrics["numTrees"],
            "maxDepth": metrics["maxDepth"],
            "maxBins": metrics["maxBins"],
            "featureSubsetStrategy": metrics["featureSubsetStrategy"],
            "subsamplingRate": metrics["subsamplingRate"]
        },
        "feature_importances": feature_importances,
        "caveat": "Важности признаков могут быть смещены, если признаки коррелируют между собой или имеют разный масштаб/число категорий."
    }
    
    with open(os.path.join(results_dir, 'rf_details.json'), 'w') as f:
        json.dump(rf_details, f, indent=2)
        
    print("\n🏆 Random Forest завершен!")
    print(f"   Test PR-AUC: {metrics['test_pr_auc']:.4f}")
    print(f"   Test ROC-AUC: {metrics['test_roc_auc']:.4f}")
    print(f"   Train time: {metrics['train_time_seconds']:.2f}s, Predict time: {metrics['predict_time_seconds']:.2f}s")
    print(f"   Важности признаков: {feature_importances}")
    
    spark.stop()

if __name__ == '__main__':
    main()
