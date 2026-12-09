"""
Автоматические тесты для распределенной логистической регрессии (Задание 2).
"""
import os
import sys
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression as SparkLR

# Добавляем src в путь для драйвера
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from distributed_logreg_light import sigmoid, compute_partition_stats, compute_pr_auc

# ============================================================
# ФИКСТУРЫ
# ============================================================

@pytest.fixture(scope="module")
def spark():
    spark = SparkSession.builder \
        .appName("DZ6_LogReg_Tests") \
        .master("local[2]") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    
    # 🔥 КРИТИЧЕСКИ ВАЖНО: Передаем файл с логикой на все executors
    logreg_file = os.path.join(SRC_DIR, 'distributed_logreg_light.py')
    if os.path.exists(logreg_file):
        spark.sparkContext.addPyFile(logreg_file)
    
    yield spark
    spark.stop()

@pytest.fixture(scope="module")
def small_dataset(spark):
    """Малый набор данных для тестов градиентов и шага SGD."""
    data = [
        (1, [0.5, 1.0]),
        (1, [0.6, 1.2]),
        (0, [-0.5, -1.0]),
        (0, [-0.6, -1.2]),
        (1, [0.4, 0.9]),
        (0, [-0.4, -0.9]),
    ]
    df = spark.createDataFrame(data, ["label", "features"])
    return df

@pytest.fixture(scope="module")
def split_datasets(spark):
    """Наборы для проверки отсутствия утечки данных."""
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    train = spark.read.parquet(os.path.join(base_dir, 'train.parquet')).select("id")
    val = spark.read.parquet(os.path.join(base_dir, 'val.parquet')).select("id")
    test = spark.read.parquet(os.path.join(base_dir, 'test.parquet')).select("id")
    return train, val, test


# ============================================================
# ТЕСТ 1: Сигмоида на больших аргументах
# ============================================================
def test_sigmoid_extreme_values():
    """Сигмоида должна быть численно устойчивой и не давать NaN/Inf."""
    assert np.isclose(sigmoid(1000), 1.0, atol=1e-10)
    assert np.isclose(sigmoid(-1000), 0.0, atol=1e-10)
    assert np.isclose(sigmoid(0), 0.5, atol=1e-10)
    assert not np.any(np.isnan(sigmoid(np.array([1000, -1000, 0]))))
    assert not np.any(np.isinf(sigmoid(np.array([1000, -1000, 0]))))


# ============================================================
# ТЕСТ 2: Градиент через конечные разности
# ============================================================
def test_gradient_finite_difference(small_dataset):
    """Градиент, вычисленный аналитически, должен совпадать с численным."""
    X = np.array(small_dataset.select("features").toPandas()["features"].tolist())
    y = np.array(small_dataset.select("label").toPandas()["label"].tolist())
    
    w = np.array([0.1, -0.2])
    b = 0.0
    eps = 1e-5
    
    # Аналитический градиент по w[0]
    p = sigmoid(np.dot(X, w) + b)
    grad_w0_analytic = np.mean((p - y) * X[:, 0])
    
    # Численный градиент по w[0]
    w_plus = w.copy(); w_plus[0] += eps
    w_minus = w.copy(); w_minus[0] -= eps
    loss_plus = -np.mean(y * np.log(sigmoid(np.dot(X, w_plus) + b) + 1e-15) + (1 - y) * np.log(1 - sigmoid(np.dot(X, w_plus) + b) + 1e-15))
    loss_minus = -np.mean(y * np.log(sigmoid(np.dot(X, w_minus) + b) + 1e-15) + (1 - y) * np.log(1 - sigmoid(np.dot(X, w_minus) + b) + 1e-15))
    grad_w0_numeric = (loss_plus - loss_minus) / (2 * eps)
    
    assert np.isclose(grad_w0_analytic, grad_w0_numeric, atol=1e-4), f"Analytic: {grad_w0_analytic}, Numeric: {grad_w0_numeric}"


# ============================================================
# ТЕСТ 3: Один шаг SGD снижает функцию потерь
# ============================================================
def test_one_step_sgd_reduces_loss(small_dataset):
    """Один шаг SGD с подходящим lr должен уменьшить loss."""
    X = np.array(small_dataset.select("features").toPandas()["features"].tolist())
    y = np.array(small_dataset.select("label").toPandas()["label"].tolist())
    
    w = np.array([0.0, 0.0])
    b = 0.0
    lr = 0.5
    
    p = sigmoid(np.dot(X, w) + b)
    loss_before = -np.mean(y * np.log(p + 1e-15) + (1 - y) * np.log(1 - p + 1e-15))
    
    grad_w = np.mean((p - y)[:, np.newaxis] * X, axis=0)
    grad_b = np.mean(p - y)
    
    w_new = w - lr * grad_w
    b_new = b - lr * grad_b
    
    p_new = sigmoid(np.dot(X, w_new) + b_new)
    loss_after = -np.mean(y * np.log(p_new + 1e-15) + (1 - y) * np.log(1 - p_new + 1e-15))
    
    assert loss_after < loss_before, f"Loss did not decrease: {loss_before} -> {loss_after}"


# ============================================================
# ТЕСТ 4: Объединение частичных градиентов совпадает с пакетной суммой
# ============================================================
def test_aggregated_gradients_match_batch(spark, small_dataset):
    """Сумма градиентов по партициям должна равняться градиенту по всему батчу."""
    rdd = small_dataset.rdd.map(lambda row: (float(row.label), np.array(row.features)))
    
    w = np.array([0.1, -0.2])
    b = 0.0
    reg = 0.0
    
    w_bc = spark.sparkContext.broadcast(w)
    b_bc = spark.sparkContext.broadcast(b)
    
    # Частичные градиенты
    part_stats = rdd.mapPartitions(lambda p: compute_partition_stats(p, w_bc, b_bc, reg)).collect()
    
    total_grad_w = np.zeros(2)
    total_grad_b = 0.0
    total_count = 0
    for gw, gb, loss, cnt in part_stats:
        total_grad_w += gw
        total_grad_b += gb
        total_count += cnt
        
    avg_grad_w = total_grad_w / total_count
    avg_grad_b = total_grad_b / total_count
    
    # Пакетный градиент
    X = np.array(small_dataset.select("features").toPandas()["features"].tolist())
    y = np.array(small_dataset.select("label").toPandas()["label"].tolist())
    p = sigmoid(np.dot(X, w) + b)
    batch_grad_w = np.mean((p - y)[:, np.newaxis] * X, axis=0)
    batch_grad_b = np.mean(p - y)
    
    assert np.allclose(avg_grad_w, batch_grad_w, atol=1e-10)
    assert np.isclose(avg_grad_b, batch_grad_b, atol=1e-10)
    
    w_bc.unpersist()
    b_bc.unpersist()


# ============================================================
# ТЕСТ 5: Воспроизводимость разбиения и инициализации
# ============================================================
def test_reproducibility(spark):
    """Одинаковый seed должен давать одинаковые результаты."""
    from distributed_logreg_light import train_logreg, prepare_rdds
    
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    train_df = spark.read.parquet(os.path.join(base_dir, 'train.parquet')).limit(1000)
    val_df = spark.read.parquet(os.path.join(base_dir, 'val.parquet')).limit(200)
    
    feature_cols = [c for c in train_df.columns if c not in ['id', 'label']]
    
    # Первый запуск
    train_rdd1 = prepare_rdds(train_df, feature_cols, 'label', 4)
    val_rdd1 = prepare_rdds(val_df, feature_cols, 'label', 2)
    w1, b1, hist1, _ = train_logreg(train_rdd1, val_rdd1, 1000, 200, len(feature_cols), lr=0.1, reg=0.01, max_iter=3, seed=42)
    
    # Второй запуск с тем же seed
    train_rdd2 = prepare_rdds(train_df, feature_cols, 'label', 4)
    val_rdd2 = prepare_rdds(val_df, feature_cols, 'label', 2)
    w2, b2, hist2, _ = train_logreg(train_rdd2, val_rdd2, 1000, 200, len(feature_cols), lr=0.1, reg=0.01, max_iter=3, seed=42)
    
    assert np.allclose(w1, w2)
    assert np.isclose(b1, b2)
    assert hist1[-1]['validation_loss'] == hist2[-1]['validation_loss']
    
    train_rdd1.unpersist(); val_rdd1.unpersist()
    train_rdd2.unpersist(); val_rdd2.unpersist()


# ============================================================
# ТЕСТ 6: Отсутствие пересечения частей данных
# ============================================================
def test_no_data_leakage(split_datasets):
    """ID в train, val и test не должны пересекаться."""
    train, val, test = split_datasets
    
    train_ids = set(train.select("id").toPandas()["id"])
    val_ids = set(val.select("id").toPandas()["id"])
    test_ids = set(test.select("id").toPandas()["id"])
    
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0


# ============================================================
# ТЕСТ 7: Сравнение со Spark MLlib LogisticRegression
# ============================================================
def test_spark_mllib_comparison(spark):
    """Наша модель должна давать сопоставимые метрики и направление весов со Spark MLlib."""
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    train_df = spark.read.parquet(os.path.join(base_dir, 'train.parquet')).limit(5000)
    val_df = spark.read.parquet(os.path.join(base_dir, 'val.parquet')).limit(1000)
    test_df = spark.read.parquet(os.path.join(base_dir, 'test.parquet')).limit(1000)
    
    feature_cols = [c for c in train_df.columns if c not in ['id', 'label']]
    
    # Подготовка для Spark MLlib
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_vec", handleInvalid="keep")
    train_vec = assembler.transform(train_df)
    scaler = StandardScaler(inputCol="features_vec", outputCol="scaled_features", withStd=True, withMean=True)
    scaler_model = scaler.fit(train_vec)
    
    train_scaled = scaler_model.transform(train_vec)
    val_scaled = scaler_model.transform(assembler.transform(val_df))
    test_scaled = scaler_model.transform(assembler.transform(test_df))
    
    # Обучение Spark MLlib
    spark_lr = SparkLR(featuresCol="scaled_features", labelCol="label", maxIter=20, regParam=0.01, elasticNetParam=0.0)
    spark_model = spark_lr.fit(train_scaled)
    
    # Предсказания Spark MLlib
    spark_preds = spark_model.transform(test_scaled)
    spark_probs = np.array(spark_preds.select("probability").toPandas()["probability"].apply(lambda x: x[1]))
    spark_labels = np.array(spark_preds.select("label").toPandas()["label"])
    
    # Предсказания нашей модели (используем веса из best_logreg_model.json)
    import json
    model_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'best_logreg_model.json')
    with open(model_path) as f:
        custom_model = json.load(f)
    
    w = np.array(custom_model['w'])
    b = custom_model['b']
    
    custom_probs = []
    for row in test_scaled.select("scaled_features").toPandas()["scaled_features"]:
        x = np.array(row.toArray())
        p = float(sigmoid(np.dot(w, x) + b))
        custom_probs.append(p)
    custom_probs = np.array(custom_probs)
    custom_labels = spark_labels # те же метки
    
    # Сравнение метрик
    from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
    
    custom_pr = average_precision_score(custom_labels, custom_probs)
    spark_pr = average_precision_score(spark_labels, spark_probs)
    
    custom_roc = roc_auc_score(custom_labels, custom_probs)
    spark_roc = roc_auc_score(spark_labels, spark_probs)
    
    # Метрики должны быть сопоставимы (разница не более 0.05 из-за разных оптимизаторов и регуляризации)
    assert abs(custom_pr - spark_pr) < 0.05, f"PR-AUC diff too large: custom={custom_pr:.4f}, spark={spark_pr:.4f}"
    assert abs(custom_roc - spark_roc) < 0.05, f"ROC-AUC diff too large: custom={custom_roc:.4f}, spark={spark_roc:.4f}"
    
    # Направление весов (знаки) должно совпадать для основных признаков
    spark_coeffs = spark_model.coefficients.toArray()
    # Проверяем, что знаки совпадают хотя бы для 6 из 8 признаков
    same_sign_count = sum(1 for cw, sw in zip(w, spark_coeffs) if np.sign(cw) == np.sign(sw) or (abs(cw) < 0.01 and abs(sw) < 0.01))
    assert same_sign_count >= 6, f"Too many sign mismatches: {same_sign_count}/8"
