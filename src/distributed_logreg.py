"""
Распределённая логистическая регрессия через SGD на PySpark.
Реализует полный цикл: инициализация, broadcast, локальные градиенты,
объединение, L2-регуляризация, early stopping.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import yaml
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from sklearn.preprocessing import StandardScaler


# ============================================================
# Численно устойчивые функции
# ============================================================

def sigmoid(z):
    """Численно устойчивая сигмоида."""
    z = np.clip(z, -500, 500)
    return np.where(z >= 0,
                    1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def log_loss_stable(y, p):
    """Численно устойчивая логарифмическая потеря."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# ============================================================
# Функции для работы с RDD
# ============================================================

def compute_partition_stats(partition, w_broadcast, b_broadcast, reg):
    """
    Локальное накопление на разделе:
    - sum_grad_w: сумма градиентов по весам (размер d)
    - sum_grad_b: сумма градиентов по смещению (скаляр)
    - sum_loss: сумма потерь (скаляр)
    - count: число объектов (скаляр)
    
    ВАЖНО: возвращает только агрегаты размера O(d), а не построчные градиенты!
    """
    w = w_broadcast.value
    b = b_broadcast.value
    
    sum_grad_w = np.zeros(len(w))
    sum_grad_b = 0.0
    sum_loss = 0.0
    count = 0
    
    for row in partition:
        # row: (label, features_list)
        y = row[0]
        x = np.array(row[1])
        
        # Предсказание
        logit = np.dot(w, x) + b
        p = sigmoid(logit).item() if np.isscalar(sigmoid(logit)) else float(sigmoid(logit))
        
        # Потеря (без регуляризации, её добавим на драйвере)
        p_clipped = max(1e-15, min(1 - 1e-15, p))
        loss = -(y * np.log(p_clipped) + (1 - y) * np.log(1 - p_clipped))
        
        # Градиент
        error = p - y
        sum_grad_w += error * x
        sum_grad_b += error
        sum_loss += loss
        count += 1
    
    yield (sum_grad_w, sum_grad_b, sum_loss, count)


def merge_partition_stats(stats_list):
    """Объединение частичных статистик с нескольких разделов."""
    total_grad_w = None
    total_grad_b = 0.0
    total_loss = 0.0
    total_count = 0
    
    for grad_w, grad_b, loss, count in stats_list:
        if total_grad_w is None:
            total_grad_w = grad_w.copy()
        else:
            total_grad_w += grad_w
        total_grad_b += grad_b
        total_loss += loss
        total_count += count
    
    return [(total_grad_w, total_grad_b, total_loss, total_count)]


def compute_pr_auc(predictions_with_labels):
    """
    Вычисление PR-AUC по предсказаниям и меткам.
    predictions_with_labels: список (label, probability)
    """
    from sklearn.metrics import average_precision_score
    if len(predictions_with_labels) == 0:
        return 0.0
    labels = np.array([x[0] for x in predictions_with_labels])
    probs = np.array([x[1] for x in predictions_with_labels])
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.0
    return float(average_precision_score(labels, probs))


# ============================================================
# Основной цикл обучения
# ============================================================

def train_logreg(train_df, val_df, feature_cols, label_col,
                 lr=0.1, reg=0.01, max_iter=100, patience=5,
                 seed=42, n_partitions=8):
    """
    Обучение распределённой логистической регрессии через SGD.
    
    Args:
        train_df: Spark DataFrame с обучающими данными
        val_df: Spark DataFrame с валидационными данными
        feature_cols: список имён признаков
        label_col: имя столбца с меткой
        lr: шаг обучения
        reg: коэффициент L2-регуляризации
        max_iter: максимум итераций
        patience: число шагов без улучшения для early stopping
        seed: начальное значение генератора
        n_partitions: число разделов
    
    Returns:
        w: веса (numpy array)
        b: смещение (float)
        history: список словарей с метриками
        stop_reason: причина остановки
    """
    d = len(feature_cols)
    
    # Инициализация параметров нулями
    rng = np.random.RandomState(seed)
    w = np.zeros(d)
    b = 0.0
    
    # Подготовка RDD: (label, features_list)
    # Репартиционируем для равномерной загрузки
    train_rdd = train_df.select(label_col, *feature_cols) \
        .rdd.map(lambda row: (float(row[label_col]), [float(row[c]) for c in feature_cols])) \
        .repartition(n_partitions) \
        .cache()
    
    val_rdd = val_df.select(label_col, *feature_cols) \
        .rdd.map(lambda row: (float(row[label_col]), [float(row[c]) for c in feature_cols])) \
        .repartition(max(1, n_partitions // 4)) \
        .cache()
    
    n_train = train_rdd.count()
    n_val = val_rdd.count()
    print(f"  Train: {n_train:,} строк, Val: {n_val:,} строк")
    print(f"  Параметры: lr={lr}, reg={reg}, max_iter={max_iter}, patience={patience}")
    
    history = []
    best_val_loss = float('inf')
    best_w = w.copy()
    best_b = b
    no_improve_count = 0
    stop_reason = "max_iter"
    
    w_broadcast = None
    b_broadcast = None
    
    for iteration in range(1, max_iter + 1):
        iter_start = time.time()
        
        # 1. Широковещательная передача текущих параметров
        if w_broadcast is not None:
            w_broadcast.unpersist()
        if b_broadcast is not None:
            b_broadcast.unpersist()
        w_broadcast = train_rdd.context.broadcast(w)
        b_broadcast = train_rdd.context.broadcast(b)
        
        # 2. Локальное накопление на каждом разделе
        # mapPartitions возвращает по одному агрегату на раздел
        partition_stats = train_rdd.mapPartitions(
            lambda partition: compute_partition_stats(partition, w_broadcast, b_broadcast, reg)
        )
        
        # 3. Объединение всех частичных статистик на драйвере
        # Это O(n_partitions * d), а не O(N * d)!
        all_stats = partition_stats.collect()
        
        # Суммируем по всем разделам
        total_grad_w = np.zeros(d)
        total_grad_b = 0.0
        total_loss = 0.0
        total_count = 0
        
        for grad_w, grad_b, loss, count in all_stats:
            total_grad_w += grad_w
            total_grad_b += grad_b
            total_loss += loss
            total_count += count
        
        # Проверка корректности
        if total_count != n_train:
            raise ValueError(f"Сумма count ({total_count}) != n_train ({n_train})")
        
        # 4. Нормировка градиентов по числу объектов
        avg_grad_w = total_grad_w / total_count
        avg_grad_b = total_grad_b / total_count
        avg_loss = total_loss / total_count
        
        # 5. Добавляем L2-регуляризацию к градиенту весов (НЕ к смещению!)
        grad_w_reg = avg_grad_w + reg * w
        
        # 6. Проверка на NaN/Inf
        if np.any(np.isnan(grad_w_reg)) or np.any(np.isinf(grad_w_reg)) or \
           np.isnan(grad_w_reg).any() or np.isinf(grad_w_reg).any():
            stop_reason = f"NaN/Inf detected at iteration {iteration}"
            print(f"  ❌ {stop_reason}")
            break
        
        # 7. Обновление параметров
        w_new = w - lr * grad_w_reg
        b_new = b - lr * avg_grad_b
        
        # Проверка на NaN/Inf в новых параметрах
        if np.any(np.isnan(w_new)) or np.any(np.isinf(w_new)) or \
           np.isnan(b_new) or np.isinf(b_new):
            stop_reason = f"NaN/Inf in parameters at iteration {iteration}"
            print(f"  ❌ {stop_reason}")
            break
        
        w = w_new
        b = b_new
        
        # 8. Вычисление train_loss с регуляризацией
        train_loss = avg_loss + 0.5 * reg * np.sum(w ** 2)
        
        # 9. Вычисление validation loss и PR-AUC
        # Обновляем broadcast для валидации
        w_broadcast_val = val_rdd.context.broadcast(w)
        b_broadcast_val = val_rdd.context.broadcast(b)
        
        def compute_val_stats(partition):
            w_val = w_broadcast_val.value
            b_val = b_broadcast_val.value
            sum_loss = 0.0
            count = 0
            preds = []
            for row in partition:
                y = row[0]
                x = np.array(row[1])
                logit = np.dot(w_val, x) + b_val
                p = sigmoid(logit).item() if np.isscalar(sigmoid(logit)) else float(sigmoid(logit))
                p_clipped = max(1e-15, min(1 - 1e-15, p))
                loss = -(y * np.log(p_clipped) + (1 - y) * np.log(1 - p_clipped))
                sum_loss += loss
                count += 1
                preds.append((y, p))
            yield (sum_loss, count, preds)
        
        val_stats = val_rdd.mapPartitions(compute_val_stats).collect()
        
        val_loss_sum = sum(s[0] for s in val_stats)
        val_count = sum(s[1] for s in val_stats)
        val_loss = val_loss_sum / val_count + 0.5 * reg * np.sum(w ** 2)
        
        # Собираем предсказания для PR-AUC (это допустимо — это не исходные строки!)
        all_preds = []
        for _, _, preds in val_stats:
            all_preds.extend(preds)
        pr_auc = compute_pr_auc(all_preds)
        
        elapsed = time.time() - iter_start
        
        history.append({
            'iteration': iteration,
            'train_loss': float(train_loss),
            'validation_loss': float(val_loss),
            'PR-AUC': float(pr_auc),
            'elapsed_seconds': float(elapsed)
        })
        
        print(f"  Iter {iteration:3d}: train_loss={train_loss:.4f}, "
              f"val_loss={val_loss:.4f}, PR-AUC={pr_auc:.4f}, time={elapsed:.2f}s")
        
        # 10. Early stopping
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_w = w.copy()
            best_b = b
            no_improve_count = 0
        else:
            no_improve_count += 1
        
        if no_improve_count >= patience:
            stop_reason = f"early_stopping (no improvement for {patience} iters)"
            print(f"  ✅ Early stopping на итерации {iteration}")
            break
        
        # Освобождаем broadcast для валидации
        w_broadcast_val.unpersist()
        b_broadcast_val.unpersist()
    
    # Освобождаем RDD
    train_rdd.unpersist()
    val_rdd.unpersist()
    if w_broadcast is not None:
        w_broadcast.unpersist()
    if b_broadcast is not None:
        b_broadcast.unpersist()
    
    # Возвращаем лучшие параметры (если был early stopping)
    if stop_reason.startswith("early_stopping"):
        w = best_w
        b = best_b
    
    return w, b, history, stop_reason


# ============================================================
# Предсказания
# ============================================================

def predict(df, w, b, feature_cols):
    """Вычисление вероятностей для DataFrame."""
    w_broadcast = df.rdd.context.broadcast(w)
    b_broadcast = df.rdd.context.broadcast(b)
    
    def compute_probs(partition):
        w_val = w_broadcast.value
        b_val = b_broadcast.value
        for row in partition:
            x = np.array([float(row[c]) for c in feature_cols])
            logit = np.dot(w_val, x) + b_val
            p = sigmoid(logit).item() if np.isscalar(sigmoid(logit)) else float(sigmoid(logit))
            yield (row['id'], float(row['label']), float(p))
    
    pred_rdd = df.rdd.mapPartitions(compute_probs)
    pred_df = pred_rdd.toDF(['id', 'label', 'probability'])
    
    w_broadcast.unpersist()
    b_broadcast.unpersist()
    return pred_df


# ============================================================
# Основная функция
# ============================================================

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    spark = SparkSession.builder \
        .appName("DZ6_LogReg_SGD") \
        .master("local[8]") \
        .config("spark.driver.memory", "6g") \
        .config("spark.sql.shuffle.partitions", "32") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    
    # Чтение данных
    print("Чтение данных...")
    train_df = spark.read.parquet(os.path.join(base_dir, 'data', 'train.parquet'))
    val_df = spark.read.parquet(os.path.join(base_dir, 'data', 'val.parquet'))
    
    feature_cols = [c for c in train_df.columns if c not in ['id', 'label']]
    label_col = 'label'
    
    print(f"Признаки: {feature_cols}")
    
    # ============================================================
    # Масштабирование признаков (StandardScaler)
    # ВАЖНО: fit только на train, transform — на всех частях!
    # ============================================================
    print("\n🔧 Масштабирование признаков...")
    train_pd = train_df.select(feature_cols).toPandas()
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_pd)
    
    # Применяем те же параметры к val и test
    val_pd = val_df.select(feature_cols).toPandas()
    val_scaled = scaler.transform(val_pd)
    
    # Сохраняем параметры скейлера
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'feature_cols': feature_cols
    }
    import json
    with open(os.path.join(results_dir, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=2)
    
    # Перезаписываем DataFrame с масштабированными данными
    # Используем Spark для сохранения распределённости
    from pyspark.sql.types import StructType, StructField, DoubleType, LongType
    
    def make_scaled_df(spark, original_df, scaled_array, feature_cols):
        """Создаёт Spark DataFrame с масштабированными признаками."""
        # Добавляем масштабированные колонки к оригинальному DF
        # Используем map для эффективности
        original_pd = original_df.toPandas()
        for i, col_name in enumerate(feature_cols):
            original_pd[col_name] = scaled_array[:, i]
        return spark.createDataFrame(original_pd)
    
    train_df = make_scaled_df(spark, train_df, train_scaled, feature_cols)
    val_df = make_scaled_df(spark, val_df, val_scaled, feature_cols)
    
    print("✅ Масштабирование завершено")
    print(f"   Пример mean: {scaler.mean_[:3].round(3)}")
    print(f"   Пример std:  {scaler.scale_[:3].round(3)}")
    
    # ============================================================
    # Исследование шага обучения и регуляризации
    # ============================================================
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Сетка: 3 значения lr × 2 значения reg = 6 конфигураций
    learning_rates = [0.01, 0.05, 0.1]
    regularizations = [0.001, 0.01]
    
    experiments = []
    best_config = None
    best_pr_auc = -1.0
    best_history = None
    
    for lr in learning_rates:
        for reg in regularizations:
            print(f"\n{'='*60}")
            print(f"Эксперимент: lr={lr}, reg={reg}")
            print(f"{'='*60}")
            
            start_time = time.time()
            w, b, history, stop_reason = train_logreg(
                train_df, val_df, feature_cols, label_col,
                lr=lr, reg=reg, max_iter=50, patience=7,
                seed=42, n_partitions=8
            )
            total_time = time.time() - start_time
            
            # Финальные метрики
            final_metrics = history[-1] if history else {}
            
            experiments.append({
                'lr': lr,
                'reg': reg,
                'final_train_loss': final_metrics.get('train_loss'),
                'final_val_loss': final_metrics.get('validation_loss'),
                'final_pr_auc': final_metrics.get('PR-AUC'),
                'iterations': len(history),
                'total_time_s': round(total_time, 2),
                'stop_reason': stop_reason
            })
            
            # Сохраняем лучшую конфигурацию
            if final_metrics.get('PR-AUC', 0) > best_pr_auc:
                best_pr_auc = final_metrics.get('PR-AUC', 0)
                best_config = {'lr': lr, 'reg': reg, 'w': w, 'b': b}
                best_history = history
                best_stop_reason = stop_reason
    
    # Сохраняем результаты экспериментов
    exp_df = pd.DataFrame(experiments)
    exp_df.to_csv(os.path.join(results_dir, 'raw_measurements.csv'), index=False)
    print("\n📊 Результаты всех экспериментов:")
    print(exp_df.to_string(index=False))
    
    # ============================================================
    # Кривая обучения для лучшей конфигурации
    # ============================================================
    if best_history:
        print(f"\n🏆 Лучшая конфигурация: lr={best_config['lr']}, reg={best_config['reg']}")
        print(f"   PR-AUC = {best_pr_auc:.4f}")
        print(f"   Причина остановки: {best_stop_reason}")
        
        history_df = pd.DataFrame(best_history)
        history_df.to_csv(os.path.join(results_dir, 'learning_curve.csv'), index=False)
        
        # Сохраняем лучшие веса
        best_model = {
            'w': best_config['w'].tolist(),
            'b': float(best_config['b']),
            'lr': best_config['lr'],
            'reg': best_config['reg'],
            'feature_cols': feature_cols,
            'final_pr_auc': best_pr_auc,
            'stop_reason': best_stop_reason
        }
        with open(os.path.join(results_dir, 'best_logreg_model.json'), 'w') as f:
            json.dump(best_model, f, indent=2)
        
        # Предсказания на тестовой части (с масштабированием!)
        test_df = spark.read.parquet(os.path.join(base_dir, 'data', 'test.parquet'))
        test_pd = test_df.select(feature_cols).toPandas()
        test_scaled = scaler.transform(test_pd)
        test_df = make_scaled_df(spark, test_df, test_scaled, feature_cols)
        print("\nВычисление предсказаний на тестовой части...")
        pred_df = predict(test_df, best_config['w'], best_config['b'], feature_cols)
        pred_df.write.parquet(os.path.join(results_dir, 'logreg_predictions.parquet'), mode='overwrite')
        print(f"✅ Предсказания сохранены: results/logreg_predictions.parquet")
    
    print("\n🎉 Обучение завершено!")
    spark.stop()


if __name__ == '__main__':
    main()
