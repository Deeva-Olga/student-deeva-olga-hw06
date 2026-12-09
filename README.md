# ДЗ 6: Распределенное обучение моделей (Logistic Regression & Random Forest)

## Требования к окружению
- Python 3.12+
- PySpark 3.5.1, pandas, numpy, scikit-learn, pytest, pyyaml
- Локальный режим Spark (`local[4]`) с 4GB RAM для драйвера

## Команды запуска

### 1. Подготовка данных (10 млн строк)
```bash
cd homework_06
python src/generate_data.py
```
Результат: data/train.parquet, data/val.parquet, data/test.parquet, results/data_profile.json.
2. Запуск всех тестов (одной командой)
```bash
python -m pytest tests/test_logreg.py -v
```
Результат: 7 passed (проверка сигмоиды, градиентов, шага SGD, агрегации, воспроизводимости, отсутствия утечки данных и сравнения со Spark MLlib).
3. Обучение собственной логистической регрессии (SGD)
```bash
python src/train_logreg_scaled.py
```
Результат: results/raw_measurements.csv, results/learning_curve.csv, results/best_logreg_model.json, results/logreg_predictions.parquet.
4. Обучение Random Forest с подбором гиперпараметров
```bash
python src/train_random_forest.py
```
Результат: results/rf_cv_results.csv, results/rf_metrics.json, results/rf_details.json.
5. Генерация итогового отчета и таблицы сравнения
```bash
python src/generate_final_report.py
```
Результат: results/final_comparison.csv.

Оценка требуемых ресурсов
- Память: 4-6 GB RAM (достаточно для обработки 10 млн строк в режиме local[4]).
- Время: Генерация данных ~1 мин; SGD подбор ~5 мин; RF подбор и обучение ~4 мин.
- Диск: ~250 МБ для всех Parquet-файлов и результатов.
