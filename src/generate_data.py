"""
Генератор синтетических данных для ДЗ 6.
10 млн клиентов с 8 признаками и бинарной меткой churn.
Метка зависит от признаков нелинейно (логистическая функция).
"""
import numpy as np
import pandas as pd
import yaml
import os
import hashlib

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)

def generate_dataset(n_samples, seed):
    """Генерирует n_samples клиентов с 8 признаками."""
    rng = np.random.RandomState(seed)
    
    # Генерируем признаки
    data = {
        'monthly_charge': rng.normal(50, 20, n_samples).clip(5, 200),
        'total_minutes': rng.normal(500, 200, n_samples).clip(0, 2000),
        'data_usage_gb': rng.normal(10, 5, n_samples).clip(0, 50),
        'num_calls': rng.normal(30, 15, n_samples).clip(0, 200),
        'num_sms': rng.normal(50, 25, n_samples).clip(0, 300),
        'customer_service_calls': rng.poisson(2, n_samples).clip(0, 20),
        'tenure_months': rng.normal(24, 12, n_samples).clip(1, 120),
        'num_complaints': rng.poisson(1, n_samples).clip(0, 10),
    }
    df = pd.DataFrame(data)
    
    # Генерируем метку через логистическую функцию от признаков
    # Клиент уходит, если: высокий платёж, много жалоб, мало стаж, много обращений
    logits = (
        0.02 * (df['monthly_charge'] - 50) +
        0.3 * df['customer_service_calls'] +
        0.2 * df['num_complaints'] -
        0.03 * df['tenure_months'] -
        0.001 * df['total_minutes'] +
        rng.normal(0, 1, n_samples)  # шум
    )
    probs = 1 / (1 + np.exp(-logits))
    labels = (rng.random(n_samples) < probs).astype(int)
    df['label'] = labels
    
    # Стабильный идентификатор
    df['id'] = np.arange(n_samples)
    
    print(f"Доля класса 1 (churn): {labels.mean():.3f}")
    return df

def stable_split(df, train_ratio, val_ratio, test_ratio, seed):
    """Стабильное разбиение по id (один клиент в одной части)."""
    rng = np.random.RandomState(seed)
    n = len(df)
    indices = np.arange(n)
    rng.shuffle(indices)
    
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]

def compute_checksum(df):
    """SHA256 для проверки воспроизводимости."""
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(csv_bytes).hexdigest()

def main():
    config = load_config()
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    print(f"Генерация {config['n_samples']} клиентов...")
    df = generate_dataset(config['n_samples'], config['generator_seed'])
    
    # Сохраняем полный набор (Parquet для эффективности)
    full_path = os.path.join(base_dir, 'data', 'full_data.parquet')
    df.to_parquet(full_path, index=False)
    print(f"Полный набор сохранён: {full_path}")
    
    # Стабильное разбиение
    train_ratio = config['split']['train']
    val_ratio = config['split']['validation']
    test_ratio = config['split']['test']
    split_seed = config['split']['seed']
    
    train_df, val_df, test_df = stable_split(
        df, train_ratio, val_ratio, test_ratio, split_seed
    )
    
    # Сохраняем части
    for name, part_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        path = os.path.join(base_dir, 'data', f'{name}.parquet')
        part_df.to_parquet(path, index=False)
        pos_rate = part_df['label'].mean()
        print(f"  {name}: {len(part_df):,} строк, доля класса 1 = {pos_rate:.3f}")
    
    # Сохраняем контрольную сумму тестовой части
    test_checksum = compute_checksum(test_df.head(1000))
    checksum_path = os.path.join(base_dir, 'data', 'test_checksum.txt')
    with open(checksum_path, 'w') as f:
        f.write(test_checksum)
    print(f"SHA256 первых 1000 строк test: {test_checksum}")
    
    # Сохраняем профиль данных
    profile = {
        'n_samples': len(df),
        'n_features': 8,
        'churn_rate': float(df['label'].mean()),
        'split': {
            'train': len(train_df),
            'validation': len(val_df),
            'test': len(test_df),
        },
        'generator_seed': config['generator_seed'],
        'split_seed': split_seed,
        'schema_version': config['schema_version'],
    }
    profile_path = os.path.join(base_dir, 'results', 'data_profile.json')
    os.makedirs(os.path.dirname(profile_path), exist_ok=True)
    import json
    with open(profile_path, 'w') as f:
        json.dump(profile, f, indent=2)
    
    print("\n✅ Генерация завершена!")

if __name__ == '__main__':
    main()
