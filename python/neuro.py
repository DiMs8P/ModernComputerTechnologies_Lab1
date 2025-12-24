import os
import json
import time
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

OUT_DIR = Path("grid_search_logs")
OUT_DIR.mkdir(exist_ok=True)
JSON_DIR = OUT_DIR / "run_json"
JSON_DIR.mkdir(exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

train_params = dict(
    adam_learning_rate = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
    batch_size = [16, 32, 64, 256],
    epochs = [100, 250, 500, 1000],
    shuffle = [True]
)

N_REPEATS = 2
SAVE_EVERY_MODEL = False
SAVE_BEST_PER_CONFIG = True
FIT_VERBOSE = 0

def read_single_bx_file(path):
    arr = np.loadtxt(path)
    y = arr[:, 1]
    return y

def read_single_p_file(path):
    arr = np.loadtxt(path)
    p = arr.reshape(-1)
    return p

b_dataset_dir = Path("../dataset_dima/gx")
p_dataset_dir = Path("../dataset_dima/end")

b_files = sorted(b_dataset_dir.glob("*.txt"))
p_files = sorted(p_dataset_dir.glob("*.txt"))

b_matrix, p_matrix = [], []

for f in b_files:
    b = read_single_bx_file(f)
    b_matrix.append(b)

for f in p_files:
    p = read_single_p_file(f)
    p_matrix.append(p)

b_matrix = np.array(b_matrix)
p_matrix = np.array(p_matrix)

b, p = b_matrix[:1000], p_matrix[:1000]
b_val, p_val = b_matrix[1000:1200], p_matrix[1000:1200]

b_train, b_test, p_train, p_test = train_test_split(b, p, test_size=0.05, shuffle=False)

def build_model(input_dim, output_dim):
    K.clear_session()
    model = Sequential([
        tf.keras.Input(shape=(input_dim,)),
        BatchNormalization(),
        Dense(1024, activation='relu'),
        Dropout(0.3),
        Dense(512, activation='relu'),
        Dense(256, activation='relu'),
        Dense(output_dim)
    ])
    return model

def compute_metrics(y_true, y_pred):
    y_true_flat = y_true.reshape(len(y_true), -1)
    y_pred_flat = y_pred.reshape(len(y_pred), -1)
    rmse = math.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    return float(rmse), float(mae)

def serialize_for_json(obj):
    if isinstance(obj, dict):
        return {k: serialize_for_json(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [serialize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj

grid = list(ParameterGrid(train_params))
print(f"Total combinations: {len(grid)}")
summary_rows = []
global_best_val_loss = float("inf")
global_best_run = None

run_counter = 0
total_runs = len(grid) * N_REPEATS
start = time.time()
for cfg_idx, cfg in enumerate(grid):
    config = dict(cfg)
    best_val_for_config = float("inf")
    best_model_path_for_config = None

    for rep in range(N_REPEATS):
        run_counter += 1
        seed = 1000 + cfg_idx * 100 + rep
        print(f"[{run_counter}/{total_runs}] Config #{cfg_idx+1}/{len(grid)} - rep {rep+1}/{N_REPEATS} - seed {seed} - {config}")

        np.random.seed(seed)
        random.seed(seed)
        tf.random.set_seed(seed)

        input_dim = b_train.shape[1]
        output_dim = p_train.shape[1]
        model = build_model(input_dim, output_dim)

        optimizer = tf.keras.optimizers.Adam(learning_rate=config['adam_learning_rate'])
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

        es_patience = min(100, max(10, config['epochs'] // 5))
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=es_patience, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-7)
        ]

        t0 = time.time()
        history = model.fit(
            b_train, p_train,
            batch_size=config['batch_size'],
            epochs=config['epochs'],
            validation_data=(b_val, p_val),
            shuffle=config['shuffle'],
            callbacks=callbacks,
            verbose=FIT_VERBOSE
        )
        t1 = time.time()
        train_time = float(t1 - t0)

        p_pred_test = model.predict(b_test)
        test_rmse, test_mae = compute_metrics(p_test, p_pred_test)

        val_losses = history.history.get('val_loss', [])
        val_maes = history.history.get('val_mae', []) or history.history.get('val_mean_absolute_error', [])
        best_epoch = int(np.argmin(val_losses) + 1) if len(val_losses)>0 else None
        best_val_loss = float(np.min(val_losses)) if len(val_losses)>0 else None
        val_mae_at_best = float(val_maes[np.argmin(val_losses)]) if (len(val_maes)>0 and len(val_losses)>0) else None

        model_path = None
        if SAVE_EVERY_MODEL:
            model_path = MODELS_DIR / f"model_cfg{cfg_idx}_rep{rep}_seed{seed}.keras"
            model.save(model_path)

        if SAVE_BEST_PER_CONFIG and best_val_loss is not None and best_val_loss < best_val_for_config:
            best_val_for_config = best_val_loss
            model_path_cfg = MODELS_DIR / f"best_model_cfg{cfg_idx}.keras"
            model.save(model_path_cfg)
            best_model_path_for_config = str(model_path_cfg)

        if best_val_loss is not None and best_val_loss < global_best_val_loss:
            global_best_val_loss = best_val_loss
            global_best_run = {
                'config': config,
                'seed': seed,
                'best_val_loss': best_val_loss,
                'model_path': str(MODELS_DIR / f"global_best_model_cfg{cfg_idx}_rep{rep}_seed{seed}.keras")
            }
            model.save(global_best_run['model_path'])
            print(f"  -> New GLOBAL best val_loss = {global_best_val_loss:.6f}. Model saved to {global_best_run['model_path']}")

        run_log = {
            'cfg_index': int(cfg_idx),
            'config': config,
            'seed': int(seed),
            'rep': int(rep),
            'train_time_s': train_time,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'val_mae_at_best': val_mae_at_best,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'model_path': str(model_path) if model_path else None,
            'best_model_path_for_config': best_model_path_for_config
        }

        run_log['history'] = serialize_for_json(history.history)

        json_path = JSON_DIR / f"run_cfg{cfg_idx}_rep{rep}_seed{seed}.json"
        with open(json_path, "w") as f:
            json.dump(serialize_for_json(run_log), f, indent=2)

        summary_rows.append({
            'cfg_index': cfg_idx,
            'config_json': json.dumps(config),
            'seed': seed,
            'rep': rep,
            'best_val_loss': best_val_loss,
            'val_mae_at_best': val_mae_at_best,
            'best_epoch': best_epoch,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'train_time_s': train_time,
            'json_path': str(json_path),
            'model_path': run_log['model_path'],
            'best_model_path_for_config': run_log['best_model_path_for_config']
        })

        del model
        K.clear_session()

summary_df = pd.DataFrame(summary_rows)
summary_csv_path = OUT_DIR / "grid_search_summary.csv"
summary_df.to_csv(summary_csv_path, index=False)
print("Grid search finished. Summary saved to:", summary_csv_path)

if global_best_run is not None:
    print("Global best run:", global_best_run)

end = time.time()
elapsed = end - start
print(f"Прошло времени: {elapsed:.2f} секунд")
