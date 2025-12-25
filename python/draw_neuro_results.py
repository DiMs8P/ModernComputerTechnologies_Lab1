import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from sklearn.model_selection import train_test_split

def restore_json_summary_file(run_json_dir, out_dir):
    json_files = sorted(run_json_dir.glob("*.json"))

    rows = []
    histories = {}

    for jf in json_files:
        try:
            with open(jf, "r") as f:
                data = json.load(f)
        except Exception as e:
            print("Failed to load", jf, e)
            continue

        cfg_index = data.get("cfg_index", None)
        config = data.get("config", {}) or {}
        if isinstance(config, str):
            try:
                config = json.loads(config.replace("'", '"'))
            except Exception:
                pass

        lr = config.get("adam_learning_rate") or config.get("learning_rate") or config.get("lr")
        batch = config.get("batch_size") or config.get("batch")
        epochs_cfg = config.get("epochs")
        shuffle_cfg = config.get("shuffle")

        seed = data.get("seed")
        rep = data.get("rep")
        train_time_s = data.get("train_time_s")
        best_epoch = data.get("best_epoch")
        best_val_loss = data.get("best_val_loss")
        val_mae_at_best = data.get("val_mae_at_best") or (data.get("val_mae") and (data.get("val_mae")[best_epoch-1] if best_epoch and len(data.get("val_mae"))>=best_epoch else None))
        test_rmse = data.get("test_rmse")
        test_mae = data.get("test_mae")
        model_path = data.get("model_path") or data.get("best_model_path_for_config")

        history = data.get("history", {})

        run_id = f"cfg{cfg_index}_seed{seed}_rep{rep}"
        histories[run_id] = history

        rows.append({
            "run_id": run_id,
            "json_file": str(jf),
            "cfg_index": cfg_index,
            "adam_learning_rate": lr,
            "batch_size": batch,
            "epochs_cfg": epochs_cfg,
            "shuffle_cfg": shuffle_cfg,
            "seed": seed,
            "rep": rep,
            "train_time_s": train_time_s,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "val_mae_at_best": val_mae_at_best,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "model_path": model_path
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No valid run JSONs found or DataFrame is empty.")

    csv_out = out_dir / "grid_summary_restored.csv"
    df.to_csv(csv_out, index=False)
    print("Saved restored summary to", csv_out)
    return df, histories

def plot_effect_of_learning_rate_on_RMSE(df):
    plt.figure(figsize=(6,4))
    lr_stats = df.groupby('adam_learning_rate')['test_rmse'].agg(['mean','std']).reset_index().sort_values('adam_learning_rate')
    plt.errorbar(
        lr_stats['adam_learning_rate'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xscale('log')
    plt.xlabel('learning_rate')
    plt.ylabel('RMSE')
    plt.title('Влияние learning_rate на RMSE')
    plt.tight_layout()
    plt.show()

def plot_effect_of_batch_size_on_RMSE(df):
    plt.figure(figsize=(6,4))
    lr_stats = df.groupby('batch_size')['test_rmse'].agg(['mean','std']).reset_index().sort_values('batch_size')
    plt.errorbar(
        lr_stats['batch_size'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(lr_stats['batch_size'])
    plt.xlabel('batch_size')
    plt.ylabel('RMSE')
    plt.title('Влияние batch_size на RMSE')
    plt.tight_layout()
    plt.show()

def plot_effect_of_epochs_on_RMSE(df):
    plt.figure(figsize=(6,4))
    lr_stats = df.groupby('epochs_cfg')['test_rmse'].agg(['mean','std']).reset_index().sort_values('epochs_cfg')
    plt.errorbar(
        lr_stats['epochs_cfg'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(lr_stats['epochs_cfg'])
    plt.xlabel('epochs')
    plt.ylabel('RMSE')
    plt.title('Влияние epochs на RMSE')
    plt.tight_layout()
    plt.show()

def plot_effect_of_learning_rate_on_vall_loss(df):
    plt.figure(figsize=(6,4))
    lr_stats = df.groupby('adam_learning_rate')['best_val_loss'].agg(['mean','std']).reset_index().sort_values('adam_learning_rate')
    plt.errorbar(
        lr_stats['adam_learning_rate'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xscale('log')
    plt.xlabel('learning_rate')
    plt.ylabel('best_val_loss')
    plt.title('Влияние learning_rate на best_val_loss')
    plt.tight_layout()
    plt.show()

def plot_effect_of_batch_size_on_vall_loss(df):
    plt.figure(figsize=(6,4))
    lr_stats = df.groupby('batch_size')['best_val_loss'].agg(['mean','std']).reset_index().sort_values('batch_size')
    plt.errorbar(
        lr_stats['batch_size'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(lr_stats['batch_size'])
    plt.xlabel('batch_size')
    plt.ylabel('best_val_loss')
    plt.title('Влияние batch_size на best_val_loss')
    plt.tight_layout()
    plt.show()

def plot_effect_of_epochs_on_vall_loss(df):
    plt.figure(figsize=(6,4))

    lr_stats = (
        df.groupby('epochs_cfg')['best_val_loss']
          .agg(['mean','std'])
          .reset_index()
          .sort_values('epochs_cfg')
    )

    plt.errorbar(
        lr_stats['epochs_cfg'],
        lr_stats['mean'],
        yerr=lr_stats['std'],
        marker='o',
        linestyle='-',
        color='blue',
        ecolor='blue',
        elinewidth=0
    )

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(lr_stats['epochs_cfg'])

    plt.xlabel('epochs')
    plt.ylabel('best_val_loss')
    plt.title('Влияние epochs на best_val_loss')

    plt.tight_layout()
    plt.show()

def plot_effect_of_adam_learning_rate_and_batch_size_on_RMSE(df):
    pivot = (
        df.groupby(['adam_learning_rate', 'batch_size'])['test_rmse']
        .mean()
        .reset_index()
    )
    table = pivot.pivot(
        index='adam_learning_rate',
        columns='batch_size',
        values='test_rmse'
    )

    plt.figure(figsize=(11, 7))
    sns.set_theme(style='white')

    sns.heatmap(
        table,
        annot=True,
        fmt='.2f',
        cmap='magma',
        linewidths=0.4,
        linecolor='gray'
    )

    plt.xlabel('batch_size')
    plt.ylabel('learning_rate')
    plt.title('Влияние batch_size и learning_rate на RMSE')
    plt.tight_layout()
    plt.show()

def plot_effect_of_adam_learning_rate_and_batch_size_on_best_vall_loss(df):
    pivot = (
        df.groupby(['adam_learning_rate', 'batch_size'])['best_val_loss']
        .mean()
        .reset_index()
    )

    table = pivot.pivot(
        index='adam_learning_rate',
        columns='batch_size',
        values='best_val_loss'
    )

    plt.figure(figsize=(11, 7))
    sns.set_theme(style='whitegrid')

    sns.heatmap(
        table,
        annot=True,
        fmt='.2f',
        cmap='rocket',
        linewidths=0.5,
        linecolor='white'
    )

    plt.xlabel('batch_size')
    plt.ylabel('learning_rate')
    plt.title('Влияние batch_size и learning_rate на best_val_loss')
    plt.tight_layout()
    plt.show()

def plot_scatter_with_best_val_loss_vs_RMSE(df):
    plt.figure(figsize=(6,4))
    plt.scatter(df['best_val_loss'], df['test_rmse'], alpha=0.6)
    plt.xlabel('best_val_loss')
    plt.ylabel('RMSE')
    plt.title('Влияние best_val_loss на RMSE')
    plt.grid(True, ls='--', alpha=0.3)
    plt.tight_layout()
    plt.show()

def show_top_N_models_by_best_val_loss(top_n, df):
    agg = df.groupby(['cfg_index','adam_learning_rate', 'batch_size', 'epochs_cfg', 'shuffle_cfg']).agg(test_rmse_mean=('test_rmse','mean'),
                                        test_rmse_std=('test_rmse','std'),
                                        best_val_loss_mean=('best_val_loss','mean')).reset_index()
    agg_sorted = agg.sort_values('best_val_loss_mean', ascending=True)
    print(agg_sorted.head(top_n))

    top_cfgs = agg_sorted.head(top_n)['cfg_index'].tolist()
    return top_cfgs

def plot_learning_curves_for_top_N_models(top_n, df, histories, top_cfg_indexes):
    for cfg_index in top_cfg_indexes:
        runs_df = df[df['cfg_index'] == cfg_index].copy() 
        sel_row = runs_df.loc[runs_df['best_val_loss'].astype(float).idxmin()]
        run_id = sel_row.get('run_id')

        h = histories.get(run_id, {})

        loss = h.get('loss')
        val_loss = h.get('val_loss')

        epochs = range(1, max(len(loss), len(val_loss)) + 1)
        plt.figure(figsize=(8,3.5))
        if loss:
            plt.plot(range(1, len(loss)+1), loss, label='loss')
        if val_loss:
            plt.plot(range(1, len(val_loss)+1), val_loss, label='val_loss')
        plt.xlabel('epoch')
        plt.ylabel('val_loss')
        plt.title(f'Результаты обучения модели (run={run_id})')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

def plot_cells(title_name, x_edges, z_edges, data, cmap='viridis'):
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.set_xlim(0, 4500)
    ax.set_ylim(-1500, 0)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Z', fontsize=12)

    norm = plt.Normalize(vmin=np.min(data), vmax=np.max(data))
    cmap = LinearSegmentedColormap.from_list('mono_green', ['#e8f5e9', '#2e7d32'])

    for i in range(len(z_edges) - 1):
        for j in range(len(x_edges) - 1):
            x_center = (x_edges[j] + x_edges[j+1]) / 2
            z_center = (z_edges[i] + z_edges[i+1]) / 2
            value = data[i, j]

            rect = Rectangle(
                (x_edges[j], z_edges[i]),
                x_edges[j+1] - x_edges[j],
                z_edges[i+1] - z_edges[i],
                facecolor=cmap(norm(value)),
                edgecolor='black',
                linewidth=0.5
            )
            ax.add_patch(rect)

            ax.text(
                x_center, z_center, 
                f"{value:.2f}",
                ha='center', va='center',
                fontsize=10,
                color='black' if norm(value) < 0.5 else 'white'
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Значения', shrink=0.8)
    plt.title(title_name)
    plt.tight_layout()
    plt.show()

def draw_p_plot(data):
    x_min, x_max, z_min, z_max, nx, nz = 0, 4500, -1500, 0, 10, 5

    x_edges = np.linspace(x_min, x_max, nx + 1)
    z_edges = np.linspace(z_min, z_max, nz + 1)

    plot_cells('', x_edges, z_edges, data, cmap='plasma')

def read_single_bx_file(path):
    arr = np.loadtxt(path)
    y = arr[:, 1]
    return y

def read_single_p_file(path):
    arr = np.loadtxt(path)
    p = arr.reshape(-1)
    return p

def get_test_data():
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

    b, p = b_matrix[:756], p_matrix[:756]
    b_val, p_val = b_matrix[756:945], p_matrix[756:945]

    b_train, b_test, p_train, p_test = train_test_split(b, p, test_size=0.05, shuffle=False)

    return b_test, p_test

if __name__ == "__main__":
    run_json_dir = Path("grid_search_logs/run_json")
    out_dir = Path("grid_search_logs/")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, histories = restore_json_summary_file(run_json_dir, out_dir)

    df['adam_learning_rate'] = pd.to_numeric(df['adam_learning_rate'], errors='coerce')
    df['batch_size'] = pd.to_numeric(df['batch_size'], errors='coerce')
    df['test_rmse'] = pd.to_numeric(df['test_rmse'], errors='coerce')
    df['best_val_loss'] = pd.to_numeric(df['best_val_loss'], errors='coerce')
    df['train_time_s'] = pd.to_numeric(df['train_time_s'], errors='coerce')

    plot_effect_of_learning_rate_on_RMSE(df)
    plot_effect_of_batch_size_on_RMSE(df)
    plot_effect_of_epochs_on_RMSE(df)

    plot_effect_of_learning_rate_on_vall_loss(df)
    plot_effect_of_batch_size_on_vall_loss(df)
    plot_effect_of_epochs_on_vall_loss(df)

    plot_effect_of_adam_learning_rate_and_batch_size_on_RMSE(df)
    plot_effect_of_adam_learning_rate_and_batch_size_on_best_vall_loss(df)

    plot_scatter_with_best_val_loss_vs_RMSE(df)

    top_n = 5
    top_cfg_indexes = show_top_N_models_by_best_val_loss(top_n, df)
    plot_learning_curves_for_top_N_models(top_n, df, histories, top_cfg_indexes)

    model = tf.keras.models.load_model(
        f'grid_search_logs/models/global_best_model_cfg0_rep1_seed1001.keras')

    b_test, p_test = get_test_data()

    p_predicted = model.predict(b_test)

    rows, cols = 5, 10
    p_calculated_img = p_predicted[0].reshape(rows, cols)
    draw_p_plot(p_calculated_img)

    p_calculated_img = p_predicted[7].reshape(rows, cols)
    draw_p_plot(p_calculated_img)

