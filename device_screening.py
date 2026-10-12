#!/usr/bin/env python3
"""
TADF device performance prediction with XGBoost.

Predicts efficiency-related targets (EQE, EQE_1000, CE, PE) from ECFP
molecular fingerprints plus extra device-layer descriptors.

All paths and parameters live in the CONFIGURATION block below.
Edit that block and run:

    python train.py
"""

import os
from typing import List, Sequence, Tuple

import matplotlib

if "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ============================================================================
# CONFIGURATION  (edit everything here)
# ============================================================================

# ---- ECFP ----------------------------------------------------------------
ECFP_RADIUS = 2
N_FEATURE = 3072            # ECFP length per half; total ECFP = 2 * N_FEATURE

# ---- Input files ---------------------------------------------------------
# Main training dataset(s): ECFP + thickness + dopant_mass + targets.
MAIN_CSV_LIST = [
    rf"D:\TADF_project\pdf_decode_chem_project\data\device"
    rf"\ml_dataset_checked_ecfp_r2_{N_FEATURE}.csv",
]

# Extra layer-feature dataset(s). Merged on ('paper', 'device name').
EXTRA_FEATURE_CSV_LIST = [
    r"D:\TADF_project\pdf_decode_chem_project\data\device"
    r"\extracted_layers_processed_checked.csv",
]

# Real / hold-out dataset(s).
REAL_CSV_LIST = [
    rf"D:\TADF_project\pdf_decode_chem_project\data\device"
    rf"\real_dataset_raw_2_ecfp_r2_{N_FEATURE}.csv",
]

# Extra layer-feature dataset(s) for the real data.
REAL_FEATURE_CSV_LIST = [
    r"D:\TADF_project\pdf_decode_chem_project\data\device"
    r"\real_layers_processed_v2.csv",
]

# ---- Target --------------------------------------------------------------
# Options: 'EQE' | 'EQE_1000' | 'CE' | 'PE'
TARGET_COLUMN = "EQE_1000"
# TARGET_COLUMN = "EQE"

# ---- Feature index selection --------------------------------------------
# Layout of the merged feature matrix:
#
#     [ ECFP block (2*N_FEATURE) ][ extra layer features ][ dopant_mass? ]
#
# For N_FEATURE = 2048:
#     base  = 0 .. 4095
#     extra = 4096 .. 4107   (the 12 layer features used in the paper)
#
# For N_FEATURE = 3072 the extra indices are shifted by
# (N_FEATURE * 2 - 4096) = 2048, giving 6144 .. 6155.
BASE_INDICES = list(range(0, 4096))
EXTRA_INDICES = [
    4096, 4097, 4098, 4099, 4100, 4101,
    4102, 4103, 4104, 4105, 4106, 4107,
]
# 4096 (EML thickness), 4097-8 (HIL), 4099-100 (HTL), 4101-2 (EBL), 4103-4 (HBL), 4105-6 (ETL), 4107 (mass) when N_FEATURE = 2048

if N_FEATURE != 2048:
    BASE_INDICES = list(range(0, N_FEATURE * 2))
    EXTRA_INDICES = list(np.array(EXTRA_INDICES) - 4096 + N_FEATURE * 2)

SELECTED_FEATURE_INDICES = BASE_INDICES + EXTRA_INDICES

# ---- Data cleaning -------------------------------------------------------
# These columns must exist in the main dataset and be non-null after
# replacing '-' with NaN.
COLS_TO_CHECK = ["host_smiles", "dopant_smiles", "thickness", "dopant_mass"]

# ---- Model hyperparameters ----------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2             # fraction of the main dataset reserved for test

XGB_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "random_state": RANDOM_STATE,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
}

# ---- Real samples appended to the training set --------------------------
#
AUGMENT_REAL_INDICES = [0, 3, 4]

# ---- Output --------------------------------------------------------------
OUTPUT_DIR = "outputs"
SHOW_PLOTS = False          # True -> pop up windows; False -> save PNG only

# ---- Device labels -------------------------------------------------------
DEVICE_NAME = {
    "4TCzBN-1": {"name": "A1\n(4tCzBN: PPF)", "color": "black"},
    "4TCzBN-2": {"name": "C1", "color": "m"},
    "4TCzBN-3": {"name": "B1", "color": "b"},
    "4TCzBN-4": {"name": "A2\n(4tCzBN:mCBP)", "color": "black"},
    "4TCzBN-5": {"name": "A3\n(4tCzBN:SiTRZCZ2)", "color": "black"},
    "HBL-1":    {"name": "B2", "color": "g"},
    "HBL-2":    {"name": "B3", "color": "darkorange"},
    "HBL-3":    {"name": "B4", "color": "r"},
    "HBL-4":    {"name": "B5", "color": "olive"},
}

# ============================================================================
# End of configuration
# ============================================================================


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def calculate_metrics(preds: np.ndarray, trues: np.ndarray) -> Tuple[float, float, float]:
    """Return (MAE, RMSE, R^2)."""
    mae = float(np.mean(np.abs(preds - trues)))
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))
    ss_res = float(np.sum((trues - preds) ** 2))
    ss_tot = float(np.sum((trues - np.mean(trues)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0
    return mae, rmse, r2


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and normalise 'paper' / 'device name'."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    lower_map = {c.lower().replace("_", " "): c for c in df.columns}

    paper_col = lower_map.get("paper")
    device_col = lower_map.get("device name")

    if paper_col and paper_col != "paper":
        df.rename(columns={paper_col: "paper"}, inplace=True)
    if device_col and device_col != "device name":
        df.rename(columns={device_col: "device name"}, inplace=True)

    return df


def read_csv_auto(path: str) -> pd.DataFrame:
    """Read CSV with UTF-8, falling back to GBK."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        print(f"[info] UTF-8 failed for {path}; retrying with GBK.")
        return pd.read_csv(path, encoding="gbk")


def load_and_merge_datasets(
    main_list: Sequence[str],
    extra_list: Sequence[str] = (),
) -> pd.DataFrame:
    """Load the main dataset(s), optionally merging extra layer features."""
    print("-" * 60)
    print("Loading main dataset(s)...")

    main_frames: List[pd.DataFrame] = []
    for path in main_list:
        if not os.path.exists(path):
            print(f"[warn] File not found: {path}")
            continue
        try:
            df = standardize_columns(read_csv_auto(path))
            print(f"  loaded {path} ({len(df)} rows)")
            main_frames.append(df)
        except Exception as exc:
            print(f"  failed to load {path}: {exc}")

    if not main_frames:
        raise FileNotFoundError("No main dataset files could be loaded.")

    combined_main = pd.concat(main_frames, ignore_index=True)
    print(f"Combined main dataset: {len(combined_main)} rows")

    if not extra_list:
        return combined_main

    print("-" * 60)
    print("Loading extra feature dataset(s)...")

    extra_frames: List[pd.DataFrame] = []
    for path in extra_list:
        if not os.path.exists(path):
            print(f"[warn] File not found: {path}")
            continue
        try:
            df_extra = standardize_columns(read_csv_auto(path))
            print(f"  loaded {path} ({len(df_extra)} rows)")
            extra_frames.append(df_extra)
        except Exception as exc:
            print(f"  failed to load {path}: {exc}")

    if not extra_frames:
        print("[warn] No extra feature files loaded; using main dataset only.")
        return combined_main

    combined_extra = pd.concat(extra_frames, ignore_index=True)
    print(f"Combined extra features: {len(combined_extra)} rows")

    # Rename feature_* -> layer_feature_* to avoid collision with ECFP columns.
    rename_map = {
        f"feature_{i}": f"layer_feature_{i}"
        for i in range(10)
        if f"feature_{i}" in combined_extra.columns
    }
    combined_extra = combined_extra.rename(columns=rename_map)

    print("-" * 60)
    print("Merging on ['paper', 'device name']...")
    final_df = pd.merge(
        combined_main,
        combined_extra,
        on=["paper", "device name"],
        how="left",
    )
    print(f"Merged dataset: {len(final_df)} rows")
    return final_df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return the ordered list of ECFP + layer feature columns."""
    ecfp_cols = [c for c in df.columns if c.startswith("feature_")]
    layer_cols = [c for c in df.columns if c.startswith("layer_feature_")]
    return ecfp_cols + layer_cols


def prepare_target(df: pd.DataFrame, target_column: str) -> np.ndarray:
    """Return the target vector; compute roll-off if target has a suffix."""
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found.")

    y = pd.to_numeric(df[target_column], errors="coerce").to_numpy()

    if "_" in target_column:
        base = target_column.split("_")[0]
        if base not in df.columns:
            raise KeyError(
                f"Base column '{base}' needed for roll-off computation is missing."
            )
        y_max = pd.to_numeric(df[base], errors="coerce").to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            y = 1.0 - y / y_max

    return y


# ---------------------------------------------------------------------------
# Plotting (kept faithful to the original visual style)
# ---------------------------------------------------------------------------

def plot_test_parity(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    target: str,
    r2: float,
    path: str,
) -> None:
    """Test-set parity plot: blue scatter + red ideal-fit line."""
    try:
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.6, color="blue", edgecolors="k")
        plt.plot(
            [y_test.min(), y_test.max()],
            [y_test.min(), y_test.max()],
            "r--", lw=2, label="Ideal Fit",
        )
        plt.xlabel(f"True {target}")
        plt.ylabel(f"Predicted {target}")
        plt.title(f"True vs Predicted {target} (XGBoost)\nR² = {r2:.4f}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    except Exception as exc:
        print(f"[warn] test parity plot failed: {exc}")


def plot_real_parity(
    y_real: np.ndarray,
    y_pred_real: np.ndarray,
    real_label: np.ndarray,
    target: str,
    path: str,
) -> None:
    """Real-data parity plot with fitted line, per-device labels and bold axes."""
    try:
        plt.figure(figsize=(8, 6))

        lr = LinearRegression()
        lr.fit(y_real.reshape(-1, 1), y_pred_real)

        # X-range for the fit line (min/max of the true values)
        x_line = np.array([[y_real.min()], [y_real.max()]])
        y_line = lr.predict(x_line)

        slope = lr.coef_[0]
        intercept = lr.intercept_
        plt.plot(
            x_line, y_line, color="red", linewidth=1, linestyle="--",
            label=f"Fit Line: y={slope:.3f}x + {intercept:.3f}",
        )

        plt.scatter(
            y_real, y_pred_real, alpha=0.6, color="blue",
            edgecolors="k", linewidths=1.5, s=60,
        )

        for i in range(len(y_real)):
            label_info = DEVICE_NAME.get(str(real_label[i]))
            label_name = "Undefined"
            label_color = "b"
            if label_info:
                label_name = label_info.get("name", "Undefined")
                label_color = label_info.get("color", "darkred")
            plt.text(
                y_real[i],
                y_pred_real[i],
                label_name,           # must be a string
                fontsize=18,
                ha="center",
                va="bottom",
                color=label_color,
                zorder=3,             # keep labels above the scatter points
            )

        plt.xlabel(f"True {target}")
        plt.ylabel(f"Predicted {target}")
        plt.title(f"REAL DATA True vs Predicted {target} (XGBoost)\n")

        ax = plt.gca()

        # 1. Thicken the axes border and major tick marks
        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            length=5,
            width=1.5,
        )

        # 2. Thicken the four spines
        for spine in ax.spines.values():
            spine.set_linewidth(2)

        # 3. Enlarge and bold the tick labels
        ax.tick_params(axis="both", labelsize=16)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")

        plt.legend(fontsize=16)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    except Exception as exc:
        print(f"[warn] real parity plot failed: {exc}")


def run_shap_analysis(
    model,
    X_test: np.ndarray,
    X_real: np.ndarray,
    y_real: np.ndarray,
    real_label: np.ndarray,
    selected_names: Sequence[str],
    output_dir: str,
    n_explain: int = 10,
) -> None:
    """SHAP summary (bar + dot) and per-sample waterfall plots for real data."""
    print("\nRunning SHAP analysis...")

    explainer = shap.TreeExplainer(model)
    shap_values_test = explainer.shap_values(X_test)

    # Figure 1a: bar chart of global importance
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values_test, X_test,
        feature_names=list(selected_names),
        plot_type="bar", show=False,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "shap_summary_bar.png"),
        dpi=200, bbox_inches="tight",
    )
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    # Figure 1b: beeswarm / dot plot (direction of influence)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values_test, X_test,
        feature_names=list(selected_names),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "shap_summary_dot.png"),
        dpi=200, bbox_inches="tight",
    )
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    # Figure 2: per-sample waterfall plots for the real data
    shap_values_real = explainer.shap_values(X_real)
    n_explain = min(n_explain, len(X_real))

    for orig_idx in range(n_explain):
        print("\n--- Sample analysis ---")
        print(f"Index: {orig_idx}")
        print(f"True value: {y_real[orig_idx]}")
        print(f"Device name: {real_label[orig_idx]}")
        print("X inputs (layer info) last 10 dims:")
        print(X_real[orig_idx][-10:])

        explanation = shap.Explanation(
            values=shap_values_real[orig_idx],
            base_values=explainer.expected_value,
            data=X_real[orig_idx],
            feature_names=list(selected_names),
        )
        shap.plots.waterfall(explanation, show=False)
        fig = plt.gcf()
        fig.savefig(
            os.path.join(output_dir, f"shap_waterfall_real_{orig_idx}.png"),
            dpi=200, bbox_inches="tight",
        )
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train_and_predict() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Loading ECFP r={ECFP_RADIUS}, n_feature={N_FEATURE}")

    # ---- Load ------------------------------------------------------------
    df = load_and_merge_datasets(MAIN_CSV_LIST, EXTRA_FEATURE_CSV_LIST)
    df_real = load_and_merge_datasets(REAL_CSV_LIST, REAL_FEATURE_CSV_LIST)

    if df is None or df_real is None:
        raise RuntimeError("Failed to load dataset(s); check the file paths.")

    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target '{TARGET_COLUMN}' not in main dataset.")
    if TARGET_COLUMN not in df_real.columns:
        raise KeyError(f"Target '{TARGET_COLUMN}' not in real dataset.")

    # ---- Clean main dataset ---------------------------------------------
    cols_to_check = [c for c in COLS_TO_CHECK if c in df.columns]
    if cols_to_check:
        df[cols_to_check] = df[cols_to_check].replace("-", np.nan)
        before = len(df)
        df = df.dropna(subset=cols_to_check, how="any")
        print(f"Main dataset: {before} -> {len(df)} rows after cleaning.")

    # ---- Feature columns -------------------------------------------------
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError(
            "No feature columns found. Expected columns prefixed with "
            "'feature_' or 'layer_feature_'."
        )

    def build_matrix(frame: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Return (matrix, column_names).

        Matrix layout: [feature_cols..., dopant_mass?]. Keeps the column
        ordering that SELECTED_FEATURE_INDICES was written for.
        """
        base = (
            frame.reindex(columns=feature_cols)
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy()
        )
        names = list(feature_cols)

        if "dopant_mass" not in feature_cols:
            if "dopant_mass" in frame.columns:
                mass = (
                    pd.to_numeric(frame["dopant_mass"], errors="coerce")
                    .fillna(0)
                    .to_numpy()
                    .reshape(-1, 1)
                )
            else:
                mass = np.zeros((len(frame), 1))
            base = np.column_stack([base, mass])
            names.append("dopant_mass")

        return base, names

    X_full, full_names = build_matrix(df)
    X_real_full, _ = build_matrix(df_real)

    n_cols = X_full.shape[1]
    print(f"Full feature matrix width: {n_cols}")

    max_idx = max(SELECTED_FEATURE_INDICES) if SELECTED_FEATURE_INDICES else -1
    if max_idx >= n_cols:
        raise IndexError(
            f"SELECTED_FEATURE_INDICES goes up to {max_idx}, "
            f"but the matrix only has {n_cols} columns (0..{n_cols - 1}).\n"
            f"  feature_cols       : {len(feature_cols)}\n"
            f"  extra mass column  : "
            f"{'yes' if 'dopant_mass' not in feature_cols else 'no'}\n"
            f"  N_FEATURE * 2      : {N_FEATURE * 2}\n"
            f"  N_FEATURE          : {N_FEATURE}\n"
            "Check that the ECFP CSV has 2*N_FEATURE feature_* columns and "
            "that the extra CSV contributes the expected layer_feature_* "
            "columns."
        )

    selected_names = [full_names[i] for i in SELECTED_FEATURE_INDICES]

    X = X_full[:, SELECTED_FEATURE_INDICES]
    X_real = X_real_full[:, SELECTED_FEATURE_INDICES]
    print(
        f"Selected {len(SELECTED_FEATURE_INDICES)} features "
        f"(indices {min(SELECTED_FEATURE_INDICES)}.."
        f"{max(SELECTED_FEATURE_INDICES)})"
    )

    # ---- Targets ---------------------------------------------------------
    y = prepare_target(df, TARGET_COLUMN)
    y_real = prepare_target(df_real, TARGET_COLUMN)
    real_label = (
        df_real["device name"].to_numpy()
        if "device name" in df_real.columns
        else np.array(["unknown"] * len(df_real))
    )

    # ---- Filter invalid values ------------------------------------------
    valid = np.isfinite(y)
    if TARGET_COLUMN == "EQE":
        valid &= y <= 50.0

    valid_real = np.isfinite(y_real)
    if TARGET_COLUMN == "EQE":
        valid_real &= y_real <= 50.0

    X, y = X[valid], y[valid]
    X_real, y_real = X_real[valid_real], y_real[valid_real]
    real_label = real_label[valid_real]

    print(f"Input shape: {X.shape}")
    print(f"Valid training samples: {len(y)}")
    print(f"Valid real samples: {len(y_real)}")

    if len(y) == 0:
        raise ValueError("No valid training samples after filtering.")
    if len(y_real) == 0:
        raise ValueError("No valid real samples after filtering.")

    # ---- Train / test split ---------------------------------------------
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Train: {len(train_idx)} | Test: {len(test_idx)}")

    if AUGMENT_REAL_INDICES:
        aug = np.asarray(AUGMENT_REAL_INDICES, dtype=int)
        aug = aug[(aug >= 0) & (aug < len(X_real))]
        if len(aug) > 0:
            X_train = np.concatenate([X_train, X_real[aug]], axis=0)
            y_train = np.concatenate([y_train, y_real[aug]], axis=0)
            print(f"Augmented training set with {len(aug)} real sample(s).")

    # ---- Train -----------------------------------------------------------
    print(f"\nTraining XGBoost regressor for target: {TARGET_COLUMN}")
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # ---- Test evaluation -------------------------------------------------
    y_pred = model.predict(X_test)
    if TARGET_COLUMN.endswith("_1000"):
        keep = (y_pred >= 0) & (y_pred <= 1)
        y_pred = y_pred[keep]
        y_test = y_test[keep]

    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 30)
    print(f"Target: {TARGET_COLUMN}")
    print("=" * 30)
    print(f"Test RMSE : {rmse:.4f}")
    print(f"Test MAE  : {mae:.4f}")
    print(f"Test R^2  : {r2:.4f}")
    print("=" * 30)

    # ---- Test parity plot -----------------------------------------------
    plot_test_parity(
        y_test, y_pred,
        target=TARGET_COLUMN,
        r2=r2,
        path=os.path.join(
            OUTPUT_DIR, f"test_pred_vs_true_{TARGET_COLUMN}.png"
        ),
    )

    # ---- REAL evaluation -------------------------------------------------
    y_pred_real = model.predict(X_real)
    mae_r, rmse_r, r2_r = calculate_metrics(y_pred_real, y_real)

    print("\n" + "=" * 30)
    print(f"Target: {TARGET_COLUMN} (REAL)")
    print("=" * 30)
    print(f"REAL RMSE : {rmse_r:.4f}")
    print(f"REAL MAE  : {mae_r:.4f}")
    print(f"REAL R^2  : {r2_r:.4f}")
    print("=" * 30)

    # ---- REAL parity plot (with bold axes and per-device labels) --------
    plot_real_parity(
        y_real, y_pred_real, real_label,
        target=TARGET_COLUMN,
        path=os.path.join(
            OUTPUT_DIR, f"real_pred_vs_true_{TARGET_COLUMN}.png"
        ),
    )

    # ---- SHAP ------------------------------------------------------------
    run_shap_analysis(
        model=model,
        X_test=X_test,
        X_real=X_real,
        y_real=y_real,
        real_label=real_label,
        selected_names=selected_names,
        output_dir=OUTPUT_DIR,
        n_explain=10,
    )

    print("\nDone.")


if __name__ == "__main__":
    train_and_predict()