# DEAM-OLED
Refined Energy-Structure-Aware Modeling Drives Efficient and Interpretable Device Optimization Workflow for TADF OLEDs


Predicts efficiency-related targets (EQE, rolloff of EQE@1000, CE, PE) for TADF OLED
devices from ECFP molecular fingerprints plus extra device-layer descriptors.

The script trains an XGBoost regressor on a labeled dataset, evaluates it on a
held-out test split and on an optional "real" / hold-out dataset, and produces
publication-ready parity plots and SHAP analysis figures.

No command-line arguments are needed. All paths and parameters are defined in
the CONFIGURATION block at the top of the script. Edit that block and run:

    python device_screening.py


## 1. Requirements

Python 3.6.8 with the following packages:

    numpy==1.18.5
    pandas==1.1.5
    matplotlib==3.3.2
    scikit-learn==0.23.2
    xgboost==1.5.2
    shap==0.41.0

Install with pip:

    pip install numpy pandas matplotlib scikit-learn xgboost shap

On Windows PowerShell, if matplotlib complains about a missing GUI backend,
the script already falls back to the "Agg" backend automatically and saves
figures as PNG files instead of opening windows.


## 2. Input data format

2.1 Main dataset (MAIN_CSV_LIST)
--------------------------------

A CSV file (or list of CSV files) with one row per device. Required columns:

    paper                     -- paper identifier (used for merging)
    device name               -- device identifier (used for merging)
    EQE, CE, PE               -- efficiency metrics (whichever you predict)
    EQE_1000                  -- EQE at 1000 cd/m^2 (needed for roll-off)
    feature_0 ... feature_N   -- ECFP molecular fingerprint features
    thickness                 -- device thickness (checked for non-null)
    dopant_mass               -- dopant mass (checked for non-null)
    host_smiles               -- host SMILES (checked for non-null)
    dopant_smiles             -- dopant SMILES (checked for non-null)

The rows with missing values in host_smiles, dopant_smiles, thickness, or
dopant_mass (or where these equal "-") are dropped during cleaning.

2.2 Extra layer-feature dataset (EXTRA_FEATURE_CSV_LIST)
--------------------------------------------------------

Optional CSV file with additional device-layer descriptors. Required columns:

    paper                     -- must match the main dataset
    device name               -- must match the main dataset
    feature_0 ... feature_M   -- extra layer features

The columns feature_0..feature_9 are automatically renamed to
layer_feature_0..layer_feature_9 to avoid clashing with ECFP columns, and
the file is merged into the main dataset on (paper, device name) using a
left join.

2.3 Real / hold-out dataset (REAL_CSV_LIST, REAL_FEATURE_CSV_LIST)
------------------------------------------------------------------

Same format as the main dataset. Used to evaluate the trained model on a
separate set of devices. Not used for training unless
AUGMENT_REAL_INDICES is non-empty.



## 3. Configuration

All settings live in the CONFIGURATION block near the top of the script.
Edit them directly.

3.1 Paths
---------

    MAIN_CSV_LIST           list of main training dataset paths
    EXTRA_FEATURE_CSV_LIST  list of extra layer-feature dataset paths
    REAL_CSV_LIST           list of real / hold-out dataset paths
    REAL_FEATURE_CSV_LIST   list of extra layer-feature paths for real data

Example:

    MAIN_CSV_LIST = [
        r".\data\ml_dataset_checked_ecfp_r2_3072.csv",
    ]

    EXTRA_FEATURE_CSV_LIST = [
        r".\data\extracted_layers_processed_checked.csv",
    ]

Use raw strings (r"...") on Windows to avoid backslash escape issues.

3.2 Target column
-----------------

    TARGET_COLUMN = "EQE_1000" 

Allowed values:

    "EQE"         -- external quantum efficiency (in %)
    "EQE_1000"    -- roll-off at 1000 cd/m^2, computed as 1 - EQE_1000 / EQE
    "CE"          -- current efficiency
    "PE"          -- power efficiency

Any target with an underscore in its name is automatically treated as a
roll-off: y = 1 - y_target / y_base, where y_base is the part of the name
before the underscore (e.g. "EQE_1000" -> base column "EQE").

3.3 ECFP length
---------------

    N_FEATURE = 3072 
    N_FEATURE = 2048

Total ECFP columns = 2 * N_FEATURE. The chosen value must match the number
of feature_* columns in your CSV files.

3.4 Feature index selection
---------------------------

The script uses an explicit list of column indices, SELECTED_FEATURE_INDICES,
to decide which columns of the merged feature matrix are fed to the model.

The merged matrix is laid out as:

    [ ECFP block (2 * N_FEATURE) ][ extra layer features ][ dopant_mass? ]

The default definition is:

    BASE_INDICES  = list(range(0, 4096))
    EXTRA_INDICES = [4096, 4097, ..., 4107]   # 12 layer features

    if N_FEATURE != 2048:
        BASE_INDICES  = list(range(0, N_FEATURE * 2))
        EXTRA_INDICES = np.array(EXTRA_INDICES) - 4096 + N_FEATURE * 2

    SELECTED_FEATURE_INDICES = BASE_INDICES + EXTRA_INDICES

Effective index sets:

    N_FEATURE = 2048  ->  [0..4095]  + [4096..4107]
    N_FEATURE = 3072  ->  [0..6143]  + [6144..6155]

To add or remove a layer feature while debugging, edit EXTRA_INDICES
directly (it is a plain Python list of integers, not a range).

3.5 Data cleaning
-----------------

    COLS_TO_CHECK = ["host_smiles", "dopant_smiles", "thickness", "dopant_mass"]

Any row where one of these columns is "-" or NaN is dropped from the main
dataset before training. If a column is not present, it is ignored.

3.6 Model hyperparameters
-------------------------

    XGB_PARAMS = {
        "n_estimators":     800,
        "learning_rate":    0.05,
        "max_depth":        8,
        "subsample":        0.7,
        "colsample_bytree": 0.7,
        "reg_alpha":        1.0,
        "reg_lambda":       1.0,
    }

    RANDOM_STATE = 42
    TEST_SIZE    = 0.2

TEST_SIZE is the fraction of the main dataset kept as the test set.

3.7 Real-sample augmentation
----------------------------

    AUGMENT_REAL_INDICES = [0, 3, 4]

Indices into the real dataframe whose samples are appended to the training
 [0, 3, 4] indicate device A1-A3 in the paper.

3.8 Output directory and plot behaviour
---------------------------------------

    OUTPUT_DIR = "outputs"
    SHOW_PLOTS = False

If SHOW_PLOTS is False, all figures are saved to OUTPUT_DIR as PNG files at
200 dpi. If True, figures are also shown interactively (requires a GUI
matplotlib backend).

3.9 Device labels (for the real-data parity plot)
-------------------------------------------------

    DEVICE_NAME = {
        "4TCzBN-1": {"name": "A1\n(4tCzBN: PPF)", "color": "black"},
        "4TCzBN-2": {"name": "C1", "color": "m"},
        ...
    }

Each entry maps a device ID (as it appears in the real dataset's
"device name" column) to a display label and a text colour. Unknown
devices are drawn as "Undefined" in dark red.



## 4. Outputs

All figures are written to OUTPUT_DIR (default "outputs").

4.1 Test-set parity plot
------------------------

    test_pred_vs_true_<TARGET_COLUMN>.png

Blue scatter points for the test set, a red dashed "Ideal Fit" line, and
the test R^2 shown in the title.

4.2 Real-data parity plot
-------------------------

    real_pred_vs_true_<TARGET_COLUMN>.png

Blue scatter points for the real dataset with a linear-regression fit line.
Each point is annotated with its device name (from DEVICE_NAME) using a
per-device colour. Axes are drawn with bold spines and bold tick labels.

4.3 SHAP summary plots
----------------------

    shap_summary_bar.png
    shap_summary_dot.png

Global feature importance (bar) and per-sample direction of influence
(beeswarm) computed on the test set. Feature names come from
SELECTED_FEATURE_INDICES, so each bar corresponds to a real column.

4.4 SHAP waterfall plots (per real sample)
------------------------------------------

    shap_waterfall_real_0.png
    shap_waterfall_real_1.png
    ...
    shap_waterfall_real_9.png

One waterfall plot for each of the first 10 real samples (or fewer if the
real dataset is smaller). The console prints the sample index, true value,
device name, and the last 10 feature values for each plotted sample.

4.5 Console output
------------------

For both the test set and the real set, the script prints:

    RMSE  -- root mean squared error
    MAE   -- mean absolute error
    R^2   -- coefficient of determination



## 5. Running the script

1. Edit the CONFIGURATION block: set MAIN_CSV_LIST, EXTRA_FEATURE_CSV_LIST,
   REAL_CSV_LIST, REAL_FEATURE_CSV_LIST, TARGET_COLUMN, N_FEATURE, and any
   other parameter you want to change.

2. From a terminal, run:

       python train.py

3. Check the console for metrics, and open the "outputs" folder to view
   the generated figures.

To switch to interactive plots (windows that pop up), set SHOW_PLOTS = True.



## 6. Troubleshooting


6.1 IndexError: list index out of range
---------------------------------------

    SELECTED_FEATURE_INDICES goes up to X, but the matrix only has Y columns.

This means the number of columns in your merged feature matrix is smaller
than the highest index in SELECTED_FEATURE_INDICES. Common causes:

    - The ECFP CSV has fewer than 2 * N_FEATURE feature_* columns.
    - The extra layer-feature CSV is missing or provides fewer columns
      than expected.
    - The dopant_mass column was not present and could not be appended.

The error message prints the exact number of feature columns, whether an
extra mass column was added, and the current N_FEATURE value, so you can
adjust EXTRA_INDICES or N_FEATURE accordingly.

6.2 UnicodeDecodeError when reading a CSV
-----------------------------------------

The loader first tries UTF-8 and then falls back to GBK. If both fail,
open the file in a text editor, save it as UTF-8, and try again.

6.3 "No valid training samples after filtering"
-----------------------------------------------

All rows were dropped by the NaN filter or by the target-value filter
(EQE values above 50 are excluded when TARGET_COLUMN == "EQE"). Check
that host_smiles, dopant_smiles, thickness, and dopant_mass are filled in
for at least a few rows.

6.4 Matplotlib figures are blank
--------------------------------

If SHOW_PLOTS is True but no windows appear, matplotlib is using a
non-interactive backend. Either switch to a GUI backend (TkAgg, Qt5Agg)
by setting the MPLBACKEND environment variable, or leave SHOW_PLOTS as
False and open the PNG files in OUTPUT_DIR.

6.5 SHAP plots are slow
-----------------------

SHAP uses TreeExplainer, which is fast for XGBoost models. If you have
tens of thousands of samples, consider passing a subsample of X_test to
shap_values by editing run_shap_analysis.

6.6 How ECFP bits are laid out in the model input
-------------------------------------------------

The model input column j corresponds to an ECFP bit of the same index,
because the feature matrix is built as:

    [ ECFP block (2 * N_FEATURE) ][ extra layer features ][ dopant_mass? ]

and the ECFP block starts at column 0. So if SHAP reports that column 4160
is important, that is ECFP bit 4160.

If you use the default 2048-bit-per-half layout, bits 0..2047 are the host
fingerprint and bits 2048..4095 are the dopant fingerprint. The script
handles this automatically:

    if target_bit >= n_bit:
        target_bit = target_bit - n_bit

so you can pass the raw ECFP bit index (e.g. 4160) directly.

6.7 Script overview
-------------------
run python visualize_mol_substructures.py

    visualize_ecfp_bit(smiles, bit_id, fp_size=n_bit, radius=2, save_path=...)

Arguments:

    smiles     -- SMILES string of the molecule (host or dopant)
    bit_id     -- the ECFP bit index to inspect (0-based)
    fp_size    -- ECFP length per half; should match N_FEATURE in the
                  training script (default 3072)
    radius     -- Morgan / ECFP radius; should match ECFP_RADIUS in the
                  training script (default 2)
    save_path  -- where to write the PNG; if omitted, nothing is saved

The function:

    1. Parses the SMILES with RDKit.
    2. Computes the Morgan fingerprint (equivalent to ECFP) with the given
       radius and bit length, and captures the bitInfoMap.
    3. Checks whether the requested bit is present in this molecule. If not,
       a warning is printed, since that substructure does not occur.
    4. Collects all atom environments (central atom + radius-N bonds) that
       map to this bit and highlights them in red.
    5. Renders the molecule to a 400 x 300 PNG.


## 7. Customising the pipeline

- To predict a raw efficiency metric instead of roll-off, set
  TARGET_COLUMN to "EQE", "CE", or "PE".

- To train on ECFP features only (no layer features), set
  EXTRA_INDICES = [] in the configuration block.

- To use a different ECFP length, change N_FEATURE and make sure your CSV
  files contain the matching number of feature_* columns. EXTRA_INDICES is
  automatically shifted.

- To change the XGBoost hyperparameters, edit XGB_PARAMS.

- To change the test split, edit TEST_SIZE and RANDOM_STATE.

- To plot more or fewer per-sample waterfall plots, edit the n_explain
  argument at the call to run_shap_analysis in train_and_predict, or change
  its default value in the function signature.

- To relabel devices on the real-data parity plot, edit DEVICE_NAME.


## 8. License

MIT
