# AI-based IDS in IoT-5G networks

## Introduction

This repository presents a **Federated Learning (FL)-based Intrusion Detection System (IDS)** tailored for **5G-enabled IoT environments**. The proposed framework leverages **AI-driven deep learning models** trained collaboratively across multiple decentralized nodes. Each node trains its model locally on private data and shares only model updates with a central aggregator, eliminating the need to transmit raw data. This approach enhances privacy, reduces bandwidth usage, and complies with data protection regulations.

To further reinforce privacy guarantees, the system integrates **Differential Privacy (DP)** into the FL process. DP ensures that shared model updates cannot be reverse-engineered to reveal individual data points, protecting sensitive user information even in adversarial settings.

The IDS architecture adopts a **two-stage design**:
1. **Anomaly Detection (AD)**: classifies traffic as benign or malicious.
2. **Attack Classification (AC)**: identifies the specific cyberattack type.

This modular structure simplifies training, improves system interpretability, and allows fine-grained optimization for each task.

## Overview

The increasing adoption of IoT devices and the deployment of 5G networks introduce new security challenges. Centralized IDS approaches struggle with data privacy concerns and scalability. Federated Learning offers a solution by training models locally on distributed data without exposing raw information.

In this project, we:
- Process the [**CIC-IoT 2023**](https://www.unb.ca/cic/datasets/iotdataset-2023.html) dataset.
- Simulate federated training with **three client nodes** under two data distributions (**UNIFORM** and **UNBALANCED / non-IID**).
- Compare different deep learning models, aggregation functions and training settings.
- Explore the **privacy-preserving trade-off** using DP.
- Evaluate performance under **anomaly detection**, **attack classification**, and the combined two-stage IDS on a held-out test set.

A one-stage model (**FULL**: benign + 33 attacks) is also supported for comparison. The three simulated clients train locally; only model weights reach the server.
 
| Task | Classes | Data used |
|---|---|---|
| AD | 2 (benign / attack) | all flows |
| AC | 33 attack types | attack flows only |
| FULL | 34 (benign + 33 attacks) | all flows |


## Requirements
 
- Python **3.10+** (the code uses `str | Path` annotations) and **pandas 2.x**.
- **Java 17+**, only for [`reduce.py`](scripts/data/reduce.py) (PySpark).
- Python packages: `torch`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `pyspark`, `optuna`, `opacus` `scipy`, `plotly`, `ipython`.
- A GPU is recommended but not required (`--cpu` forces CPU).
```bash
pip install -r requirements.txt
```

## Repository structure
```text
.
├── scripts/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── reduce.py            # raw CIC-IoT CSVs -> reduced, type-balanced EquitativeDataset.csv
│   │   ├── partition.py         # label table, test set, UNIFORM / UNBALANCED client partitions (+ figures)
│   │   └── data.py              # Loading, preprocessing, federated scaler, loaders
│   │
│   ├── train/
│   │   ├── __init__.py
│   │   ├── models.py            # DNN, CNN, CNN-LSTM
│   │   ├── aggregation.py       # FedAvg, GeomMedian (+ FedProx parsing)
│   │   ├── federated.py         # Local training and FL server loop
│   │   ├── train.py             # CLI: federated training
│   │   └── tune.py              # CLI: Optuna hyperparameter / DP search
│   │
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── metrics.py           # Metrics, two-stage inference, DP vs non-DP divergences
│   │   ├── plots.py             # Confusion-matrix figures (saved as PNG)
│   │   ├── evaluate.py          # CLI: test-set evaluation
│   │   └── validate.py          # CLI: training-curve / DP comparison figures
│   │
│   └── configs/
│       ├── __init__.py
│       ├── utils.py             # seeding, device, logging, DPConfig, run/checkpoint naming
│       ├── best_params.json     # hyper-parameters per mode (AD / AC / FULL) and model
│       └── dp_params.json       # DP settings
│
├── datasets/
│   ├── EquitativeDataset.csv
│   ├── df_labels.csv
│   ├── df_test.csv              # held-out test set
│   ├── UNIFORM/uniform_part{0,1,2}.csv
│   ├── UNBALANCED/unbalanced_part{0,1,2}.csv
│   └── figures/                 # with --plots
│
├── runs/                        # generated (not included)
│   ├── models/<seed>/           # global model after every round + training scaler
│   ├── metrics/<seed>/          # training metrics (CSV)
│   ├── tuning/                  # Optuna results
│   ├── eval/<seed>/             # test-set results and confusion matrices
│   └── figures/                 # training-curve figures
│
├── requirements.txt
└── README.md
```

## Workflow

**Always run commands from the project root, as modules** (`python -m scripts....`). Running a file directly (`python scripts/train/train.py`) breaks the relative imports. All scripts are located inside `scripts/`.

### 0. **Prepare the data** (once)
[`data/reduce.py`](scripts/data/reduce.py): **dataset preparation**
   - Processes the [**CIC-IoT 2023** dataset](https://www.unb.ca/cic/datasets/iotdataset-2023.html) with *PySpark*.
   - Keeps at most `--samples-per-type` of each attack type (default 37 000), so every type has the same weight.
   - Reduces the number of benign traffic samples (1M) to roughly match the total attack volume.  
   - Outputs a compact, balanced dataset for experimentation.

   ```bash
   # Raw CIC-IoT 2023 CSVs -> reduced dataset (max 37 000 flows per attack type, approx 1M benign flows)
   python -m scripts.data.reduce --input "CICIoT2023/*.csv" --output datasets/EquitativeDataset.csv
   ```

[`data/partition.py`](scripts/data/partition.py): **federated data simulation**  
   - Creates two different partition schemes of the dataset across 3 simulated client nodes:  
      - **Uniform**: every attack type and benign traffic is split evenly across the nodes (IID, ideal scenario).
      - **Unbalanced**: rare / under-represented attacks are assigned to specific nodes, simulating a realistic non-IID setting typical in IoT environments.
   - Generates a **test dataset** (stratified, 10 % of every type) for global model evaluation, and a **label table** (`df_labels.csv`) that maps classes to indices and names.

   ```bash   
   # Label table, 10 % stratified test set and the federated partitions
   python -m scripts.data.partition --data-dir datasets --plots
   ```
`--data-dir` is where `EquitativeDataset.csv` is read from, and outputs are written to `--output-dir` (default `datasets`). 

Other options: `--test-fraction`, `--seed`, `--schemes uniform unbalanced`, `--zip`, and `--unbalanced-map map.json` to override which smaller types go to which node. The map is `{node: [ranks]}`, where a rank is the position of a type among the non-maximum types sorted by sample count (0 = most frequent). The unbalanced layout is tailored to the reduced CIC-IoT 2023 dataset (10 types below the maximum count).

This produces the layout every other script expects:
 
   ```
   datasets/
      df_labels.csv        attack_cat_name/num, attack_type_name/num, count
      df_test.csv          held-out test set
      UNIFORM/uniform_part0.csv ... uniform_part2.csv
      UNBALANCED/unbalanced_part0.csv ... unbalanced_part2.csv
      figures/             class distributions (with --plots)
   ```

### 1. **Hyperparameter Tuning** (optional)
[`train/tune.py`](scripts/train/tune.py)
   - Uses *Optuna* for automated hyperparameter tuning across different Deep Learning (DL) models on a centralised proxy of the FL task, maximizing validation MCC.  
   - Each model has a dedicated study for reproducible and efficient search.  
   
   ```bash
   # HT in the UNIFORM partitions, no DP
   python -m scripts.train.tune --data-dir datasets --mode AC --model CNN --partition UNIFORM --trials 30
   ```

   - Best parameters are saved to `runs/tuning/<mode>_<model>_<partition>_best.json`. Copy the winners into `scripts/configs/best_params.json`.
   - Add `--dp` to search epsilon and the clipping norm instead.


### 2.  **Federated Model Training** 
[`train/train.py`](scripts/train/train.py) 
   - Implements Federated Learning using *PyTorch* across 3 clients for every combination of partition × model × aggregation strategy. 
   - After each global round the global model is saved and, once the training is completed, training metrics are saved.

   ```bash
   # Detection in the UNIFORM partitions, no DP
   python -m scripts.train.train --data-dir datasets --mode AD --models CNN --aggregations GeomMedian --partitions UNIFORM --seed 42
   
   # Classification with DP in the UNBALANCED partitions: total epsilon 3 over all rounds, clipping norm 1
   python -m scripts.train.train --data-dir datasets --mode AC --models CNN --aggregations GeomMedian --partitions UNBALANCED --seed 42 --dp --dp-epsilon 3 --dp-max-grad-norm 1

   # DP on, with epsilon / delta / clipping norm taken from dp_params.json["AC"]
   python -m scripts.train.train --data-dir datasets --mode AC --partitions UNBALANCED --seed 42 --dp
   ```
   Main options:
 
| Option | Meaning | Default |
|---|---|---|
| `--mode` | `AD`, `AC` or `FULL` | required |
| `--models` | subset of the models in `best_params.json` | all of them |
| `--aggregations` | `FedAvg`, `GeomMedian`, `'FedProx (mu)'` (e.g. `'FedProx (0.01)'`) | `GeomMedian` |
| `--rounds` / `--epochs` | global rounds / local epochs per round | 10 / 5 |
| `--partitions` | `UNIFORM`, `UNBALANCED` | both |
| `--unweighted` | average clients equally instead of by sample count | off |
| `--dp` | enable DP with the settings of `--mode` in `--dp-params` | off |
| `--dp-params` | JSON file with the DP settings per mode | `scripts/configs/dp_params.json` |
| `--dp-epsilon`, `--dp-delta`, `--dp-max-grad-norm` | enable DP with total epsilon over all rounds | off / 2e-6 / 1.0 |
| `--track-snr` | log the gradient signal-to-noise ratio under DP | off |
| `--val-size` | per-client validation fraction | 0.3 |
| `--seed` | seed for everything | 888888 |
| `--cpu` | force CPU | off |

   - Outputs (under `--out-dir`, default `runs/`):
      - `models/<seed>/<tag>_<partition>_<model>_<strategy>_r<round>.pth`: global model after every round
      - `models/<seed>/scaler_<partition>.joblib`: training scaler (required for evaluation)
      - `metrics/<seed>/<tag>_<partition>_Metrics.csv`: per node, round and local epoch (train/validation accuracy, balanced validation accuracy, loss, cumulative epsilon, optional SNR).
      - `metrics/<seed>/<tag>_<partition>_GlobalMetrics.csv`: global model after each round on the pooled validation sets (accuracy, balanced accuracy, F1, MCC).

   The `<tag>` is `<mode><epochs>`plus `-DP<epsilon>-<clipping>` when DP is on, and looks like `AD5` or `AC5-DP3-1`.

### 3. **Validation: Training Analysis and Comparison**  
[`eval/validate.py`](scripts/eval/validate.py)
   - Generates comparative plots from the training metrics (`*_Metrics.csv` files) and saves comparison figures to `runs/figures/`.
   - Compares configurations across models, aggregation functions and training modes, and analyses the privacy/utility trade-off.
   - Helps identify the most effective combination for each task.

   ```bash
   M=runs/metrics/42
   
   # architectures x aggregators
   python -m scripts.eval.validate models --metrics-dir $M --mode AD --epochs 5 --rounds 10       
   
   # local epochs x partitions 
   python -m scripts.eval.validate config --metrics-dir $M --mode AD --model CNN --epochs-list 1 3 5 10 --strategies FedAvg

   # privacy budgets                                
   python -m scripts.eval.validate dp --metrics-dir $M --mode AC --epochs 5 --model CNN --sweep eps --epsilons 0.5 1 2 3 5 10 20 --max-grad-norm 1                                              
   ```
  

### 4. **Evaluation on test set**  
[`eval/evaluate.py`](scripts/eval/evaluate.py)
   - Evaluates the trained global models (last round) on the **test dataset**.
   - Provides performance metrics and visualizations to assess model effectiveness and generalization capabilities.
   - `--tasks` selects what to evaluate: `AD`, `AC` and/or `2STAGE` (default: all). The two-stage IDS needs both models, so selecting it also loads AD and AC.

   ```bash
   # Everything: AD, AC and the two-stage IDS, with figures
   python -m scripts.eval.evaluate --data-dir datasets --out-dir runs --seed 42 --aggregation GeomMedian --plots
   
   # Only attack detection
   python -m scripts.eval.evaluate --data-dir datasets --out-dir runs --seed 42 --aggregation GeomMedian --tasks AD --plots
   
   # Evaluate the DP models and compare them with the non-DP ones
   python -m scripts.eval.evaluate --data-dir datasets --out-dir runs --seed 42 --aggregation GeomMedian --ad-dp-epsilon 2 --ac-dp-epsilon 3 --plots
   ```

   - The `--rounds`, `--epochs`, `--aggregation` and `--seed` values must match the training runs, since they determine the checkpoint names. The DP flags must match the training settings too.
   - Outputs in `runs/eval/<seed>/`:
      - `AD.csv`, `AC.csv`, `AD_ON_AC.csv`, `FULL_2STAGE.csv` (and `*_full.json` with per-class metrics): precision, recall, F1, accuracy, balanced accuracy and MCC (all in %), plus FPR/FNR for AD. `AC_ON_AD` is the AC model evaluated on the true attacks that AD flagged; `FULL_2STAGE` runs the whole test set through both stages.
      - `divergences_<partition>.json`: KL and Jensen-Shannon divergence between DP and non-DP model outputs.
      - With `--plots`, per partition:
         - `*_AD_cm.png`: AD confusion matrix.
         - `*_AC_cm.png`, `*_AC_errors_cm.png`, `*_AC_detection.png`, `*_AC_category_cm.png`: AC confusion matrix, misclassifications only, detection per attack type, and confusion per attack category.
         - `*_ACfromAD_*.png`: the same four AC figures for the flows coming out of AD.
         - `*_2stage_cm.png`, `*_2stage_category_cm.png`: two-stage IDS per attack type and per category.

## Key Features
- **Federated Training**: mimics decentralized learning across multiple clients without sharing raw data.
- **Anomaly Detection & Classification**: supports both binary and multi-class security tasks, alone or as a two-stage IDS.
- **Differential Privacy**: DP-SGD on the clients for privacy-preserving training.
- **Flexible Experimentation**: modular configuration of models, aggregators and privacy controls.
- **In-depth Validation & Visualization**: detailed metric tracking and plotting to assess performance.

## Reproducibility notes

The reduced dataset, performance metrics and model checkpoints are not included due to size. Please generate them using the provided scripts.

Everything is seeded from `--seed` (Python, NumPy, PyTorch, data splits, loaders and DP noise). Results on GPU may still differ slightly between runs because of non-deterministic kernels.

## References 

Finally, this project is the continuation of two studies:

- Bellmunt Fuentes, A. (2024, June 26). *Federated Transfer Learning-based Intrusion Detection System in 5G networks* (Treball Final de Grau). UPC, Facultat d'Informàtica de Barcelona, Departament d'Arquitectura de Computadors. http://hdl.handle.net/2117/416079
  
  And corresponding code can be found in the following GitHub repository: https://github.com/andreabellmunt/FTL-based-IDS-in-5G-networks<br>

- Rodríguez, E.; Valls, P.; Otero, B.; Costa, J.J.; Verdú, J.; Pajuelo, M.A.; Canal, R. *Transfer-Learning-Based Intrusion Detection Framework in IoT Networks.* Sensors 2022, 22, 5621. https://doi.org/10.3390/s22155621.
  
  An the GitHub repository is: https://github.com/polvalls9/Transfer-Learning-Based-Intrusion-Detection-in-5G-and-IoT-Networks<br>

## Author

Nuria Arqués

Arqués León, N. (2025). AI based Intrusion Detection System in 5G networks (E. Rodríguez Luna & B. Otero Calviño) [Treball Final de Grau, UPC, Facultat d'Informàtica de Barcelona, Departament d'Arquitectura de Computadors]. https://hdl.handle.net/2117/446365

