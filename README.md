# Credit Card Fraud Detection

An end-to-end machine learning and deep learning pipeline for detecting fraudulent credit card transactions on the [Kaggle Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection). The project covers exploratory data analysis (EDA), custom feature engineering, SMOTE class-imbalance handling, model benchmarking across classical ML and PyTorch neural networks, and an interactive **Streamlit** web application for batch CSV inference.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset & Exploratory Insights](#dataset--exploratory-insights)
- [Feature Engineering & Preprocessing Pipeline](#feature-engineering--preprocessing-pipeline)
- [Model Architectures & Evaluation Results](#model-architectures--evaluation-results)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Team Members](#team-members)

---

## Project Overview

Credit card fraud detection poses two core challenges:
1. **Severe Class Imbalance:** Fraudulent transactions represent less than **0.4%** of all activity, causing naive classifiers to bias heavily toward legitimate transactions.
2. **Real-Time & Batch Inference:** Models must transform raw transaction logs (timestamps, merchant coordinates, cardholder demographics, and amounts) into actionable risk scores quickly.

To address these challenges, this repository provides:
- A modular `scikit-learn` preprocessing pipeline (`preprocessor.joblib`) that engineers temporal, geospatial, demographic, and power-transformed features.
- **SMOTE** (Synthetic Minority Over-sampling Technique) resampling to balance the training distribution.
- Three trained classifiers (**Logistic Regression**, **Random Forest**, and a custom **PyTorch Artificial Neural Network (`CFraud`)**) exposed through a Streamlit interface (`app.py`).

---

## Dataset & Exploratory Insights

The models are trained and evaluated on the simulated credit card transaction dataset (`fraudTrain.csv` and `fraudTest.csv`):

| Split | Total Transactions | Legitimate (`0`) | Fraudulent (`1`) | Fraud Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Train (`fraudTrain.csv`)** | 1,296,675 | 1,289,169 | 7,506 | 0.58% |
| **Test (`fraudTest.csv`)** | 555,719 | 553,574 | 2,145 | 0.39% |

### Key EDA Findings
- **Data Quality:** Zero missing values and zero duplicate rows across all 22 raw input columns.
- **Skewed Transaction Amounts:** `amt` exhibits extreme positive skewness (`37.13`), with fraudulent transactions showing a noticeably higher average transaction amount than legitimate ones.
- **Temporal Patterns:** Fraudulent activity spikes during late-night hours (peaking around **22:00 / 10:00 PM**) and occurs more frequently on **weekends**.
- **Geospatial Distance:** Haversine distance between the cardholder and merchant averages `76.10 km`, with fraud counts concentrating around `70–80 km`.
- **Demographics:** Cardholders aged **30–35** (and the broader middle-aged group, 41–60) as well as smaller cities (`<10K` population) account for higher fraud frequencies.

---

## Feature Engineering & Preprocessing Pipeline

Raw transaction records are transformed into **11 normalized features** via a custom `scikit-learn` `Pipeline` (`ChangeDataType` $\rightarrow$ `DateTimeFeatures` $\rightarrow$ `AgeFeature` $\rightarrow$ `CalculateDistance` $\rightarrow$ `BinCityPopulation` $\rightarrow$ `YeoJohnsonTransformer` $\rightarrow$ `DropColumns` $\rightarrow$ `LabelEncoding` $\rightarrow$ `ScaleFeatures`):

1. **Temporal Extraction (`DateTimeFeatures`):** Derives `transaction_hour`, `transaction_month`, `is_weekend`, `day_of_week`, and `part_of_day` (`Late Night`, `Morning`, `Afternoon`, `Evening`, `Night`) from `trans_date_trans_time`.
2. **Cardholder Age (`AgeFeature`):** Computes `age` from `dob` (using `2020-12-31` as the dataset reference date).
3. **Geospatial Distance (`CalculateDistance`):** Computes the great-circle Haversine distance (in km) between `(lat, long)` and `(merch_lat, merch_long)`.
4. **Population Discretization (`BinCityPopulation`):** Groups skewed `city_pop` (`skewness = 5.58`) into 6 brackets (`<10K`, `10K-50K`, `50K-100K`, `100K-500K`, `500K-1M`, `>1M`).
5. **Skewness Normalization (`YeoJohnsonTransformer`):** Applies a Yeo-Johnson `PowerTransformer` to `amt` to produce `amt_yeo_johnson`.
6. **PII & Redundancy Removal (`DropColumns`):** Drops identifiers, raw coordinates, and high-cardinality strings (`cc_num`, `first`, `last`, `street`, `city`, `state`, `zip`, `merchant`, `job`, `trans_num`, `unix_time`, etc.).
7. **Encoding & Scaling (`LabelEncoding` & `ScaleFeatures`):** Label-encodes categorical features (`category`, `gender`, `day_of_week`, `part_of_day`, `city_pop_bin`) and scales all 11 features to `[0, 1]` using `MinMaxScaler`.

### Class Imbalance Handling
Before model fitting, **SMOTE** (`random_state=42`) is applied to the preprocessed training set, expanding the minority fraud class to match the majority class (`1,289,169` samples per class; `2,578,338` total training rows).

---

## Model Architectures & Evaluation Results

All models were trained on the SMOTE-balanced training set and evaluated on the untouched, imbalanced test set (`555,719` transactions; `2,145` actual frauds):

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1-Score | True Positives (TP) | False Positives (FP) | False Negatives (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`lg_model1.pt`) | 84.65% | 0.0190 | 0.7664 | 0.0371 | 1,644 | 84,806 | 501 |
| **Random Forest** (`rf_model1.pt`) | **99.86%** | **0.8413** | 0.7911 | **0.8155** | 1,697 | **320** | 448 |
| **PyTorch ANN — `CFraud`** (`ann_model_update_10.pt`) | 98.83% | 0.2278 | **0.8499** | 0.3593 | **1,823** | 6,181 | **322** |

### Takeaways
- **Random Forest** achieves the strongest overall precision–recall trade-off (**F1-Score: 0.8155**, **Precision: 84.13%**), minimizing false alarms (`320` false positives out of `553,574` legitimate transactions).
- **PyTorch ANN (`CFraud`)**—a 3-layer MLP (`11 -> 300 -> 150 -> 1`) with `ReLU` hidden activations, `Sigmoid` output, `BCELoss`, and `Adam` (`lr=0.001`, `batch_size=200`, `10` epochs)—captures the highest proportion of fraudulent transactions (**Recall: 84.99%**).

---

## Repository Structure

```text
Credit_Card_Fraud_detection_Kaggle_dataset/
├── app.py                  # Primary Streamlit web app (uses the 11-feature preprocessing pipeline)
├── cfraud_app.py           # Earlier Streamlit prototype (uses 562 one-hot encoded features)
├── credit_card.ipynb       # Jupyter Notebook for EDA, preprocessing, SMOTE resampling, & model training
├── model_columns.pkl       # Saved 562-column schema used by cfraud_app.py
├── preprocessor.joblib     # Serialized scikit-learn preprocessing pipeline
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/tito-tom/Credit_Card_Fraud_detection_Kaggle_dataset.git](https://github.com/tito-tom/Credit_Card_Fraud_detection_Kaggle_dataset.git)
   cd Credit_Card_Fraud_detection_Kaggle_dataset
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   pip install pandas numpy streamlit imbalanced-learn matplotlib seaborn
   ```

3. **Prepare local data and model directories:**
   Because raw datasets and trained model binaries exceed standard Git file limits, place them in sibling directories expected by the notebook and app:
   ```text
   parent_folder/
   ├── Credit_Card_Fraud_detection_Kaggle_dataset/
   ├── data/
   │   ├── fraudTrain.csv
   │   └── fraudTest.csv
   └── models/
       ├── lg_model1.pt
       ├── rf_model1.pt
       └── ann_model_update_10.pt
   ```

---

## Usage

### 1. Train & Evaluate Models
Open and run `credit_card.ipynb` to reproduce the EDA visualizations, generate `preprocessor.joblib`, resample the training set with SMOTE, and export the trained models (`lg_model1.pt`, `rf_model1.pt`, and `ann_model_update_10.pt`) into `../models/`.

### 2. Launch the Streamlit Web App
Run the primary inference dashboard from inside the repository directory:
```bash
streamlit run app.py
```
1. Select a model from the left sidebar (**Logistic Regression**, **Random Forest**, or **Artificial Neural Network**).
2. Upload a CSV file containing raw transaction records matching the Kaggle dataset schema.
3. Click **Predict** to view `Fraud` / `Not Fraud` classifications and fraud probability scores for each transaction.

---

## Team Members

- **Tom Tito** ([@tito-tom](https://github.com/tito-tom))
- **Teang Sreyroth**
- **Sorporn Sovortey**
- **Pom Mouylang**
- **Din Pich**
- **Veasna Dara**
