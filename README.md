# FlightDelay Lab

FlightDelay Lab is a machine learning project developed to predict flight arrival delays using historical U.S. domestic flight data from 2015. The project focuses on comparing classification algorithms and investigating how feature selection, hyperparameters, and dataset size affect model performance and computational efficiency. The project also includes an interactive Streamlit application for
exploring flight data, making predictions, running experiments, and comparing model results. This is a university project developed as part of the course "Big Data in Infrastructure Systems" at the Faculty of Technical Sciences, University of Novi Sad.

## Table of Contents

-   [Problem statement](#problem-statement)
-   [Dataset](#dataset)
-   [Technologies](#technologies)
-   [Project structure](#project-structure)
-   [Requirements](#requirements)
-   [Installation and setup](#installation-and-setup)
-   [Running the project](#running-the-project)
-   [Results](#results)
-   [Limitations and future work](#limitations-and-future-work)
-   [Screenshots](#screenshots)
-   [License](#license)

## Problem statement

The goal of this project is to predict whether a flight will arrive at least 15 minutes late, based on information available before its scheduled departure. The problem is modelled as a binary classification task, where the target variable `is_delayed` is set to `1` if the arrival delay is 15 minutes or more, and `0` otherwise.

The project uses historical flight data from 2015 to train and evaluate machine learning models. It compares Random Forest, Decision Tree, and Logistic Regression, with a particular focus on analysing the impact of feature selection and hyperparameter tuning on prediction quality and training time.

The evaluation includes F1-score, ROC-AUC, PR-AUC, precision, recall, balanced accuracy, and the ROC-AUC gap between training and validation data. Data preparation and chronological splitting are designed to prevent information leakage and ensure that the final evaluation is performed on a separate test set.

**Scope:** The project focuses exclusively on flights included in the 2015 dataset. It does not aim to predict delays for future years or provide real-time flight predictions.

## Dataset

**Source:** [U.S. DOT Flight Delays Kaggle](https://www.kaggle.com/datasets/usdot/flight-delays)

**Coverage:** U.S. domestic flights during 2015.

**Size:** Approximately 5.8 million flight records.

The original dataset contains the following files:

-   `flights.csv` - flight schedules, delays, airport identifiers, and other flight information.
-   `airlines.csv` - airline identifiers and names.
-   `airports.csv` - airport identifiers and information.

An additional airport reference table, **Master Coordinate**, provided by the U.S. Bureau of Transportation Statistics (BTS), is used to map numeric airport identifiers to IATA codes and obtain airport coordinates.

-   [BTS -- Master Coordinate
    table](https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=N8vn6v10+f722146+gnoyr5&gnoyr_VQ=FLL)

The downloaded table is stored locally as `master.csv` in the `data/` directory and is used during data preparation.

## Technologies

The project is implemented in Python, with Streamlit used for the interactive web application.

### Core technologies

- **Python** — main programming language
- **Streamlit** — interactive web application

### Data processing and storage

- **pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **PyArrow** — Parquet data storage
- **KaggleHub** — dataset download
- **TimezoneFinder** — airport time zone resolution

### Machine learning and visualization

- **scikit-learn** — machine learning models, preprocessing, and evaluation
- **Plotly** — interactive charts and visualizations
- **joblib** — saving and loading trained models

Exact dependency versions are listed in `requirements.txt`.

## Project structure

``` text
FlightDelay-Lab/
├── public/                # Images for README
├── data/                  # Raw and processed datasets (gitignored)
├── notebooks/             # Exploratory data analysis
├── backend/               # Data preparation, training, tuning, and evaluation
├── app/                   # Streamlit application
├── models/                # Trained machine learning models
├── results/               # Experiment configurations and evaluation results
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

-   `data/` -- raw and processed flight datasets generated during preparation.
-   `notebooks/` -- analysis of the dataset, missing values, features, and data splits.
-   `backend/` -- scripts for data preparation, feature engineering, model training, hyperparameter tuning, and final evaluation.
-   `app/` -- Streamlit pages for data exploration, predictions, experiments, and model comparison.
-   `models/` -- trained models saved for later use.
-   `results/` -- experiment configurations, metrics, and final model comparisons (in `.csv` format).

The `data/`, `models/`, and `results/` directories are not included in the repository. They are automatically created during data preparation, model training, and final evaluation.

## Requirements

Before running the project, make sure you have:

-   Python (version specified in the tested environment).
-   Git.
-   Kaggle access, if authentication is required to download the dataset.

All required Python packages are listed in `requirements.txt`.

## Installation and setup

### 1. Clone the repository

``` bash
git clone <REPOSITORY_URL>
cd FlightDelay-Lab
```

### 2. Create a virtual environment

``` bash
python -m venv .venv
```

Activate it on Windows:

``` bash
.venv\Scripts\activate
```

On Linux or macOS:

``` bash
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

Run the following commands from the repository root directory.

### 1. Prepare data

The data preparation script supports two modes:

- `dev` – prepares a smaller dataset for development and experimentation.
- `final` – prepares the full dataset for final model training and evaluation.

To prepare the development dataset:

```bash
python backend/prepare_data.py --mode dev
```

To prepare the full dataset:

```bash
python backend/prepare_data.py --mode final
```

You can also use the `--sample` argument to process only a specified number of rows if you can`t run all dataset rows:
```bash
python backend/prepare_data.py --mode dev --sample 100000
```

### 2. Run experiments and tune hyperparameters

``` bash
python backend/tune_models.py
```

This step trains and evaluates the selected model configurations on the validation data. The selected configurations and experiment results are saved for subsequent use.

### 3. Train and evaluate the final models

``` bash
python backend/train_final.py
```

This step trains the final models using the selected configurations and evaluates them on the held-out test set.

### 4. Start the Streamlit application

``` bash
streamlit run app/home.py
```

Once the application starts, open the local URL displayed in the terminal to access FlightDelay Lab in your browser.

## Results

Two feature configurations were evaluated: a base configuration containing 12 features and an expanded configuration containing 16 features, including information about the previous flight operated by the same aircraft. This experiment was conducted to examine the contribution of previous-flight information to prediction performance.

Random Forest, Decision Tree, and Logistic Regression were compared across both feature configurations using the same evaluation period. The results are presented in the table below.

**Feature configuration comparison**

| Feature set | Model | Accuracy | Balanced accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Base (12 features) | Logistic Regression | 69.90% | 56.04% | 22.49% | 35.60% | 27.57% | 0.605 | 0.214 |
| Base (12 features) | Decision Tree | 69.35% | 55.07% | 21.46% | 34.01% | 26.31% | 0.588 | 0.207 |
| Base (12 features) | Random Forest | 78.33% | 54.17% | 25.85% | 18.55% | 21.60% | 0.616 | 0.228 |
| Base (12 features) | Dummy Classifier | 83.91% | 50.00% | 0.00% | 0.00% | 0.00% | 0.500 | 0.161 |
| Base + previous-flight features (16) | Random Forest | 85.62% | 68.85% | 56.82% | 44.12% | 49.67% | 0.784 | 0.534 |
| Base + previous-flight features (16) | Decision Tree | 85.04% | 68.27% | 54.37% | 43.56% | 48.37% | 0.768 | 0.512 |
| Base + previous-flight features (16) | Logistic Regression | 83.13% | 64.34% | 46.87% | 36.64% | 41.13% | 0.702 | 0.371 |
| Base + previous-flight features (16) | Dummy Classifier | 83.91% | 50.00% | 0.00% | 0.00% | 0.00% | 0.500 | 0.161 |

Values are rounded from `results/feature_comparison.csv`. The dataset is imbalanced, so the baseline achieves high accuracy by predicting every flight as not delayed; accuracy alone is therefore not a useful measure of model quality.

Adding previous-flight features improves the measured results for all three models. Random Forest with the expanded feature set achieves the strongest scores across the reported metrics.

## Limitations and future work

### Limitations

-   The dataset contains only U.S. domestic flights from 2015, so the results are limited to this period and geographical region.
-   Weather information, such as rain, fog, storms, and wind, is not included, although these conditions can significantly affect flight delays.
-   The models use information available before the scheduled departure and do not account for every factor that may influence arrival delays.
-   The project is intended for educational and experimental purposes and is not designed for direct production use or real-time predictions.

### Future work

Possible extensions include:

-   Integrating weather data, for example from NOAA.
-   Expanding the dataset to include multiple years.
-   Including public holidays and additional calendar-related features.
-   Using SHAP to explain individual predictions and feature
    contributions.
-   Predicting the actual number of delay minutes as a regression
    problem.
-   Exploring distributed data processing and model training with Apache
    Spark or Dask.

## Screenshots

This pictures showing FlightDelay Lab UI.

### Home screen

The landing page displayed when users open the Streamlit application.

![Home screen](./screenshots/homescreen.png)

### Prediction page

Allows users to predict whether a flight is likely to arrive at least 15 minutes late.

![Prediction page](./screenshots/prediction.png)

### Feature importance page

Shows the relative importance of each feature and how much it contributes to the model's predictions.

![Feature importance page](./screenshots/features.png)

## License

This project is licensed under the terms described in the [LICENSE](LICENSE) file.
