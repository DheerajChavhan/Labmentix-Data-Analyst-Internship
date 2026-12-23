# 🎬 MovieIQ — Predictive Analytics on Film Success

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analytics-150458?style=for-the-badge&logo=pandas)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

![Status](https://img.shields.io/badge/Status-Development_Complete-success?style=flat-square)
![Validation](https://img.shields.io/badge/Validation-73%2F73_Passed-brightgreen?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-2000_Movies-blue?style=flat-square)
![Internship](https://img.shields.io/badge/Internship-Labmentix-purple?style=flat-square)

**Transforming movie data into actionable analytical insights through statistical analysis, machine learning and interactive visualization.**

</div>

---

## 📖 Project Overview

MovieIQ is an end-to-end data analytics and machine learning project developed as part of the **Labmentix Data Analyst Internship**.

The project explores the financial performance of movies, investigates relationships between movie characteristics and success, and demonstrates predictive modeling using a Random Forest classifier.

An interactive Streamlit dashboard integrates the complete analytical workflow into a single user-friendly application.

### 🎯 Success Definition

A movie is classified as:

- **Successful (1):** Revenue > Budget
- **Unsuccessful (0):** Revenue ≤ Budget

This definition represents a simplified financial success measure rather than actual net profitability.

---

## 📊 Project Highlights

| Metric | Result |
|:---|---:|
| 🎬 Movies Analyzed | 2,000 |
| ✅ Successful Movies | 1,614 |
| ❌ Unsuccessful Movies | 386 |
| 🎯 Overall Success Rate | 80.70% |
| 🎭 Genre Categories | 10 |
| 📈 Saved Visualizations | 13 |
| 🧪 Statistical Tests | 3 |
| 🌲 Random Forest Trees | 100 |
| ⚙️ Hyperparameter Configurations | 48 |
| 🔄 Cross-Validation Fits | 240 |
| 🛡️ Automated Validation Tests | 73/73 |
| 📊 Validation Pass Rate | 100% |

---

## 🎯 Project Objectives

- Clean and validate movie transaction-level records.
- Explore financial performance and genre-level trends.
- Identify relationships between movie characteristics and success.
- Perform statistical hypothesis testing.
- Develop and evaluate a Random Forest classification model.
- Build an interactive Streamlit analytics dashboard.
- Ensure reproducibility through automated validation.

---

## 🏗️ Project Workflow

```mermaid
flowchart TD
    A[Raw Movie Dataset] --> B[Data Preparation]
    B --> C[Exploratory Data Analysis]
    C --> D[Statistical Hypothesis Testing]
    D --> E[Feature Engineering]
    E --> F[Random Forest Modeling]
    F --> G[Model Evaluation]
    G --> H[Hyperparameter Tuning]
    H --> I[Model Serialization]
    I --> J[Streamlit Dashboard]
    J --> K[Automated Validation]
```

---

## 📂 Dataset Description

The original dataset contains **2,000 movies and 7 features**.

| Feature | Description |
|:---|:---|
| budget | Movie production budget |
| revenue | Movie revenue |
| popularity | Movie popularity score |
| runtime | Movie duration in minutes |
| vote_average | Average audience rating |
| title | Movie title |
| genres | Genre information |
| success | Engineered binary target variable |

### Data Preparation

- Checked missing values and duplicate records.
- Validated positive budget and revenue values.
- Parsed structured genre information.
- Assigned Unknown to missing genre categories.
- Created the binary success target.
- Exported cleaned and genre-specific datasets.

All 2,000 movie records were retained after validation.

---

## 📈 Exploratory Data Analysis

### 1️⃣ Budget vs Revenue

![Budget vs Revenue](Assets/budget_vs_revenue.png)

**Key insight:** Budget and revenue exhibit a strong positive Pearson correlation of approximately **0.7598**.

---

### 2️⃣ Movie Genre Distribution

![Genre Distribution](Assets/genre_distribution.png)

**Key insight:** Romance is the most represented genre, with 220 movies.

---

### 3️⃣ Genre Success Rate

![Genre Success Rate](Assets/genre_success_rate.png)

| Genre | Success Rate |
|:---|---:|
| Drama | 82.23% |
| Horror | 81.91% |
| Animation | 81.28% |
| Unknown | 81.22% |
| Comedy | 81.19% |
| Thriller | 80.93% |
| Romance | 80.91% |
| Adventure | 80.19% |
| Action | 78.65% |
| Science Fiction | 78.54% |

Genre-level success rates are relatively similar across the dataset.

---

### 4️⃣ Movie Characteristics vs Success

| Popularity | Runtime |
|:---:|:---:|
| ![Popularity](Assets/popularity_vs_success.png) | ![Runtime](Assets/runtime_vs_success.png) |

![Vote Average](Assets/vote_average_vs_success.png)

Popularity has the strongest observed linear association with success among popularity, runtime and vote average. However, all three relationships are very weak.

---

### 5️⃣ Correlation Analysis

![Correlation Heatmap](Assets/correlation_heatmap.png)

Revenue was excluded from predictive modeling because it directly determines the target variable and would introduce target leakage.

---

## 🧪 Statistical Hypothesis Testing

A significance level of **α = 0.05** was used.

| Statistical Test | P-value | Decision |
|:---|---:|:---|
| Welch's T-Test | 0.039682 | Reject H₀ |
| Chi-Square Test | 0.994569 | Fail to reject H₀ |
| Chi-Square Sensitivity Test | 0.988072 | Fail to reject H₀ |

![Statistical Test Results](Assets/statistical_test_results.png)

### Key Findings

- Popularity demonstrates a nominally significant difference between successful and unsuccessful movies.
- Cohen's d of approximately 0.117 indicates a very small practical effect.
- Genre does not demonstrate a statistically significant association with movie success.
- Cramér's V of approximately 0.030 indicates a negligible association.
- Excluding the Unknown genre does not change the statistical conclusion.

Statistical significance does not imply causation or strong predictive performance.

---

## 🤖 Machine Learning

### Random Forest Classifier

The predictive pipeline uses the following input features:

- Budget
- Popularity
- Runtime
- Vote Average
- Genre

Genre information is transformed using one-hot encoding within the saved preprocessing pipeline.

### Training Configuration

| Parameter | Value |
|:---|:---|
| Algorithm | Random Forest |
| Training Samples | 1,600 |
| Testing Samples | 400 |
| Train-Test Split | 80:20 |
| Number of Trees | 100 |
| Random State | 42 |
| Cross-Validation | Stratified 5-Fold |
| Optimization Metric | Balanced Accuracy |

### Model Performance

| Metric | Dummy Classifier | Random Forest |
|:---|---:|---:|
| Accuracy | 80.75% | 80.75% |
| Precision | 80.75% | 80.90% |
| Recall | 100.00% | 99.69% |
| F1 Score | 89.35% | 89.32% |
| Balanced Accuracy | 50.00% | 50.49% |
| Macro F1 | 44.67% | 45.93% |
| ROC-AUC | 50.00% | 56.09% |

Precision, recall and F1 score refer to the successful movie class.

![Model Performance](Assets/model_performance_comparison.png)

### ROC Curve

![ROC Curve](Assets/roc_curve.png)

### Confusion Matrix

![Confusion Matrix](Assets/confusion_matrix_comparison.png)

| Actual / Predicted | Unsuccessful | Successful |
|:---|---:|---:|
| Unsuccessful | 1 | 76 |
| Successful | 1 | 322 |

The model correctly classified 323 out of 400 testing observations but correctly identified only 1 out of 77 unsuccessful movies.

---

## 🏆 Feature Importance

![Feature Importance](Assets/feature_importance.png)

| Rank | Feature | Importance |
|:---:|:---|---:|
| 1 | Budget | 23.50% |
| 2 | Popularity | 23.45% |
| 3 | Vote Average | 22.63% |
| 4 | Runtime | 20.16% |
| 5 | Genre | 10.27% |

Impurity-based feature importance does not establish causation or guarantee strong predictive ability.

---

## ⚙️ Hyperparameter Tuning

GridSearchCV was used to evaluate 48 hyperparameter configurations through stratified five-fold cross-validation.

![Hyperparameter Tuning](Assets/hyperparameter_tuning_analysis.png)

| Metric | Result |
|:---|---:|
| Training Balanced Accuracy | 100.00% |
| Validation Balanced Accuracy | 50.18% |
| Generalization Gap | 49.82 percentage points |
| Testing Balanced Accuracy | 50.49% |

Hyperparameter tuning selected the original model configuration and did not improve held-out performance.

The substantial generalization gap indicates overfitting.

---

## 🖥️ Interactive Streamlit Dashboard

MovieIQ provides five integrated dashboard sections.

| Dashboard Page | Functionality |
|:---|:---|
| 🏠 Overview | Dynamic KPIs and filtered dataset preview |
| 📊 Exploratory Analysis | Seven filter-responsive visualizations |
| 🧪 Statistical Tests | Hypotheses, p-values and effect sizes |
| 🤖 Model Performance | Evaluation, errors, feature importance and tuning |
| 🎯 Predict Success | Interactive movie classification form |

### Dashboard Features

- Dark-themed responsive interface.
- Genre and minimum rating filters.
- Dynamic KPI cards.
- Interactive exploratory visualizations.
- Statistical result interpretation.
- Model performance comparison.
- Downloadable prediction errors.
- Movie success prediction form.
- Downloadable prediction results.
- Input validation and model reliability warnings.

---

## 🎯 Sample Prediction

| Input Feature | Value |
|:---|---:|
| Budget | 75,000,000 |
| Popularity | 72.5 |
| Runtime | 125 minutes |
| Vote Average | 7.8 |
| Genre | Action |

| Prediction | Result |
|:---|:---|
| Predicted Outcome | Successful |
| Success Probability Estimate | 73.00% |
| Failure Probability Estimate | 27.00% |

These model probability estimates are uncalibrated and should not be interpreted as reliable real-world financial forecasts.

---

## 🛡️ Project Validation

All 73 automated validation tests passed successfully.

| Validation Category | Passed |
|:---|---:|
| Project Files | 25/25 |
| Chart Availability | 13/13 |
| Dataset Validation | 11/11 |
| Filter Validation | 5/5 |
| Statistical Validation | 3/3 |
| Model Validation | 9/9 |
| Prediction Validation | 6/6 |
| Python Syntax | 1/1 |
| **Total** | **73/73** |

📄 [View Complete Validation Report](Validation/final_validation_results.csv)

---

## 🛠️ Technology Stack

| Technology | Application |
|:---|:---|
| Python | Core programming language |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Hypothesis testing |
| Scikit-learn | Machine learning |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Analytical development |
| Git & GitHub | Version control |

---

## 📁 Project Structure

```text
MovieIQ-Predictive-Analysis/
│
├── .streamlit/
│   └── config.toml
│
├── Assets/
│   └── 13 analytical visualizations
│
├── Data/
│   ├── Raw/
│   │   └── movies.csv
│   └── Processed/
│       └── Cleaned data and analytical results
│
├── Models/
│   ├── random_forest_pipeline.joblib
│   └── model_metadata.json
│
├── Notebooks/
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Statistical_Hypothesis_Testing.ipynb
│   └── 04_Predictive_Modeling.ipynb
│
├── Reports/
│
├── Validation/
│   ├── validate_project.py
│   └── final_validation_results.csv
│
├── MovieIQ.py
├── requirements.txt
└── README.md
```

---

## 📓 Project Notebooks

| Stage | Notebook |
|:---|:---|
| Data Preparation | [View Notebook](Notebooks/01_Data_Preparation.ipynb) |
| Exploratory Data Analysis | [View Notebook](Notebooks/02_Exploratory_Data_Analysis.ipynb) |
| Statistical Testing | [View Notebook](Notebooks/03_Statistical_Hypothesis_Testing.ipynb) |
| Predictive Modeling | [View Notebook](Notebooks/04_Predictive_Modeling.ipynb) |

---

## 🚀 Installation and Setup

### 1. Open the project directory

```bash
cd MovieIQ-Predictive-Analysis
```

### 2. Create a Conda environment

```bash
conda create -n movieiq python=3.12 -y
conda activate movieiq
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the Streamlit application

```bash
python -m streamlit run MovieIQ.py
```

Open the application at:

http://localhost:8501

### 5. Run project validation

```bash
python Validation/validate_project.py
```

### 6. Run the analytical notebooks (optional)

```bash
python -m pip install notebook
python -m notebook
```

Only load the serialized Joblib model from a trusted source.

---

## ⚠️ Model Limitations

- The dataset exhibits substantial class imbalance.
- Available features have weak predictive relationships with success.
- Random Forest accuracy does not exceed the majority-class baseline.
- Unsuccessful movie detection remains extremely poor.
- The model demonstrates substantial overfitting.
- Hyperparameter tuning did not improve performance.
- Predicted probabilities are not calibrated.
- Popularity and vote average may be unavailable before release.
- External validation has not been performed.
- Revenue exceeding budget does not account for all production, marketing and distribution costs.

MovieIQ is intended for educational and analytical demonstration, not real-world investment or production decisions.

---

## 🔮 Future Improvements

- Collect larger and more representative movie datasets.
- Incorporate cast, director and marketing information.
- Investigate class imbalance handling techniques.
- Compare alternative classification algorithms.
- Evaluate probability calibration.
- Include features available before movie release.
- Perform independent external validation.

---

## 📚 Skills Demonstrated

`Data Cleaning` `Data Wrangling` `EDA` `Data Visualization`
`Statistical Analysis` `Hypothesis Testing` `Feature Engineering`
`Machine Learning` `Random Forest` `Model Evaluation`
`Hyperparameter Tuning` `Streamlit` `Automated Testing`
`Python` `Git` `GitHub`

---

## 👨‍💻 Author

**Dheeraj Balasaheb Chavhan**

BE Information Technology | SPPU

Data Analyst Intern — Labmentix

[![GitHub](https://img.shields.io/badge/GitHub-DheerajChavhan-181717?style=for-the-badge&logo=github)](https://github.com/DheerajChavhan)

---

<div align="center">

### 🎬 From Raw Movie Data to Analytical Insights

**Developed as part of the Labmentix Data Analyst Internship.**

⭐ If you find this project useful, consider starring the repository.

</div>