# Disease Progression Intelligence: Regression and Model Interpretation

## Project Overview

An end-to-end healthcare data analytics and machine learning project focused on predicting disease progression scores using baseline patient measurements.

This project combines exploratory data analysis, statistical analysis, regression modelling, model evaluation and feature importance to investigate the relationship between patient characteristics and subsequent disease progression.

## Problem Statement

Understanding how baseline patient characteristics relate to future disease progression is an important challenge in healthcare analytics and clinical research.

Traditional statistical approaches and machine learning techniques can help investigate these relationships and evaluate predictive performance.

Can machine learning models predict disease progression scores more accurately than a simple median baseline on previously unseen patients?

## Why It Matters

Data-driven disease progression modelling can potentially support:

- Healthcare data analytics
- Clinical research and exploratory analysis
- Disease progression research
- Identification of predictive patient characteristics
- Predictive modelling in healthcare
- Evidence-based research prioritization
- Interpretable machine learning

Reliable predictive modelling requires more than a high R² score. It also requires appropriate baseline comparisons, independent test evaluation, error analysis and uncertainty assessment.

## Business and Research Questions

- Which baseline patient characteristics are associated with disease progression scores?
- Which regression model achieves the lowest cross-validated prediction error?
- Can machine learning outperform a simple median baseline?
- How well does the selected model generalize to held-out patient records?
- Which features contribute most to model predictions?
- What are the limitations and uncertainties associated with the predictive model?

## Dataset

**Source:** Scikit-learn Diabetes Dataset.

**Original authors:** Efron et al.

**Dataset size:** 442 patient observations.

**Input features:** 10 numerical baseline measurements.

**Target:** A quantitative measure of disease progression one year after baseline.

**Dataset documentation:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html

The dataset is bundled with scikit-learn and can be loaded directly without downloading external files.

Unscaled input features are used for the analytical workflow.

## Dataset Features

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Encoded sex variable |
| bmi | Body mass index |
| bp | Average blood pressure |
| s1 | Total serum cholesterol |
| s2 | Low-density lipoproteins |
| s3 | High-density lipoproteins |
| s4 | Total cholesterol to HDL ratio |
| s5 | Possibly log of serum triglycerides |
| s6 | Blood sugar level |

These baseline measurements are used to investigate their predictive relationship with subsequent disease progression scores.

## Methodology

1. Dataset acquisition and validation
2. Exploratory data analysis
3. Descriptive statistical analysis
4. Feature distribution analysis
5. Correlation analysis
6. Training and test dataset separation
7. Baseline model development
8. Regression model comparison
9. Cross-validation and model selection
10. Held-out test evaluation
11. Residual analysis
12. Bootstrap uncertainty estimation
13. Permutation feature importance
14. Interpretation of analytical findings

## Machine Learning Models

The following regression models were evaluated:

- Median baseline
- Ridge regression
- Random forest regression
- Histogram gradient boosting regression

Model selection was performed using training-set cross-validation. The held-out test dataset was reserved for final performance evaluation.

This approach reduces the risk of overly optimistic performance estimates resulting from test-set-based model selection.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Mean Absolute Error (MAE) | Measures average absolute prediction error |
| R² Score | Measures the proportion of target variation explained by the model relative to a constant-mean prediction |
| Cross-validation | Evaluates model performance across training-data partitions |
| Bootstrap MAE interval | Estimates uncertainty in aggregate prediction error |
| Permutation importance | Evaluates model reliance on individual features |

## Results

Ridge regression was selected through training-set cross-validation.

| Evaluation Metric | Result |
|---|---:|
| Dataset size | 442 |
| Number of input features | 10 |
| Selected model | Ridge regression |
| Median baseline MAE | 62.742 |
| Ridge regression MAE | 42.812 |
| MAE reduction | 31.8% |
| Test R² | 0.454 |
| Bootstrap MAE interval | 36.087–49.788 |
| Most important permutation feature | s1 |

The selected Ridge regression model reduced prediction error by approximately 31.8% compared with the median baseline.

The held-out R² of 0.454 indicates that the model explains approximately 45.4% of the variation in disease progression scores relative to a constant-mean prediction on the test dataset.

Permutation importance identified s1, representing total serum cholesterol, as the most influential feature in this particular model evaluation.

However, feature importance reflects model reliance rather than a causal relationship between cholesterol and disease progression.

The remaining prediction error demonstrates that substantial variation in disease progression remains unexplained.

## Results Visualization

### Actual vs. Predicted Disease Progression

![Actual vs Predicted Disease Progression](reference_results/actual_vs_predicted.png)

This visualization compares observed disease progression scores with model predictions on the held-out test dataset.

Differences between actual and predicted values illustrate the model's prediction errors and limitations.

## Key Research Insights

| Finding | Interpretation |
|---|---|
| Ridge regression outperformed the median baseline | Baseline patient measurements contain useful predictive information |
| Ridge regression was selected over nonlinear models | Greater model complexity does not necessarily improve predictive performance |
| MAE decreased by 31.8% | The selected model improved prediction accuracy relative to the baseline |
| s1 showed the highest permutation importance | The model relied strongly on this feature during evaluation |
| Test R² was 0.454 | Substantial variation remains unexplained |
| Bootstrap MAE interval was 36.087–49.788 | Estimated prediction performance remains subject to sampling uncertainty |

These findings represent statistical associations within a historical research dataset and should not be interpreted as clinical conclusions.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab
- Exploratory Data Analysis
- Statistical Analysis
- Regression Modelling
- Machine Learning
- Model Interpretability
- Healthcare Data Analytics

## Run the Project Using Google Colab

The Jupyter notebook provides the primary analytical workflow and can be executed using Google Colab.

1. Download `Disease_Progression_Intelligence.ipynb` from this repository.
2. Open https://colab.research.google.com/
3. Select **File → Upload notebook**.
4. Upload the downloaded notebook.
5. Select **Runtime → Run all**.
6. Review the generated statistical analyses, visualizations, model comparisons and evaluation results.

The diabetes dataset is bundled with scikit-learn, so no external dataset download is required.

The notebook can be executed using a standard CPU runtime.

## Run Locally (Alternative)

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```

## Repository Structure

```text
disease-progression-intelligence/
├── Disease_Progression_Intelligence.ipynb
├── README.md
├── run.py
├── requirements.txt
├── tests/
├── reference_results/
└── .github/
    └── workflows/
        └── check.yml
```

## Project Outputs

- Dataset quality assessment
- Exploratory data analysis
- Descriptive statistical summaries
- Feature correlation analysis
- Regression model performance comparisons
- Cross-validation results
- Actual versus predicted visualizations
- Residual analysis
- Bootstrap MAE uncertainty estimation
- Permutation feature importance
- CSV analytical results
- JSON evaluation metrics

Reference outputs were generated using the real public benchmark dataset.

## Limitations

- Relatively small dataset containing 442 observations.
- Historical benchmark data may not represent current patient populations.
- Limited number of baseline patient characteristics.
- Random train-test splitting does not establish external or temporal validity.
- Potentially relevant clinical and demographic variables may be unavailable.
- Permutation feature importance does not establish causality.
- Bootstrap MAE intervals describe uncertainty in aggregate model performance rather than individual patient predictions.
- Substantial variation in disease progression remains unexplained.
- The model has not undergone clinical validation.
- Predictions cannot be used for diagnosis, treatment recommendations or individual patient decisions.

## Future Improvements

- Validation using larger healthcare datasets
- External and temporal model validation
- Advanced feature engineering
- Hyperparameter optimization
- Elastic Net and advanced gradient boosting models
- SHAP-based model interpretability
- Individual prediction uncertainty estimation
- Subgroup performance evaluation
- Interactive healthcare analytics dashboards
- Reproducible machine learning pipelines

## Responsible Use

This independent educational portfolio project uses publicly available historical healthcare research data.

It is intended to demonstrate healthcare data analytics, statistical modelling, machine learning, regression analysis and model interpretability skills.

The model is not intended for clinical diagnosis, treatment recommendations, patient management or healthcare decision-making.

Dataset owners retain their respective rights.

## Author

**Anurag Yadav**

M.Tech Bioinformatics | University of Hyderabad

Research interests: Data Science, Machine Learning, Artificial Intelligence, Healthcare Analytics, Bioinformatics and Computational Research.
