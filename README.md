
# Does PCA Preserve Breast Tumor Classification Performance?

Machine Learning Final Project 

Nana Osei Addae Owusu
Fordham University
  
## 1. Project Overview

This project investigates whether Principal Component Analysis (PCA) can reduce the dimensionality of breast tumor data while preserving classification performance.

Three classification algorithms were evaluated with and without PCA:

- Logistic Regression
- Linear Support Vector Machine (SVM)
- Radial Basis Function (RBF) SVM

The study compares six configurations using cross-validation and an independent test set.

## 2. Research Question

**Can PCA reduce feature dimensionality without significantly compromising breast tumor classification performance?**

The project examines explained variance, predictive accuracy, malignant sensitivity, precision, F1-score, ROC-AUC, and computational performance.

## 3. Dataset

The Wisconsin Diagnostic Breast Cancer (WDBC) dataset was obtained from the UCI Machine Learning Repository.

- Total observations: 569
- Numerical features: 30
- Benign tumors: 357
- Malignant tumors: 212
- Training observations: 455
- Testing observations: 114

The diagnosis variable was encoded as:
- Malignant (M) = 1
- Benign (B) = 0

**Dataset source:**  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## 4. Methodology

The experimental procedure included:

1. Data validation and removal of the unique sample identifier.
2. Stratified 80/20 train-test splitting with random seed 42.
3. Standardization using StandardScaler.
4. Optional PCA dimensionality reduction.
5. Training Logistic Regression, Linear SVM, and RBF SVM.
6. Five-fold stratified cross-validation and hyperparameter tuning.
7. Evaluation on an independent test set.

Preprocessing was fitted within the training folds to prevent data leakage.

## 5. PCA Findings

PCA reduced the original 30 features to 17 principal components.

- Original dimensions: 30
- Retained components: 17
- Dimensionality reduction: 43.3%
- Explained variance retained: approximately 99%

## 6. Model Performance

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 0.9958 | 0.9960 | 96.49% |
| Logistic Regression + PCA | 0.9950 | 0.9967 | 98.25% |
| Linear SVM | 0.9944 | 0.9964 | 98.25% |
| Linear SVM + PCA | 0.9951 | 0.9927 | 95.61% |
| RBF SVM | 0.9960 | 0.9957 | 97.37% |
| RBF SVM + PCA | 0.9959 | 0.9970 | 98.25% |

RBF SVM with PCA achieved the highest observed test ROC-AUC of 0.9970.

RBF SVM without PCA achieved the highest mean cross-validation ROC-AUC of approximately 0.9960.

These findings indicate that PCA can preserve strong predictive performance, although its effect varies by algorithm.

## 7. Repository Structure

```text
WDBC-PCA-Classification/
├── data/
│   └── breast_cancer_wisconsin_diagnostic.xlsx
├── src/
│   └── run_project.py
├── results/
│   ├── model_comparison.csv
│   ├── results.json
│   ├── pca_variance.png
│   ├── pca_scatter.png
│   ├── roc_curves.png
│   └── confusion_matrices.png
├── report/
│   └── IEEE research report
├── presentation/
│   └── Final presentation
├── requirements.txt
└── README.md
```

## 8. Installation and Reproduction

Python 3.13 was used for the project execution.

Download or clone the repository:

```bash
git clone https://github.com/naddaeowusu-spec/WDBC-PCA-Classification.git
cd WDBC-PCA-Classification
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the experiment from the repository root:

```bash
python src/run_project.py --input data/breast_cancer_wisconsin_diagnostic.xlsx
```

The program generates:

- Model evaluation results in JSON format
- A CSV model comparison table
- PCA explained-variance plot
- PCA scatterplot
- ROC curves
- Confusion matrices

**Note:** The current script writes generated outputs into `src/` and `src/figures/`. The `results/` folder contains copies of the submitted experimental outputs.

## 9. Discussion and Conclusion

The experiment demonstrates that PCA reduced dimensionality by 43.3% while retaining approximately 99% of the training variance.

Classification performance remained excellent across all six configurations. However, PCA improved some observed test metrics while reducing others, particularly for Linear SVM.

The results support PCA as a potentially useful dimensionality-reduction technique rather than a universally superior preprocessing approach.

The study is limited to one historical dataset and one stratified train-test split. External validation and additional uncertainty analysis would be necessary before considering clinical application.

## 10. References

[1] W. Wolberg et al., "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1993. DOI: 10.24432/C5DW2B.

[2] C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.

[3] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. Springer, 2009.



This project is intended for academic research and educational purposes only. The models have not been clinically validated and should not be used for medical diagnosis.
