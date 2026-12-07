# Cancer_Cell_Prediction
# Cancer Cell Prediction

A Python machine learning script that trains a Support Vector Machine (SVM) classifier on the scikit-learn Breast Cancer dataset using two features and visualizes the decision boundaries along with a sample prediction.

## Overview

[Cancer_Cell_Prediction.py](Cancer_Cell_Prediction.py) performs the following steps:

1. **Dataset Loading**: Loads the Breast Cancer dataset using `sklearn.datasets.load_breast_cancer()`.
2. **Feature Selection**: Extracts the first two features (`cancer.data[:, :2]`, corresponding to **Radius** and **Texture**) as `x` and `cancer.target` as `y`, and prints `cancer.target_names`.
3. **Missing Value Check**: Converts `x` into a `pandas.DataFrame` and visualizes null values with `seaborn.heatmap(xdf.isnull())`.
4. **Train/Test Split**: Splits the dataset into 80% training and 20% testing data (`test_size=.2`) via `train_test_split`.
5. **Model Training**: Trains an `SVC` model from `sklearn.svm` with `kernel="rbf"`, `gamma=.5`, and `C=1` on the training set.
6. **Decision Boundary Visualization & Sample Prediction**:
   - Plots the SVM decision boundary using `DecisionBoundaryDisplay.from_estimator` (with `response_method="predict"`) and overlays the dataset points (`plt.scatter(x[:, 0], x[:, 1], c=y, s=20)`).
   - Predicts the class for the sample input `[[17, 20]]` and prints the prediction (`yp`).
   - Plots the decision boundary again with a `['red', 'green']` colormap and highlights the sample point `(17, 20)` in pink.

## Requirements

- Python 3.x
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Install dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

Run the script from the project directory:

```bash
python Cancer_Cell_Prediction.py
```

## Project Structure

- `Cancer_Cell_Prediction.py` — Main script for loading data, training the RBF-kernel SVM, plotting decision boundaries, and predicting on a sample input.
- `README.md` — Project documentation.
