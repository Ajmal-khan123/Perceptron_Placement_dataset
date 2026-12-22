# Campus Placement Prediction with a Perceptron

A beginner machine learning project that explores student placement data and uses a Perceptron to predict whether a student gets placed.

## Dataset

`Placement_Data_Full_Class.csv` contains 215 student records with academic scores, work experience, specialisation, placement status and salary. Place the file in the same folder as the notebook.

## What the notebook does

**Part 1: Exploring marks and salary**
- Fills 67 missing salary values with the mean salary
- Plots relationships between `gender`, `degree_p`, `mba_p` and `salary` (histogram, heatmap, scatter and regression plots)
- Fits a Linear Regression model on salary (not yet evaluated)

**Part 2: Predicting placement**
- Features: `gender`, `hsc_p` (higher secondary percentage), `workex`
- Target: `status` (Placed = 1, Not Placed = 0)
- Encodes categories as numbers, splits the data 80/20 (`random_state=42`), scales the features and trains a `Perceptron`

## Results (43 test students)

| Metric | Score |
|---|---|
| Accuracy | 65.12% |
| Precision | 73.53% |
| Baseline accuracy (always predict "Placed") | 72.09% |

The model does **not yet beat the simple baseline**, so it should be treated as a learning exercise and not used for real decisions. The baseline is derived from the reported accuracy and precision.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend jupyter
jupyter notebook Perceptron_about_Placed.ipynb
```

## Limitations and next steps

- Use `scaler.transform` on the test set instead of `fit_transform`
- Try more features, such as `ssc_p`, `degree_p` and `etest_p`
- Compare with Logistic Regression and use cross-validation
- Report recall, F1 score and a confusion matrix
- Model salary using placed students only
- Finish the decision boundary plot, which is currently commented out (it needs two features)

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, mlxtend
