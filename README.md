# Employee Turnover Analytics Dashboard

Interactive dashboard for the CS307 project "Employee Turnover Analysis" (IBM HR Analytics dataset, 1,470 employees).

**Live:** https://adhamel-anany.github.io/employee-turnover-dashboard/

![Dashboard preview](preview.png)

## Pages
- **Overview**: attrition by department, job role, age, overtime, marital status and business travel.
- **Risk Factors**: experience, satisfaction, job-hopping, tenure, pay, and the hypothesis test results.
- **Employee Segments**: PCA projection and K-Means segments of the employees.
- **Predict Risk**: logistic regression (11 selected features, test ROC-AUC 0.81) that estimates one employee's probability of leaving.

Filters (department, gender, age group, overtime) update every chart. Works on laptops and phones.

## How it is connected to the notebook

```
Colab notebook  ->  Part 8, step 5 (export cell)  ->  index.html  ->  GitHub Pages
```

The last cell of the notebook (Part 8, step 5) runs [`dashboard/export_dashboard.py`](dashboard/export_dashboard.py). It does not train anything new: it takes the objects the notebook already created

| Object | From | Used for |
|---|---|---|
| `fe` | Part 3 | the 1,470 employees and their engineered features |
| `X_train_pca`, `X_test_pca`, `n_90`, `kmeans` | Part 7 | PC1/PC2 and the K-Means segment of every employee |
| `risk_model`, `test_auc` | Part 8 | coefficients of the Logistic Regression |

and saves them as JSON inside [`dashboard/template.html`](dashboard/template.html), which gives `index.html`. The page draws the charts and computes the prediction in the browser with the model's own formula:

p = 1 / (1 + e^-(b0 + sum(b_i * (x_i - mean_i) / std_i)))

so the Predict page gives the same probability as the model in the notebook.

**To update the dashboard:** run all the cells in Colab, then upload the downloaded `index.html` to this repository.

## Files
| File | What it is |
|---|---|
| `index.html` | the dashboard (one self-contained file, no external libraries) |
| `dashboard/export_dashboard.py` | the export cell of the notebook |
| `dashboard/template.html` | page layout, styles and charts (HTML, CSS and JavaScript); `__DATA__` is replaced by the exported results |
