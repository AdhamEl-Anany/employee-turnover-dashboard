# Employee Turnover Analytics Dashboard

Interactive dashboard for the CS307 project "Employee Turnover Analysis" (IBM HR Analytics dataset, 1,470 employees).

**Live:** https://adhamel-anany.github.io/employee-turnover-dashboard/

![Dashboard preview](preview.png)

## Pages
- **Overview**: attrition by department, job role, age, overtime, marital status and business travel.
- **Risk Factors**: experience, satisfaction, job-hopping, tenure, pay, and the hypothesis test results.
- **Employee Segments**: PCA projection and K-Means segments of the employees.
- **Predict Risk**: logistic regression (11 selected features, test ROC-AUC 0.81) that estimates one employee's probability of leaving.

Filters (department, gender, age group, overtime) update every chart. The page is a single self-contained `index.html` with no external dependencies.
