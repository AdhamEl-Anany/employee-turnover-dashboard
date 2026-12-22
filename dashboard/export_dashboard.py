# Part 8, step 3: Export to the web dashboard
# Takes the results that already exist in the notebook and writes index.html.
# Variables used (from earlier parts):
#   fe                -> Part 3: cleaned data + engineered features (one row per employee)
#   selected_features -> Part 4: the 11 selected features
#   X_train_pca, X_test_pca, n_90, kmeans -> Part 7: standardized features, 90% rule, K-Means model
#   risk_model, test_auc -> Part 8: StandardScaler + LogisticRegression pipeline and its test ROC-AUC
import json
import urllib.request
from sklearn.decomposition import PCA

TEMPLATE_URL = ('https://raw.githubusercontent.com/AdhamEl-Anany/'
                'employee-turnover-dashboard/main/dashboard/template.html')

# 1) PCA for every employee: fitted on the train set only (as in Part 7), applied to all 1,470
X_all_pca = pd.concat([X_train_pca, X_test_pca]).loc[fe.index]
pca_2d = PCA(n_components=2, random_state=42).fit(X_train_pca)
pcs_all = pd.DataFrame(pca_2d.transform(X_all_pca), index=fe.index, columns=['PC1', 'PC2'])
# the sign of a component is arbitrary: orient PC1 with Age and PC2 so Sales Representatives are negative
if np.corrcoef(pcs_all['PC1'], fe['Age'])[0, 1] < 0:
    pcs_all['PC1'] *= -1
if pcs_all.loc[fe['JobRole'] == 'Sales Representative', 'PC2'].mean() > 0:
    pcs_all['PC2'] *= -1

# 2) K-Means segment of every employee (same 9-component space and model as Part 7)
pca_k = PCA(n_components=n_90, random_state=42).fit(X_train_pca)
segment_id = pd.Series(kmeans.predict(pca_k.transform(X_all_pca)), index=fe.index)

def segment_name(rows):
    if (rows['JobRole'] == 'Sales Representative').mean() > 0.9:
        return 'Sales Representatives'
    if (rows['JobRole'] == 'Laboratory Technician').mean() > 0.9:
        return 'Laboratory Technicians'
    return None

names = {c: segment_name(fe[segment_id == c]) for c in sorted(segment_id.unique())}
others = [c for c, n in names.items() if n is None]
richest = max(others, key=lambda c: fe.loc[segment_id == c, 'MonthlyIncome'].median())
for c in others:
    names[c] = 'Senior high earners' if c == richest else 'Mid-level employees'

# 3) Rows sent to the dashboard
columns = ['Attrition', 'Age', 'AgeGroup', 'Gender', 'Department', 'JobRole', 'JobLevel', 'OverTime',
           'MaritalStatus', 'BusinessTravel', 'MonthlyIncome', 'TotalWorkingYears', 'ExperienceGroup',
           'YearsAtCompany', 'SatisfactionScore', 'SatisfactionLevel', 'DistanceFromHome',
           'YearsPerCompanyGroup', 'PaidVsRole']
rows = fe[columns].copy()
rows['SatisfactionScore'] = rows['SatisfactionScore'].round(2)
rows['PC1'] = pcs_all['PC1'].round(3)
rows['PC2'] = pcs_all['PC2'].round(3)
rows['Segment'] = segment_id.map(names)
rows = rows.reset_index(drop=True)

# 4) The model: the dashboard computes p = 1 / (1 + exp(-(b0 + sum(b_i * (x_i - mean_i) / std_i))))
scaler_step = risk_model.named_steps['standardscaler']
logreg_step = risk_model.named_steps['logisticregression']

pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
x_lo, x_hi = pad(pcs_all['PC1'].min(), pcs_all['PC1'].max())
y_lo, y_hi = pad(pcs_all['PC2'].min(), pcs_all['PC2'].max())

dashboard_data = {
    'cols': list(rows.columns),
    'rows': rows.astype(object).where(rows.notna(), None).values.tolist(),
    'model': {
        'features': list(selected_features),
        'mean': scaler_step.mean_.round(6).tolist(),
        'scale': scaler_step.scale_.round(6).tolist(),
        'coef': logreg_step.coef_[0].round(6).tolist(),
        'intercept': float(logreg_step.intercept_[0]),
    },
    'pca_ev': [round(float(v), 4) for v in pca_2d.explained_variance_ratio_],
    'pc_range': [round(float(v), 2) for v in (x_lo, x_hi, y_lo, y_hi)],
    'auc': round(float(test_auc), 3),
}

# 5) Fill the template and save the dashboard
template = urllib.request.urlopen(TEMPLATE_URL).read().decode('utf-8')
html = template.replace('__DATA__', json.dumps(dashboard_data, separators=(',', ':'), default=int))
with open('index.html', 'w', encoding='utf-8') as f:
    f.write(html)

print(f'Employees exported: {len(rows)}')
print('Segments:', rows.groupby('Segment')['Attrition'].agg(['size', 'mean']).round(3).to_dict('index'))
print(f'Model features: {len(selected_features)} | test ROC-AUC: {test_auc:.3f}')
print(f'index.html written ({len(html) / 1024:.0f} KB)')

try:
    from google.colab import files  # in Colab: download the file
    files.download('index.html')
except ImportError:
    pass
