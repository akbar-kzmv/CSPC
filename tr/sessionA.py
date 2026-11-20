import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

K = 7
DEPTH = 5
THRESHOLD = 0.9
os.makedirs('results', exist_ok=True)
df = pd.read_csv('data/concrete.csv')
missing = df.isna().sum()
duplicates = int(df.duplicated().sum())
print('Duplicates:', duplicates)
print('Missing values:\n', missing)
missing.to_csv('results/A_missing.csv', header=['missing'])
if missing.sum() != 0:
    raise ValueError('Missing values found: choose and document a cleaning policy before continuing.')
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns='strength')
y = df['strength']
summary = df.describe()
print(summary)
summary.to_csv('results/A_description.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col, unit in zip(axes, ['cement', 'age'], ['kg/m³', 'days']):
    ax.scatter(df[col], y, s=12, alpha=0.45)
    ax.set(xlabel=f'{col} ({unit})', ylabel='Strength (MPa)')
fig.tight_layout()
fig.savefig('results/A_relationships.png', dpi=160)
plt.close(fig)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('Train:', X_train.shape, 'Test:', X_test.shape)

def regression_metrics(model, p, name):
    train = model.predict(X_train)
    test = model.predict(X_test)
    r2 = r2_score(y_train, train)
    n = len(y_train)
    adjusted = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else np.nan
    return dict(model=name, p=p, train_RMSE=np.sqrt(mean_squared_error(y_train, train)), test_RMSE=np.sqrt(mean_squared_error(y_test, test)), test_MAE=mean_absolute_error(y_test, test), train_R2=r2, train_adjusted_R2=adjusted, test_R2=r2_score(y_test, test))

linear = LinearRegression()
linear.fit(X_train, y_train)
linear_table = pd.DataFrame([regression_metrics(linear, X.shape[1], 'Linear')])
linear_table.to_csv('results/A_linear.csv', index=False)
equation = f'strength (MPa) = {linear.intercept_:.6f}'
for col, coefficient in zip(X.columns, linear.coef_):
    equation += f' {coefficient:+.6f} * {col}'
with open('results/A_equation.txt', 'w') as f:
    f.write(equation + '\nIngredient coefficients: MPa per (kg/m³); age coefficient: MPa/day.\n')
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X_test['age'], y_test - linear.predict(X_test), alpha=0.5, s=15)
ax.axhline(0, color='black', linewidth=1)
ax.set_xscale('log')
ax.set(xlabel='Age (days, logarithmic scale)', ylabel='True minus predicted strength (MPa)')
fig.tight_layout()
fig.savefig('results/A_residuals.png', dpi=160)
plt.close(fig)
rows = []
for degree in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    poly.fit(X_train, y_train)
    rows.append(regression_metrics(poly, poly[0].n_output_features_, f'Degree {degree}'))
poly_table = pd.DataFrame(rows)
poly_table.to_csv('results/A_polynomial.csv', index=False)
y_class = (y >= 40).astype(int)
y_class.value_counts(normalize=True).sort_index().to_csv('results/A_class_proportions.csv', header=['proportion'])
Xc_train, Xc_test, c_train, c_test = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)
rows = []
for k in [1, 3, 5, 7, 15, 25, 51, 101]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    model.fit(Xc_train, c_train)
    rows.append(dict(K=k, train_accuracy=model.score(Xc_train, c_train), test_accuracy=model.score(Xc_test, c_test)))
knn_table = pd.DataFrame(rows)
knn_table.to_csv('results/A_knn_sweep.csv', index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(knn_table.K, knn_table.train_accuracy, 'o-', label='Train')
ax.plot(knn_table.K, knn_table.test_accuracy, 'o-', label='Test')
ax.set_xscale('log')
ax.set(xlabel='K', ylabel='Accuracy')
ax.legend()
fig.tight_layout()
fig.savefig('results/A_knn_sweep.png', dpi=160)
plt.close(fig)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
knn.fit(Xc_train, c_train)
raw_knn = KNeighborsClassifier(n_neighbors=K).fit(Xc_train, c_train)
pd.DataFrame([dict(scaling='Scaled', test_accuracy=knn.score(Xc_test, c_test)), dict(scaling='Unscaled', test_accuracy=raw_knn.score(Xc_test, c_test))]).to_csv('results/A_scaling.csv', index=False)
rows = []
for seed in range(5):
    xa, xb, ya, yb = train_test_split(X, y_class, test_size=0.2, random_state=seed, stratify=y_class)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K)).fit(xa, ya)
    rows.append(dict(random_state=seed, test_accuracy=model.score(xb, yb)))
splits = pd.DataFrame(rows)
splits.to_csv('results/A_split_stability.csv', index=False)
rows = []
for depth in [1, 2, 3, 4, 5, 6, 8, None]:
    model = DecisionTreeClassifier(criterion='entropy', max_depth=depth, min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
    rows.append(dict(max_depth=str(depth), actual_depth=model.get_depth(), leaves=model.get_n_leaves(), train_accuracy=model.score(Xc_train, c_train), test_accuracy=model.score(Xc_test, c_test)))
tree_table = pd.DataFrame(rows)
tree_table.to_csv('results/A_tree_sweep.csv', index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(len(tree_table)), tree_table.train_accuracy, 'o-', label='Train')
ax.plot(range(len(tree_table)), tree_table.test_accuracy, 'o-', label='Test')
ax.set_xticks(range(len(tree_table)), tree_table.max_depth)
ax.set(xlabel='Maximum depth (None = unlimited)', ylabel='Accuracy')
ax.legend()
fig.tight_layout()
fig.savefig('results/A_tree_sweep.png', dpi=160)
plt.close(fig)
tree = DecisionTreeClassifier(criterion='entropy', max_depth=DEPTH, min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
top = export_text(tree, feature_names=list(X.columns), max_depth=2)
print(top)
with open('results/A_tree.txt', 'w') as f:
    f.write(top)

def classification_metrics(name, truth, predicted):
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return dict(model=name, TP=tp, FP=fp, FN=fn, TN=tn, accuracy=accuracy_score(truth, predicted), precision=precision_score(truth, predicted, zero_division=0), recall=recall_score(truth, predicted, zero_division=0), F1=f1_score(truth, predicted, zero_division=0))

metrics = pd.DataFrame([classification_metrics('KNN', c_test, knn.predict(Xc_test)), classification_metrics('Tree', c_test, tree.predict(Xc_test))])
metrics.to_csv('results/A_metrics.csv', index=False)
proba = knn.predict_proba(Xc_test)[:, 1]
thresholds = pd.DataFrame([dict(threshold=t, **classification_metrics('KNN', c_test, (proba >= t).astype(int))) for t in [0.3, 0.5, 0.7, 0.9]])
thresholds.to_csv('results/A_thresholds.csv', index=False)
pd.DataFrame([dict(threshold=THRESHOLD, **classification_metrics('KNN final threshold', c_test, (proba >= THRESHOLD).astype(int)))]).to_csv('results/A_final_threshold.csv', index=False)
standard = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
importance = pd.DataFrame({'feature': X.columns, 'raw_coefficient': linear.coef_, 'standardised_coefficient': standard[-1].coef_, 'tree_importance': tree.feature_importances_})
for name, model in [('knn', knn), ('tree', tree)]:
    perm = permutation_importance(model, Xc_test, c_test, scoring='f1', n_repeats=20, random_state=0)
    importance[name + '_permutation'] = perm.importances_mean
    importance[name + '_permutation_std'] = perm.importances_std
importance.to_csv('results/A_importance.csv', index=False)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, ['standardised_coefficient', 'tree_importance', 'knn_permutation']):
    ax.barh(importance.feature, importance[col])
    ax.set_title(col.replace('_', ' '))
    ax.axvline(0, color='black', linewidth=0.6)
fig.tight_layout()
fig.savefig('results/A_importance.png', dpi=160)
plt.close(fig)
rows = []
for name in ['Log age', 'Log age and water/binder']:
    xa, xb = X_train.copy(), X_test.copy()
    for table in [xa, xb]:
        table['age'] = np.log(table['age'])
        if name == 'Log age and water/binder':
            table['water'] = table['water'] / (table['cement'] + table['slag'] + table['ash'])
    model = LinearRegression().fit(xa, y_train)
    rows.append(dict(model=name, p=xa.shape[1], test_RMSE=np.sqrt(mean_squared_error(y_test, model.predict(xb))), test_R2=r2_score(y_test, model.predict(xb))))
pd.DataFrame(rows).to_csv('results/A_physics_bonus.csv', index=False)
for title, table in [('Linear', linear_table), ('Polynomial', poly_table), ('KNN', knn_table), ('Tree', tree_table), ('Metrics', metrics), ('Thresholds', thresholds), ('Importance', importance)]:
    print(title, '\n', table.to_string(index=False))
with open('results/A_run_summary.txt', 'w') as f:
    f.write(f'Duplicate rows removed: {duplicates}\nClean rows: {len(df)}\nTrain rows: {len(X_train)}\nTest rows: {len(X_test)}\nK: {K}\nDepth: {DEPTH}\nThreshold: {THRESHOLD}\nSplit accuracy range: {splits.test_accuracy.max() - splits.test_accuracy.min():.6f}\nSplit accuracy standard deviation: {splits.test_accuracy.std(ddof=0):.6f}\n')
