from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def adjusted_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def classification_row(name, truth, prediction):
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {
        "model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": accuracy_score(truth, prediction),
        "precision": precision_score(truth, prediction, zero_division=0),
        "recall": recall_score(truth, prediction, zero_division=0),
        "F1": f1_score(truth, prediction, zero_division=0),
    }


# A2: clean before splitting, so identical rows cannot land on both sides.
df = pd.read_csv("data/concrete.csv")
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="strength")
y = df["strength"]
print("Summary:\n", df.describe().round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, column, unit in zip(
    axes, ["cement", "age"], ["kg/m3", "days"]
):
    ax.scatter(df[column], y, s=9, alpha=0.5)
    ax.set(xlabel=f"{column} ({unit})", ylabel="Strength (MPa)")
fig.tight_layout()
fig.savefig("figures/A_strength_scatter.png", dpi=160)
plt.close(fig)

# A3: the test recipes and their strengths stay together.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training/test sizes:", len(X_train), len(X_test))

# A4: fit a plain linear model and examine its errors against age.
linear = LinearRegression()
linear.fit(X_train, y_train)
train_pred = linear.predict(X_train)
test_pred = linear.predict(X_test)
train_r2 = r2_score(y_train, train_pred)
linear_table = pd.DataFrame([{
    "train_RMSE": rmse(y_train, train_pred),
    "test_RMSE": rmse(y_test, test_pred),
    "test_MAE": mean_absolute_error(y_test, test_pred),
    "train_R2": train_r2,
    "train_adjusted_R2": adjusted_r2(train_r2, len(X_train), X.shape[1]),
    "test_R2": r2_score(y_test, test_pred),
}])
print("Linear model:\n", linear_table.round(3).to_string(index=False))
print("Intercept (MPa):", linear.intercept_)
print("Coefficients:\n", pd.Series(linear.coef_, index=X.columns).round(4))
linear_table.to_csv("results/A_linear.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X_test["age"], y_test - test_pred, s=13, alpha=0.6)
ax.axhline(0, color="black", lw=1)
ax.set_xscale("log")
ax.set(xlabel="Age (days, log scale)", ylabel="True - predicted (MPa)")
fig.tight_layout()
fig.savefig("figures/A_residuals_age.png", dpi=160)
plt.close(fig)

# A5: add powers and interactions, then compare train and test results.
poly_rows = []
for degree in [1, 2, 3, 4]:
    poly = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(), LinearRegression(),
    )
    poly.fit(X_train, y_train)
    pred_train = poly.predict(X_train)
    pred_test = poly.predict(X_test)
    p = poly[0].n_output_features_
    r2_train = r2_score(y_train, pred_train)
    poly_rows.append({
        "degree": degree, "features": p,
        "train_RMSE": rmse(y_train, pred_train),
        "test_RMSE": rmse(y_test, pred_test),
        "train_R2": r2_train,
        "train_adjusted_R2": adjusted_r2(r2_train, len(X_train), p),
        "test_R2": r2_score(y_test, pred_test),
    })
poly_table = pd.DataFrame(poly_rows)
print("Polynomial models:\n", poly_table.round(3).to_string(index=False))
poly_table.to_csv("results/A_polynomials.csv", index=False)

# A6: a different target: does this mix reach 40 MPa?
classes = (df["strength"] >= 40).astype(int)
print("Class proportions:\n", classes.value_counts(normalize=True).sort_index())
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, classes, test_size=0.2, random_state=42, stratify=classes
)

knn_rows = []
for k in [1, 3, 5, 7, 15, 25, 51, 101]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    model.fit(Xc_train, c_train)
    knn_rows.append({"K": k, "train": model.score(Xc_train, c_train),
                     "test": model.score(Xc_test, c_test)})
knn_table = pd.DataFrame(knn_rows)
print("KNN sweep:\n", knn_table.round(3).to_string(index=False))
knn_table.to_csv("results/A_K_sweep.csv", index=False)
chosen_k = int(knn_table.loc[knn_table["test"].idxmax(), "K"])
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k))
knn.fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=chosen_k)
knn_unscaled.fit(Xc_train, c_train)
print("Chosen K:", chosen_k)
print("KNN test accuracy with/without scaling:",
      knn.score(Xc_test, c_test), knn_unscaled.score(Xc_test, c_test))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(knn_table["K"], knn_table["train"], "o-", label="train")
ax.plot(knn_table["K"], knn_table["test"], "o-", label="test")
ax.set_xscale("log")
ax.set(xlabel="K neighbours", ylabel="Accuracy")
ax.legend()
fig.tight_layout()
fig.savefig("figures/A_K_sweep.png", dpi=160)
plt.close(fig)

split_scores = []
for seed in range(5):
    Xa, Xb, ya, yb = train_test_split(
        X, classes, test_size=0.2, random_state=seed, stratify=classes
    )
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k))
    model.fit(Xa, ya)
    split_scores.append(model.score(Xb, yb))
print("Five KNN splits:", np.round(split_scores, 3),
      "spread (sample SD):", np.std(split_scores, ddof=1))

tree_rows = []
depths = [1, 2, 3, 4, 5, 6, 8, None]
for depth in depths:
    model = DecisionTreeClassifier(criterion="entropy", max_depth=depth,
                                   random_state=0)
    model.fit(Xc_train, c_train)
    tree_rows.append({"depth": str(depth), "leaves": model.get_n_leaves(),
                      "train": model.score(Xc_train, c_train),
                      "test": model.score(Xc_test, c_test)})
tree_table = pd.DataFrame(tree_rows)
print("Tree sweep:\n", tree_table.round(3).to_string(index=False))
tree_table.to_csv("results/A_depth_sweep.csv", index=False)
# Depth 5 gives a tree that can still be inspected; the full tree is also
# reported above, so its higher score on this particular split is visible.
best_depth = 5
tree = DecisionTreeClassifier(criterion="entropy", max_depth=best_depth,
                              random_state=0)
tree.fit(Xc_train, c_train)
print("Chosen depth:", best_depth)
print("Top of tree:\n", export_text(tree, feature_names=list(X.columns),
                                   max_depth=2))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(len(depths)), tree_table["train"], "o-", label="train")
ax.plot(range(len(depths)), tree_table["test"], "o-", label="test")
ax.set_xticks(range(len(depths)), tree_table["depth"])
ax.set(xlabel="Maximum tree depth", ylabel="Accuracy")
ax.legend()
fig.tight_layout()
fig.savefig("figures/A_depth_sweep.png", dpi=160)
plt.close(fig)

# A7: class 1 means strong enough, so FP means weak concrete called safe.
metrics = pd.DataFrame([
    classification_row("KNN", c_test, knn.predict(Xc_test)),
    classification_row("tree", c_test, tree.predict(Xc_test)),
])
print("Classification metrics:\n", metrics.round(3).to_string(index=False))
metrics.to_csv("results/A metrics.csv", index=False)

prob_safe = knn.predict_proba(Xc_test)[:, 1]
threshold_rows = []
for threshold in [0.3, 0.5, 0.7, 0.9]:
    pred = (prob_safe >= threshold).astype(int)
    threshold_rows.append({"threshold": threshold,
                           **classification_row("KNN", c_test, pred)})
threshold_table = pd.DataFrame(threshold_rows)
print("Threshold comparison:\n", threshold_table.round(3).to_string(index=False))
threshold_table.to_csv("results/A_thresholds.csv", index=False)

# A8: compare several meanings of 'important'.
standardised = make_pipeline(StandardScaler(), LinearRegression())
standardised.fit(X_train, y_train)
knn_perm = permutation_importance(knn, Xc_test, c_test, scoring="f1",
                                  n_repeats=20, random_state=0)
tree_perm = permutation_importance(tree, Xc_test, c_test, scoring="f1",
                                   n_repeats=20, random_state=0)
importance = pd.DataFrame({
    "feature": X.columns,
    "raw_coef": linear.coef_,
    "standardised_coef": standardised[-1].coef_,
    "tree_importance": tree.feature_importances_,
    "KNN_permutation": knn_perm.importances_mean,
    "KNN_perm_SD": knn_perm.importances_std,
    "tree_permutation": tree_perm.importances_mean,
    "tree_perm_SD": tree_perm.importances_std,
})
print("Feature importance:\n", importance.round(3).to_string(index=False))
importance.to_csv("results/A_importance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, column, title in zip(
    axes,
    ["standardised_coef", "tree_importance", "KNN_permutation"],
    ["Standardised regression", "Tree entropy", "KNN permutation F1"],
):
    ax.bar(importance["feature"], importance[column])
    ax.tick_params(axis="x", rotation=65)
    ax.set_title(title)
fig.tight_layout()
fig.savefig("figures/A_importance.png", dpi=160)
plt.close(fig)
