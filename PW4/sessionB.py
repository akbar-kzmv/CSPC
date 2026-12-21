from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# B1: use the chemistry measurements, and keep the cultivar labels hidden.
wine = load_wine(as_frame=True)
X = wine.data
print(wine.DESCR)
print("Measurements:\n", X.describe().round(2).to_string())

# B2: PCA centres the columns, but does not put them on equal scales.
pca_raw = PCA()
pca_raw.fit(X)
raw_loadings = pd.Series(pca_raw.components_[0], index=X.columns)
print("Raw PC1 explained variance:", pca_raw.explained_variance_ratio_[0])
print("Raw PC1 loadings, largest first:\n",
      raw_loadings.reindex(raw_loadings.abs().sort_values(ascending=False).index))

# B3: scale first, then compare all thirteen principal components.
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("Scaled means:", np.round(Z.mean(axis=0), 3))
print("Scaled standard deviations:", np.round(Z.std(axis=0), 3))

pca = PCA()
scores = pca.fit_transform(Z)
ratios = pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)
variance_table = pd.DataFrame({
    "PC": np.arange(1, len(ratios) + 1),
    "explained": ratios,
    "cumulative": cumulative,
})
print("PCA variance:\n", variance_table.round(3).to_string(index=False))
print("PCs needed for 90%:", np.searchsorted(cumulative, 0.9) + 1)
print("PC1 + PC2:", cumulative[1])
variance_table.to_csv("results/B_variance.csv", index=False)

loadings = pd.DataFrame(pca.components_[:2].T, index=X.columns,
                        columns=["PC1", "PC2"])
print("PC1 loadings:\n", loadings.sort_values("PC1").round(3))
print("PC2 loadings:\n", loadings.sort_values("PC2").round(3))
loadings.to_csv("results/B_loadings.csv")

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(variance_table["PC"], ratios, label="Each PC")
ax.plot(variance_table["PC"], cumulative, "o-", label="Cumulative")
ax.axhline(0.9, color="red", linestyle="--", label="90%")
ax.set(xlabel="Principal component", ylabel="Fraction of variance")
ax.set_xticks(variance_table["PC"])
ax.legend()
fig.tight_layout()
fig.savefig("figures/B_scree.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=25)
ax.set(xlabel="PC1", ylabel="PC2", title="Wines before seeing cultivar labels")
fig.tight_layout()
fig.savefig("figures/B_PCA_unlabelled.png", dpi=160)
plt.close(fig)

# B4: one start can converge to a different answer from another.
starts = []
for seed in range(8):
    trial = KMeans(n_clusters=3, init="k-means++", n_init=1,
                   max_iter=300, random_state=seed)
    trial.fit(Z)
    starts.append({"seed": seed, "inertia": trial.inertia_})
print("Different starts:\n", pd.DataFrame(starts).round(2).to_string(index=False))

inertia_rows = []
for k in range(1, 11):
    trial = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   max_iter=300, random_state=0)
    trial.fit(Z)
    inertia_rows.append({"k": k, "inertia": trial.inertia_})
inertia_table = pd.DataFrame(inertia_rows)
print("Elbow data:\n", inertia_table.round(2).to_string(index=False))
inertia_table.to_csv("results/B_elbow.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(inertia_table["k"], inertia_table["inertia"], "o-")
ax.set(xlabel="Number of clusters k", ylabel="Inertia")
fig.tight_layout()
fig.savefig("figures/B_elbow.png", dpi=160)
plt.close(fig)

# Choose k after looking at the elbow. Three is the candidate examined here.
chosen_k = 3
km = KMeans(n_clusters=chosen_k, init="k-means++", n_init=10,
            max_iter=300, random_state=0)
km.fit(Z)
print("Selected inertia:", km.inertia_, "iterations:", km.n_iter_)

# B5: turn the centres back into the wine measurements' original units.
print("Cluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
print("Centres in original units:\n", centres.round(2).to_string(index=False))
centres.to_csv("results/B_centres.csv", index_label="cluster")

fig, ax = plt.subplots(figsize=(7, 5))
points = ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, s=25)
ax.set(xlabel="PC1", ylabel="PC2", title="K-Means clusters in the PCA view")
fig.colorbar(points, ax=ax, label="Cluster number")
fig.tight_layout()
fig.savefig("figures/B_PCA_clusters.png", dpi=160)
plt.close(fig)

# B6: only now inspect the known cultivars. Cluster numbers are arbitrary.
cultivar = wine.target


def compare_to_cultivar(name, labels):
    table = pd.crosstab(cultivar, pd.Series(labels, name="cluster"))
    print(name, "\n", table)
    agreement = table.max(axis=0).sum() / len(cultivar)
    return {"method": name, "agreement": agreement}


raw = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
two_pc = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(
    scores[:, :2]
)
agreement_table = pd.DataFrame([
    compare_to_cultivar("scaled 13 features", km.labels_),
    compare_to_cultivar("raw 13 features", raw),
    compare_to_cultivar("first 2 PCs", two_pc),
])
print("Agreement with cultivars:\n", agreement_table.round(3).to_string(index=False))
agreement_table.to_csv("results/B agreement.csv", index=False)
