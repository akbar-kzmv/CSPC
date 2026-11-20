import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

CHOSEN_K = 3
os.makedirs('results', exist_ok=True)
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target
print(wine.DESCR)
with open('results/B_dataset.txt', 'w') as f:
    f.write(wine.DESCR)
print(X.describe())
X.describe().to_csv('results/B_description.csv')
pca_raw = PCA().fit(X)
raw_loadings = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(ascending=False)
raw_loadings.to_csv('results/B_raw_loadings.csv', header=['PC1'])
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print('Scaled means:', Z.mean(axis=0))
print('Scaled standard deviations:', Z.std(axis=0))
pca = PCA().fit(Z)
ratios = pd.DataFrame({'component': np.arange(1, X.shape[1] + 1), 'variance_ratio': pca.explained_variance_ratio_, 'cumulative': np.cumsum(pca.explained_variance_ratio_)})
ratios.to_csv('results/B_variance.csv', index=False)
loadings = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=['PC1', 'PC2'])
loadings.sort_values('PC1', ascending=False).to_csv('results/B_loadings_PC1.csv')
loadings.sort_values('PC2', ascending=False).to_csv('results/B_loadings_PC2.csv')
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(ratios.component, ratios.variance_ratio, label='Individual variance')
ax.plot(ratios.component, ratios.cumulative, 'o-', label='Cumulative variance')
ax.axhline(0.9, color='red', linestyle='--', label='90%')
ax.set(xlabel='Principal component', ylabel='Fraction of variance', xticks=ratios.component)
ax.legend()
fig.tight_layout()
fig.savefig('results/B_scree.png', dpi=160)
plt.close(fig)
scores = pca.transform(Z)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=25)
ax.set(xlabel='PC1', ylabel='PC2')
fig.tight_layout()
fig.savefig('results/B_pca_unlabelled.png', dpi=160)
plt.close(fig)
starts = []
for seed in range(8):
    km = KMeans(n_clusters=3, init='k-means++', n_init=1, max_iter=300, random_state=seed).fit(Z)
    starts.append(dict(random_state=seed, inertia=km.inertia_))
pd.DataFrame(starts).to_csv('results/B_initialisations.csv', index=False)
elbow = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, max_iter=300, random_state=0).fit(Z)
    elbow.append(dict(k=k, inertia=km.inertia_))
elbow = pd.DataFrame(elbow)
elbow.to_csv('results/B_elbow.csv', index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(elbow.k, elbow.inertia, 'o-')
ax.set(xlabel='Number of clusters k', ylabel='Inertia', xticks=elbow.k)
fig.tight_layout()
fig.savefig('results/B_elbow.png', dpi=160)
plt.close(fig)
km = KMeans(n_clusters=CHOSEN_K, init='k-means++', n_init=10, max_iter=300, random_state=0).fit(Z)
pd.DataFrame({'cluster': range(CHOSEN_K), 'size': np.bincount(km.labels_, minlength=CHOSEN_K)}).to_csv('results/B_cluster_sizes.csv', index=False)
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
centres.index.name = 'cluster'
centres.to_csv('results/B_centres.csv')
fig, ax = plt.subplots(figsize=(7, 5))
for cluster in range(CHOSEN_K):
    mask = km.labels_ == cluster
    ax.scatter(scores[mask, 0], scores[mask, 1], label=f'Cluster {cluster}', s=25)
ax.set(xlabel='PC1', ylabel='PC2')
ax.legend()
fig.tight_layout()
fig.savefig('results/B_pca_clusters.png', dpi=160)
plt.close(fig)
agreements = []
for name, values in [('Scaled', Z), ('Raw', X), ('Scaled PC1-PC2', scores[:, :2])]:
    model = KMeans(n_clusters=3, init='k-means++', n_init=10, max_iter=300, random_state=0).fit(values)
    table = pd.crosstab(cultivar, pd.Series(model.labels_, name='cluster'))
    table.to_csv('results/B_crosstab_' + name.replace(' ', '_') + '.csv')
    agreements.append(dict(representation=name, agreement=table.max(axis=0).sum() / len(cultivar)))
agreement = pd.DataFrame(agreements)
agreement.to_csv('results/B_agreement.csv', index=False)
xa, xb, ya, yb = train_test_split(X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)
bonus = []
for name, model in [('Scaled KNN', make_pipeline(StandardScaler(), KNeighborsClassifier(5))), ('Scaled PCA KNN', make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)))]:
    model.fit(xa, ya)
    bonus.append(dict(model=name, test_accuracy=model.score(xb, yb)))
pd.DataFrame(bonus).to_csv('results/B_supervised_bonus.csv', index=False)
with open('results/B_run_summary.txt', 'w') as f:
    f.write(f'Raw PC1 variance ratio: {pca_raw.explained_variance_ratio_[0]:.6f}\nComponents for 90%: {np.searchsorted(ratios.cumulative, 0.9) + 1}\nPC1-PC2 variance: {ratios.variance_ratio.iloc[:2].sum():.6f}\nChosen k: {CHOSEN_K}\nIterations: {km.n_iter_}\n')
print(ratios.to_string(index=False))
print(loadings)
print(centres)
print(agreement.to_string(index=False))
