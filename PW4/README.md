# PW4 — models and clustering

This practical work has two independent parts. Session A predicts concrete compressive strength and then classifies mixes as below/above 40 MPa. Session B looks for structure in wine chemistry without using the known cultivars during PCA and clustering.

## Run it

From `PW4/`, install `requirements.txt` in your environment. Run `snakemake -n` to inspect the planned jobs, then `snakemake --cores 1` to fetch the data and run both sessions. The data and outputs are included here, so a fresh checkout can already be up to date; run `snakemake --cores 1 -F` to recompute everything. The equivalent direct commands are `python fetch_concrete.py`, `python sessionA.py`, and `python sessionB.py`, in that order. The scripts write charts to `figures/` and tables to `results/`. Random seeds are fixed in the scripts. The UCI metadata service did not respond during my run, so the fetch script used UCI's official CSV URL as its fallback.

## Session A: concrete

The UCI Concrete Compressive Strength dataset (`id=165`) contains 1,030 rows. The eight inputs are cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate (all in kg/m³), plus age (days). The target strength is in MPa. I kept short column names in `data/concrete.csv`. There were no missing values and 25 duplicate rows. Removing the duplicates **before** the train/test split left 1,005 unique rows, so a repeated recipe cannot appear on both sides of the evaluation. The training set has 804 rows and the test set 201 (`random_state=42`).

![Strength against cement and age](figures/A_strength_scatter.png)

Strength usually rises with cement and with age, though neither variable alone determines it. Some ages repeat frequently because the experiments use standard curing times. The plain linear model is

`strength ≈ -23.389 + 0.1167 cement + 0.0981 slag + 0.0846 ash - 0.1314 water + 0.3315 superplastic + 0.0155 coarse_agg + 0.0206 fine_agg + 0.1106 age`.

These coefficients are conditional on the other ingredients and are in MPa per one unit of each input. They should not be treated as independent causal effects; the recipe components are related. The linear model gives train RMSE 10.002 MPa, test RMSE 11.191 MPa, test MAE 8.895 MPa, train R² 0.610, adjusted train R² 0.606, and test R² 0.580. Adjusted R² uses `1 - (1-R²)(n-1)/(n-p-1)`, with `p=8` inputs.

![Linear residuals against age](figures/A_residuals_age.png)

Residual means actual minus predicted. The youngest mixes tend to have negative residuals, while many medium-age mixes have positive residuals. This pattern indicates that a straight-line effect of age misses part of the curing relationship. The x axis is logarithmic for readability; the model itself uses the original age.

| Polynomial degree | Inputs after expansion | Train RMSE | Test RMSE | Adjusted train R² | Test R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 10.002 | 11.191 | 0.606 | 0.580 |
| 2 | 44 | 6.989 | 8.308 | 0.798 | 0.769 |
| 3 | 164 | 4.396 | 5.957 | 0.905 | 0.881 |
| 4 | 494 | 2.147 | 98.944 | 0.953 | −31.816 |

The polynomial pipeline expands the inputs, scales the expanded columns using training data, and fits linear regression. Degree 3 has the lowest test RMSE here. Degree 4 fits the training data very closely but predicts the test data extremely badly: 494 correlated features make its coefficients unstable. A good training score does not guarantee generalization. These comparisons use one held-out split, so model choice would be more reliable with cross-validation.

For classification, 1 means strength at least 40 MPa, and 0 means weaker. The split is stratified; about 35.8% of the unique mixes are class 1. KNN scales inputs *inside* its pipeline, so its distances are not dominated by units such as aggregate mass or age. The best test score of the tried K values was K=7: train accuracy 0.893, test accuracy 0.836, compared with 0.821 on unscaled inputs. Five other stratified splits gave test accuracies 0.801, 0.851, 0.821, 0.836, and 0.806 (sample SD 0.021). This variation matters when comparing close K scores.

![KNN train and test accuracy](figures/A_K_sweep.png)

The entropy-based tree was tried at depths 1, 2, 3, 4, 5, 6, 8, and unlimited. I used depth 5 for a smaller, readable model (26 leaves, test accuracy 0.846). The unlimited tree had 80 leaves, near-perfect training accuracy 0.998, and the highest *observed* test accuracy 0.881 on this split. Thus depth 5 is an interpretability choice, not the test winner. The top split is `age <= 42`; below that, cement is considered next, while above it the tree next considers superplasticizer. Those thresholds describe this fitted tree, not universal concrete rules.

![Tree train and test accuracy by depth](figures/A_depth_sweep.png)

| Model at its default threshold | TP | FP | FN | TN | Accuracy | Precision | Recall for strong mixes | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN, K=7 | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| Tree, depth=5 | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

Here an FP is a **weak** mix incorrectly declared strong enough. That is the dangerous error if a prediction is used to approve a mix. KNN's estimated class-1 probabilities are fractions of seven neighbours, so thresholds are coarse. At thresholds 0.3, 0.5, 0.7, and 0.9, the FP counts are 23, 15, 11, and 1; recalls for genuinely strong mixes are 0.847, 0.750, 0.542, and 0.250. For a safety-first screening rule, 0.9 has only one FP in this test set, but it rejects 54 genuinely strong mixes. That is a costly trade-off, and this small experiment is not an engineering certification procedure.

![Three feature-importance views](figures/A_importance.png)

Raw linear coefficients have different units, so ranking their absolute values is misleading. After standardizing the inputs, cement (+12.12) and slag (+8.44) have the largest linear coefficients; age is +6.90. For the depth-5 tree, age (0.313) and cement (0.253) have the largest impurity importances. Permuting each test input and measuring the drop in KNN F1 also puts age (0.176) and cement (0.165) first. These measures answer different questions, can shift with correlated ingredients, and do not prove causation. The exact output tables are in `results/`.

## Session B: wine

The scikit-learn wine dataset has 178 wines and 13 chemical measurements. I set the cultivar labels aside until the final comparison. PCA on unscaled data gives 99.81% of its variance to PC1, almost entirely proline (loading 0.9998), because columns with large numerical scales dominate. Standardizing each feature to mean 0 and standard deviation 1 before PCA gives PC1 36.2%, PC2 19.2%, and the first two together 55.4%. Eight PCs are needed to exceed 90% cumulative explained variance. The PCA loadings and all 13 variance ratios are saved in `results/`.

![PCA variance and cumulative variance](figures/B_scree.png)

![Unlabelled wines projected onto the first two PCs](figures/B_PCA_unlabelled.png)

The unlabelled 2D projection suggests several regions, with some overlap. A principal component is a weighted direction in the standardized chemistry space; it does not by itself assign a cultivar. K-Means starts with different seeds gave inertia from 1277.93 to 1282.46 for K=3, illustrating why multiple initializations are useful. The elbow curve falls sharply from K=1 to K=3 (2314 → 1659 → 1278) and more gradually afterward, so I examined three clusters. The fitted clusters contain 65, 51, and 62 wines.

![K-Means elbow](figures/B_elbow.png)

![Clusters in the PCA view](figures/B_PCA_clusters.png)

The inverse-transformed centres make the clusters easier to describe in the original units. Cluster 2 has the highest mean proline (~1100) and flavanoids (~3.00), cluster 1 has the highest colour intensity (~7.23) and lowest flavanoids (~0.82), and cluster 0 has lower colour intensity (~2.97) and proline (~510). These are averages, not labels. All 13 centre values are in `results/B_centres.csv`.

Only after fitting did I compare clusters to the three known cultivars. Matching each cluster to its most frequent cultivar gave the following descriptive agreements:

| Clustering inputs | Agreement with cultivar |
| --- | ---: |
| All 13 standardized features | 172/178 = 96.6% |
| All 13 raw features | 125/178 = 70.2% |
| First two scaled PCs | 172/178 = 96.6% |

Cluster numbers have no intrinsic meaning and can change between runs. These labels were used **only for this final comparison**, not to choose the PCA axes or train the clusters. The 2D projection retains 55.4% of the total variance yet happened to separate these cultivars as well as clustering on all standardized features in this run. Agreement with known labels is an external description, not a supervised test score.

## Workflow and files

`Snakefile` has four rules: `fetch` creates `data/concrete.csv`; `session_a` depends on that file and `sessionA.py`; `session_b` depends on `sessionB.py`; `all` requests both final CSVs. On a clean checkout with generated outputs absent, `snakemake -n` should list fetch and both sessions. After a successful run, a second dry run should have nothing to execute. If `sessionA.py` changes, only A should run again; if the input concrete CSV changes, A should run again; if `sessionB.py` changes, only B should run again. Deleting the concrete CSV also schedules fetch followed by A. Other generated tables and figures are written alongside the two declared final outputs, so removing only one of those side files does **not** by itself trigger a Snakemake rebuild.

The concrete data source is Yeh, I.-C. (1998), *Concrete Compressive Strength*, UCI Machine Learning Repository, DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67). Wine is the dataset distributed by scikit-learn from Forina et al. Results are conditional on these data and seeds.
