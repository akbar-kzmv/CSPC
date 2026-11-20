# PW4 — Machine Learning: Supervised and Unsupervised

This project follows Lecture 4 and the required A1–A8 and B1–B8 tasks. Code contains no comments. Explanations are in this README. Both optional bonuses are included. Results below are from an actual run; numerical details may vary with package versions.

## Run

From your CSPC repository, put this folder at `CSPC/PW4`, then use the VSCode terminal:

```bash
conda activate cspc
conda install -c conda-forge numpy pandas matplotlib scikit-learn snakemake
python -m pip install ucimlrepo
cd PW4
snakemake -n
snakemake --cores 1
```

If building a new environment, use `conda env create -f environment.yml` instead of installing into an existing environment. The environment file is a dependency specification, not a version lock.

Manual execution is equivalent:

```bash
python fetch_concrete.py
python sessionA.py
python sessionB.py
```

`fetch_concrete.py` downloads and saves the data. `sessionA.py` reads the local CSV and runs supervised models. `sessionB.py` uses scikit-learn's bundled wine data. `Snakefile` connects the steps. CSV tables, PNG figures and text outputs are in `results/`.

Models follow the lecture's create → fit → predict pattern. Scalers for supervised models learn only from training rows, inside pipelines. The PW asks us to compare hyperparameters on the test set: these are exploratory comparisons, so the selected scores are not independent final estimates. A separate validation set or cross-validation and an untouched final test set would be needed for a stronger evaluation.

## A1 — Data and units

Source: I-Cheng Yeh (1998), Concrete Compressive Strength, UCI Machine Learning Repository, https://doi.org/10.24432/C5PK67. Original study: “Modeling of strength of high-performance concrete using artificial neural networks,” Cement and Concrete Research, https://doi.org/10.1016/S0008-8846(98)00165-3.

There are 1030 laboratory tests. The original variable order was printed and checked before assigning the following names. `X` contains eight features; `y.iloc[:, 0]` converts the one-column target DataFrame into a Series. `X.copy()` protects the downloaded object. `X.assign(strength=y)` combines inputs and target for saving; `index=False` avoids an unwanted index column.

| Column | Meaning | Unit |
|---|---|---|
| cement | Cement | kg/m³ |
| slag | Blast furnace slag | kg/m³ |
| ash | Fly ash | kg/m³ |
| water | Water | kg/m³ |
| superplastic | Superplasticizer | kg/m³ |
| coarse_agg | Coarse aggregate | kg/m³ |
| fine_agg | Fine aggregate | kg/m³ |
| age | Curing age at testing | days |
| strength | Compressive strength, target | MPa |

The original metadata and variable table are saved in `data/concrete_metadata.txt`. Downloading is separate so subsequent analysis works offline and Snakemake can reuse the CSV.

## A2 — Cleaning and relationships

All nine columns have zero missing values. There are 25 exactly duplicated rows, leaving 1005 rows after removal and index resetting. Identical rows could otherwise appear in both training and test sets, making test performance optimistic because a test example has already been seen. We remove complete duplicate rows before splitting; different strength measurements for identical features are retained.

The description table is:


| Unnamed: 0   |    cement |      slag |       ash |     water |   superplastic |   coarse_agg |   fine_agg |       age |   strength |
|:-------------|----------:|----------:|----------:|----------:|---------------:|-------------:|-----------:|----------:|-----------:|
| count        | 1005.0000 | 1005.0000 | 1005.0000 | 1005.0000 |      1005.0000 |    1005.0000 |  1005.0000 | 1005.0000 |  1005.0000 |
| mean         |  278.6313 |   72.0435 |   55.5363 |  182.0753 |         6.0332 |     974.3768 |   772.6883 |   45.8567 |    35.2504 |
| std          |  104.3443 |   86.1708 |   64.2080 |   21.3393 |         5.9200 |      77.5797 |    80.3404 |   63.7347 |    16.2848 |
| min          |  102.0000 |    0.0000 |    0.0000 |  121.8000 |         0.0000 |     801.0000 |   594.0000 |    1.0000 |     2.3300 |
| 25%          |  190.7000 |    0.0000 |    0.0000 |  166.6000 |         0.0000 |     932.0000 |   724.3000 |    7.0000 |    23.5200 |
| 50%          |  265.0000 |   20.0000 |    0.0000 |  185.7000 |         6.1000 |     968.0000 |   780.0000 |   28.0000 |    33.8000 |
| 75%          |  349.0000 |  142.5000 |  118.3000 |  192.9000 |        10.0000 |    1031.0000 |   822.2000 |   56.0000 |    44.8700 |
| max          |  540.0000 |  359.4000 |  200.1000 |  247.0000 |        32.2000 |    1145.0000 |   992.6000 |  365.0000 |    82.6000 |

Aggregates have values around hundreds to over a thousand kg/m³, while superplasticizer is usually in single digits or tens. Distances on raw inputs can therefore give aggregates excessive influence.

![Strength relationships](results/A_relationships.png)

Higher cement content generally accompanies higher strength, but the considerable scatter shows that cement alone is insufficient. Strength generally rises with curing age, rapidly at first and more slowly later. Different recipes explain much of the scatter. These are associations across samples, not controlled experiments.

## A3 — Split

`train_test_split(test_size=0.2, random_state=42)` gives 804 training rows and 201 test rows. The default shuffle is retained. A fixed random state makes the split reproducible. The test rows are excluded from fitting both models and supervised scalers.

## A4 — Linear regression

`LinearRegression()` fits an intercept and eight coefficients by least squares. The fitted equation is:

```text
strength (MPa) = -23.389347 +0.116667 * cement +0.098066 * slag +0.084585 * ash -0.131391 * water +0.331480 * superplastic +0.015522 * coarse_agg +0.020649 * fine_agg +0.110642 * age
Ingredient coefficients: MPa per (kg/m³); age coefficient: MPa/day.
```

Each ingredient value is in kg/m³ and age is in days, giving predicted strength in MPa. Coefficients describe conditional associations with other included features held fixed.


| model   |   p |   train_RMSE |   test_RMSE |   test_MAE |   train_R2 |   train_adjusted_R2 |   test_R2 |
|:--------|----:|-------------:|------------:|-----------:|-----------:|--------------------:|----------:|
| Linear  |   8 |      10.0018 |     11.1913 |     8.8953 |     0.6099 |              0.6059 |    0.5802 |

RMSE is the square root of mean squared error; MAE averages absolute errors. Both are in MPa. R² compares squared errors with a constant mean prediction. Training adjusted R² is `1 - (1 - R²) * (n - 1) / (n - p - 1)`.

![Linear residuals](results/A_residuals.png)

Residuals are true minus predicted strength. The age-dependent curvature indicates that the plain linear age term does not capture the rapid early increase and later slowing. A systematic residual pattern means the model has left predictable structure unexplained.

## A5 — Polynomial regression

Each pipeline expands the features, standardises them using the training data, then fits linear regression. `include_bias=False` avoids duplicating the regression intercept. Products and powers provide flexibility while the model remains linear in its fitted coefficients.


| model    |   p |   train_RMSE |   test_RMSE |   test_MAE |   train_R2 |   train_adjusted_R2 |   test_R2 |
|:---------|----:|-------------:|------------:|-----------:|-----------:|--------------------:|----------:|
| Degree 1 |   8 |      10.0018 |     11.1913 |     8.8953 |     0.6099 |              0.6059 |    0.5802 |
| Degree 2 |  44 |       6.9892 |      8.3080 |     6.2199 |     0.8095 |              0.7984 |    0.7686 |
| Degree 3 | 164 |       4.3961 |      5.9569 |     4.5023 |     0.9246 |              0.9053 |    0.8811 |
| Degree 4 | 494 |       2.1466 |     98.9442 |    22.2781 |     0.9820 |              0.9533 |  -31.8164 |

Degree 3 has the lowest observed test RMSE and is the exploratory choice. Degree 4 has 494 expanded features for only 804 training rows; it fits the training set closely but produces severe test errors. Its high training adjusted R² does not prevent overfitting or unstable extrapolation. Scaling improves numerical conditioning but does not remove model complexity. The code reports adjusted R² as undefined if `n <= p + 1`.

## A6 — Classification

Class 1 means strength ≥ 40 MPa; class 0 means below 40 MPa. Strength itself is excluded from `X`. A stratified 80/20 split with seed 42 preserves class proportions:


|   strength |   proportion |
|-----------:|-------------:|
|     0.0000 |       0.6418 |
|     1.0000 |       0.3582 |

### KNN

Euclidean KNN uses `weights="uniform"` and the default Minkowski distance with `p=2`. Fit stores the examples, and prediction finds nearby training examples. StandardScaler prevents units and numerical magnitudes from deciding the distances.


|        K |   train_accuracy |   test_accuracy |
|---------:|-----------------:|----------------:|
|   1.0000 |           0.9975 |          0.8308 |
|   3.0000 |           0.9341 |          0.8010 |
|   5.0000 |           0.9067 |          0.8159 |
|   7.0000 |           0.8930 |          0.8358 |
|  15.0000 |           0.8483 |          0.8259 |
|  25.0000 |           0.8408 |          0.8060 |
|  51.0000 |           0.8047 |          0.7811 |
| 101.0000 |           0.7575 |          0.7363 |

![KNN sweep](results/A_knn_sweep.png)

K=7 is the selected compromise: it gives the highest observed accuracy in this sweep and smooths more than K=1. K=1 almost memorises the training data; very large K loses local structure. Training accuracy need not reach 1 when identical features have contradictory labels.

At K=7:


| scaling   |   test_accuracy |
|:----------|----------------:|
| Scaled    |          0.8358 |
| Unscaled  |          0.8209 |

Five different stratified splits at K=7 give:

|   random_state |   test_accuracy |
|---------------:|----------------:|
|         0.0000 |          0.8010 |
|         1.0000 |          0.8507 |
|         2.0000 |          0.8209 |
|         3.0000 |          0.8358 |
|         4.0000 |          0.8060 |

The accuracy range is about 0.050, with population standard deviation about 0.019. The approximately 0.015 scaled-versus-unscaled difference, and small differences between nearby K values, are smaller than the observed split range. They should not be treated as strong evidence of superiority. The range is a sensitivity check, not a formal confidence interval.

### Decision tree

`criterion="entropy"` chooses splits by information gain. `min_samples_leaf=1` allows small leaves; `random_state=0` makes tie choices reproducible. Trees compare features with thresholds, so scaling is unnecessary.


|   max_depth |   actual_depth |   leaves |   train_accuracy |   test_accuracy |
|------------:|---------------:|---------:|-----------------:|----------------:|
|      1.0000 |         1.0000 |   2.0000 |           0.7550 |          0.7015 |
|      2.0000 |         2.0000 |   4.0000 |           0.7550 |          0.7015 |
|      3.0000 |         3.0000 |   8.0000 |           0.8396 |          0.7960 |
|      4.0000 |         4.0000 |  16.0000 |           0.8694 |          0.8259 |
|      5.0000 |         5.0000 |  26.0000 |           0.8893 |          0.8458 |
|      6.0000 |         6.0000 |  38.0000 |           0.9303 |          0.8408 |
|      8.0000 |         8.0000 |  61.0000 |           0.9726 |          0.8557 |
|    nan      |        11.0000 |  80.0000 |           0.9975 |          0.8806 |

![Tree sweep](results/A_tree_sweep.png)

Depth 5 is chosen for a smaller, readable tree with 26 leaves and test accuracy about 0.846. The unlimited tree has 80 leaves and better observed test accuracy, about 0.881; choosing depth 5 explicitly trades that observed accuracy for readability. Training accuracy rises with depth and the train–test gap generally becomes larger, although test accuracy is not monotonic.

The root question is `age <= 42 days`, physically reasonable because hydration and curing increase strength. The exported top levels are:

```text
|--- age <= 42.00
|   |--- cement <= 257.70
|   |   |--- water <= 156.20
|   |   |   |--- truncated branch of depth 3
|   |   |--- water >  156.20
|   |   |   |--- truncated branch of depth 3
|   |--- cement >  257.70
|   |   |--- superplastic <= 0.95
|   |   |   |--- truncated branch of depth 3
|   |   |--- superplastic >  0.95
|   |   |   |--- truncated branch of depth 3
|--- age >  42.00
|   |--- superplastic <= 6.45
|   |   |--- fine_agg <= 749.55
|   |   |   |--- truncated branch of depth 3
|   |   |--- fine_agg >  749.55
|   |   |   |--- truncated branch of depth 3
|   |--- superplastic >  6.45
|   |   |--- cement <= 203.35
|   |   |   |--- truncated branch of depth 3
|   |   |--- cement >  203.35
|   |   |   |--- truncated branch of depth 3
```

## A7 — Metrics and thresholds

At the normal 0.5 threshold:


| model   |   TP |   FP |   FN |   TN |   accuracy |   precision |   recall |     F1 |
|:--------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|-------:|
| KNN     |   54 |   15 |   18 |  114 |     0.8358 |      0.7826 |   0.7500 | 0.7660 |
| Tree    |   58 |   17 |   14 |  112 |     0.8458 |      0.7733 |   0.8056 | 0.7891 |

The confusion matrix uses true classes as rows and predictions as columns: `[[TN, FP], [FN, TP]]`. A false positive accepts concrete whose actual strength is below 40 MPa, the dangerous mistake here. Precision measures how often accepted mixes really reach the grade; specificity measures rejection of below-grade mixes. Recall measures how many truly adequate mixes are accepted.

KNN threshold comparisons:


|   threshold | model   |   TP |   FP |   FN |   TN |   accuracy |   precision |   recall |     F1 |
|------------:|:--------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|-------:|
|      0.3000 | KNN     |   61 |   23 |   11 |  106 |     0.8308 |      0.7262 |   0.8472 | 0.7821 |
|      0.5000 | KNN     |   54 |   15 |   18 |  114 |     0.8358 |      0.7826 |   0.7500 | 0.7660 |
|      0.7000 | KNN     |   39 |   11 |   33 |  118 |     0.7811 |      0.7800 |   0.5417 | 0.6393 |
|      0.9000 | KNN     |   18 |    1 |   54 |  128 |     0.7264 |      0.9474 |   0.2500 | 0.3956 |

For this illustrative safety preference, choose threshold 0.9: the observed false positives decrease from 15 to 1 and precision increases to about 0.947, but recall falls to 0.25. Many usable mixes are rejected. Increasing the threshold to 0.7 alone does not materially improve observed precision, even though it reduces FP counts. KNN probabilities are neighbour vote fractions, not a validated engineering safety guarantee.

The final threshold is applied separately from the standard 0.5 model-comparison table:


|   threshold | model               |   TP |   FP |   FN |   TN |   accuracy |   precision |   recall |     F1 |
|------------:|:--------------------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|-------:|
|      0.9000 | KNN final threshold |   18 |    1 |   54 |  128 |     0.7264 |      0.9474 |   0.2500 | 0.3956 |

`A_metrics.csv` contains the two required model comparisons; `A_thresholds.csv` contains all threshold confusion counts and metrics.

## A8 — Feature importance

Raw linear coefficients carry different units. Standardised coefficients give MPa per one training standard deviation. Tree importance is the normalised, sample-weighted entropy reduction. Permutation importance is the decrease in test F1 after shuffling one column, averaged over 20 shuffles; its standard deviation describes shuffle variability, not full sampling uncertainty.


| feature      |   raw_coefficient |   standardised_coefficient |   tree_importance |   knn_permutation |   knn_permutation_std |   tree_permutation |   tree_permutation_std |
|:-------------|------------------:|---------------------------:|------------------:|------------------:|----------------------:|-------------------:|-----------------------:|
| cement       |            0.1167 |                    12.1188 |            0.2525 |            0.1646 |                0.0359 |             0.1698 |                 0.0326 |
| slag         |            0.0981 |                     8.4373 |            0.0363 |            0.0552 |                0.0208 |             0.0085 |                 0.0094 |
| ash          |            0.0846 |                     5.4395 |            0.0374 |            0.0159 |                0.0160 |             0.0000 |                 0.0000 |
| water        |           -0.1314 |                    -2.8279 |            0.0952 |            0.0680 |                0.0247 |             0.0119 |                 0.0133 |
| superplastic |            0.3315 |                     1.9708 |            0.1645 |            0.0663 |                0.0316 |             0.1881 |                 0.0321 |
| coarse_agg   |            0.0155 |                     1.1990 |            0.0109 |            0.0384 |                0.0178 |             0.0017 |                 0.0033 |
| fine_agg     |            0.0206 |                     1.6699 |            0.0905 |            0.0808 |                0.0250 |             0.0720 |                 0.0188 |
| age          |            0.1106 |                     6.8945 |            0.3126 |            0.1757 |                0.0335 |             0.1648 |                 0.0315 |

![Three importance views](results/A_importance.png)

Compare coefficient magnitudes when discussing rankings; preserve signs when interpreting the association. Raw coefficients make superplasticizer look largest, but standardisation puts cement first, followed by slag and age. A one-unit change is a very different relative change for the different ingredients.

Age and cement rank highly for the tree and KNN permutation view. The tree permutation view also strongly emphasises superplasticizer. Agreement is partial because regression predicts continuous strength, classifiers predict a threshold, and correlated ingredients can share or substitute importance. Water is negatively associated in the linear model; cement and age are prominent. This broadly agrees with concrete physics, but the unengineered inputs do not explicitly represent a water-to-cement ratio. Importance does not prove causation: correlated recipes and uncontrolled conditions can explain associations.

### Physics bonus

Replace age with its natural logarithm, then additionally replace water with water/(cement + slag + ash). The other seven column positions remain, so each model still has eight inputs.


| model                    |   p |   test_RMSE |   test_R2 |
|:-------------------------|----:|------------:|----------:|
| Log age                  |   8 |      7.6518 |    0.8037 |
| Log age and water/binder |   8 |      7.6003 |    0.8064 |

The physical transforms improve on plain linear regression and on the quadratic model here, with far fewer features than polynomial expansion. Degree 3 still performs better on this split. Domain knowledge can reduce the flexibility needed, without guaranteeing the best score.

## B1 — Wine data

Source: UCI Wine, donated by Stefan Aeberhard, based on chemical analyses associated with Forina and colleagues, https://doi.org/10.24432/C5PC7J. The scikit-learn bundled description is saved in `results/B_dataset.txt`.

There are 178 wines from one Italian region, 13 chemical measurements, and three cultivars. `wine.data` holds features; cultivar labels are set aside until B6. Measurements include alcohol, malic acid, ash, magnesium, phenols, colour intensity, hue and proline. See the dataset description for measurement definitions; not all physical units are supplied there.


| Unnamed: 0   |   alcohol |   malic_acid |      ash |   alcalinity_of_ash |   magnesium |   total_phenols |   flavanoids |   nonflavanoid_phenols |   proanthocyanins |   color_intensity |      hue |   od280/od315_of_diluted_wines |   proline |
|:-------------|----------:|-------------:|---------:|--------------------:|------------:|----------------:|-------------:|-----------------------:|------------------:|------------------:|---------:|-------------------------------:|----------:|
| count        |  178.0000 |     178.0000 | 178.0000 |            178.0000 |    178.0000 |        178.0000 |     178.0000 |               178.0000 |          178.0000 |          178.0000 | 178.0000 |                       178.0000 |  178.0000 |
| mean         |   13.0006 |       2.3363 |   2.3665 |             19.4949 |     99.7416 |          2.2951 |       2.0293 |                 0.3619 |            1.5909 |            5.0581 |   0.9574 |                         2.6117 |  746.8933 |
| std          |    0.8118 |       1.1171 |   0.2743 |              3.3396 |     14.2825 |          0.6259 |       0.9989 |                 0.1245 |            0.5724 |            2.3183 |   0.2286 |                         0.7100 |  314.9075 |
| min          |   11.0300 |       0.7400 |   1.3600 |             10.6000 |     70.0000 |          0.9800 |       0.3400 |                 0.1300 |            0.4100 |            1.2800 |   0.4800 |                         1.2700 |  278.0000 |
| 25%          |   12.3625 |       1.6025 |   2.2100 |             17.2000 |     88.0000 |          1.7425 |       1.2050 |                 0.2700 |            1.2500 |            3.2200 |   0.7825 |                         1.9375 |  500.5000 |
| 50%          |   13.0500 |       1.8650 |   2.3600 |             19.5000 |     98.0000 |          2.3550 |       2.1350 |                 0.3400 |            1.5550 |            4.6900 |   0.9650 |                         2.7800 |  673.5000 |
| 75%          |   13.6775 |       3.0825 |   2.5575 |             21.5000 |    107.0000 |          2.8000 |       2.8750 |                 0.4375 |            1.9500 |            6.2000 |   1.1200 |                         3.1700 |  985.0000 |
| max          |   14.8300 |       5.8000 |   3.2300 |             30.0000 |    162.0000 |          3.8800 |       5.0800 |                 0.6600 |            3.5800 |           13.0000 |   1.7100 |                         4.0000 | 1680.0000 |

Proline has the largest numerical spread (278–1680, standard deviation about 315), followed by magnesium. Nonflavanoid phenols has a small range and standard deviation, about 0.12. These scale differences are substantial.

## B2 — Raw PCA

PCA centres columns but does not standardise them. Raw PC1 explains about 99.809% of variance and is dominated by proline:


| Unnamed: 0                   |     PC1 |
|:-----------------------------|--------:|
| proline                      |  0.9998 |
| magnesium                    |  0.0179 |
| color_intensity              |  0.0023 |
| alcohol                      |  0.0017 |
| flavanoids                   |  0.0016 |
| total_phenols                |  0.0010 |
| od280/od315_of_diluted_wines |  0.0007 |
| proanthocyanins              |  0.0006 |
| ash                          |  0.0002 |
| hue                          |  0.0002 |
| nonflavanoid_phenols         | -0.0001 |
| malic_acid                   | -0.0007 |
| alcalinity_of_ash            | -0.0047 |

This is predominantly the largest-scale measurement, so raw PC1 should not be interpreted as an overall principal chemical difference without a reason to weight the raw units this way.

## B3 — Standardised PCA

StandardScaler subtracts training-independent full-dataset means and divides by population standard deviations here: unsupervised exploration uses all 178 feature rows. Scaled means are numerically zero and population standard deviations are one. PCA is then fitted on the scaled features.


|   component |   variance_ratio |   cumulative |
|------------:|-----------------:|-------------:|
|      1.0000 |           0.3620 |       0.3620 |
|      2.0000 |           0.1921 |       0.5541 |
|      3.0000 |           0.1112 |       0.6653 |
|      4.0000 |           0.0707 |       0.7360 |
|      5.0000 |           0.0656 |       0.8016 |
|      6.0000 |           0.0494 |       0.8510 |
|      7.0000 |           0.0424 |       0.8934 |
|      8.0000 |           0.0268 |       0.9202 |
|      9.0000 |           0.0222 |       0.9424 |
|     10.0000 |           0.0193 |       0.9617 |
|     11.0000 |           0.0174 |       0.9791 |
|     12.0000 |           0.0130 |       0.9920 |
|     13.0000 |           0.0080 |       1.0000 |

Eight PCs retain at least 90% of variance. PC1–PC2 retains about 55.406%.

![Scree plot](results/B_scree.png)

Loadings sorted by PC1:


| Unnamed: 0                   |     PC1 |     PC2 |
|:-----------------------------|--------:|--------:|
| flavanoids                   |  0.4229 | -0.0034 |
| total_phenols                |  0.3947 |  0.0650 |
| od280/od315_of_diluted_wines |  0.3762 | -0.1645 |
| proanthocyanins              |  0.3134 |  0.0393 |
| hue                          |  0.2967 | -0.2792 |
| proline                      |  0.2868 |  0.3649 |
| alcohol                      |  0.1443 |  0.4837 |
| magnesium                    |  0.1420 |  0.2996 |
| ash                          | -0.0021 |  0.3161 |
| color_intensity              | -0.0886 |  0.5300 |
| alcalinity_of_ash            | -0.2393 | -0.0106 |
| malic_acid                   | -0.2452 |  0.2249 |
| nonflavanoid_phenols         | -0.2985 |  0.0288 |

Loadings sorted by PC2:

| Unnamed: 0                   |     PC1 |     PC2 |
|:-----------------------------|--------:|--------:|
| color_intensity              | -0.0886 |  0.5300 |
| alcohol                      |  0.1443 |  0.4837 |
| proline                      |  0.2868 |  0.3649 |
| ash                          | -0.0021 |  0.3161 |
| magnesium                    |  0.1420 |  0.2996 |
| malic_acid                   | -0.2452 |  0.2249 |
| total_phenols                |  0.3947 |  0.0650 |
| proanthocyanins              |  0.3134 |  0.0393 |
| nonflavanoid_phenols         | -0.2985 |  0.0288 |
| flavanoids                   |  0.4229 | -0.0034 |
| alcalinity_of_ash            | -0.2393 | -0.0106 |
| od280/od315_of_diluted_wines |  0.3762 | -0.1645 |
| hue                          |  0.2967 | -0.2792 |

Positive PC1 corresponds mainly to more flavanoids, total phenols, diluted-wine optical ratio and proanthocyanins; negative PC1 corresponds mainly to more nonflavanoid phenols, malic acid and ash alkalinity. Positive PC2 corresponds mainly to stronger colour, higher alcohol and proline; negative PC2 corresponds especially to higher hue and the diluted-wine optical ratio. PCA axis signs can be reversed with no change in meaning.

![Unlabelled PCA](results/B_pca_unlabelled.png)

Three broad groups are plausible by eye, with some overlap; visual guessing alone does not establish the number of populations.

## B4 — K-Means

K-Means alternates assignment to nearest centres and updating centres to means. `k-means++` spreads initial centres; `max_iter=300` limits each run. With one initialisation and seeds 0–7:


|   random_state |   inertia |
|---------------:|----------:|
|         0.0000 | 1277.9285 |
|         1.0000 | 1278.7608 |
|         2.0000 | 1277.9285 |
|         3.0000 | 1277.9285 |
|         4.0000 | 1279.9662 |
|         5.0000 | 1278.7608 |
|         6.0000 | 1282.4635 |
|         7.0000 | 1278.7608 |

Different initial centres can converge to different local solutions. `n_init=10` repeats the fit ten times and keeps the lowest-inertia run, reducing dependence on a single start.


|       k |   inertia |
|--------:|----------:|
|  1.0000 | 2314.0000 |
|  2.0000 | 1659.0080 |
|  3.0000 | 1277.9285 |
|  4.0000 | 1180.7376 |
|  5.0000 | 1110.3654 |
|  6.0000 | 1044.4698 |
|  7.0000 |  995.9946 |
|  8.0000 |  944.5589 |
|  9.0000 |  913.1973 |
| 10.0000 |  864.5781 |

![Elbow curve](results/B_elbow.png)

Choose k=3 from the early bend: the inertia decreases sharply up to three clusters and then more gradually. Inertia alone cannot choose k because increasing the number of centres keeps reducing it, reaching zero at one centre per observation.

## B5 — Cluster interpretation


|   cluster |   size |
|----------:|-------:|
|         0 |     65 |
|         1 |     51 |
|         2 |     62 |

Centres transformed back to the original measurement scales:

|   cluster |   alcohol |   malic_acid |    ash |   alcalinity_of_ash |   magnesium |   total_phenols |   flavanoids |   nonflavanoid_phenols |   proanthocyanins |   color_intensity |    hue |   od280/od315_of_diluted_wines |   proline |
|----------:|----------:|-------------:|-------:|--------------------:|------------:|----------------:|-------------:|-----------------------:|------------------:|------------------:|-------:|-------------------------------:|----------:|
|    0.0000 |   12.2509 |       1.8974 | 2.2312 |             20.0631 |     92.7385 |          2.2477 |       2.0500 |                 0.3577 |            1.6242 |            2.9731 | 1.0627 |                         2.8034 |  510.1692 |
|    1.0000 |   13.1341 |       3.3073 | 2.4176 |             21.2412 |     98.6667 |          1.6839 |       0.8188 |                 0.4520 |            1.1459 |            7.2347 | 0.6920 |                         1.6967 |  619.0588 |
|    2.0000 |   13.6768 |       1.9979 | 2.4663 |             17.4629 |    107.9677 |          2.8476 |       3.0032 |                 0.2921 |            1.9221 |            5.4535 | 1.0655 |                         3.1634 | 1100.2258 |

- Cluster 0 has the lowest alcohol, colour intensity and proline, with relatively high hue.
- Cluster 1 has high colour intensity and malic acid but low flavanoids, total phenols, hue and diluted-wine optical ratio.
- Cluster 2 has high alcohol, proline, total phenols and flavanoids.

Cluster numbers are arbitrary and can change between implementations or random starts. Chemical descriptions, rather than numeric IDs, identify the groups.

![Clusters in PCA coordinates](results/B_pca_clusters.png)

## B6 — Reveal

Only now are the cultivar labels used. Agreement is the sum of each cluster's majority-cultivar count divided by 178. It is a purity-style score, not label-matched classification accuracy.


| representation   |   agreement |
|:-----------------|------------:|
| Scaled           |      0.9663 |
| Raw              |      0.7022 |
| Scaled PC1-PC2   |      0.9663 |

### Scaled

|   target |   0 |   1 |   2 |
|---------:|----:|----:|----:|
|        0 |   0 |   0 |  59 |
|        1 |  65 |   3 |   3 |
|        2 |   0 |  48 |   0 |

### Raw

|   target |   0 |   1 |   2 |
|---------:|----:|----:|----:|
|        0 |   0 |  46 |  13 |
|        1 |  50 |   1 |  20 |
|        2 |  19 |   0 |  29 |

### Scaled_PC1-PC2

|   target |   0 |   1 |   2 |
|---------:|----:|----:|----:|
|        0 |   0 |  59 |   0 |
|        1 |  65 |   5 |   1 |
|        2 |   0 |   0 |  48 |

Scaling produces much better agreement because raw distances are dominated by proline and other large-scale measurements. Two scaled PCs preserve enough separating structure to give the same overall agreement as all scaled measurements in this run, even though they retain only about 55% of variance. Equal agreement does not imply identical assignments. The 96.6% best agreement indicates that cultivar structure is strongly associated with chemistry despite the clustering algorithm never seeing those labels.

### Supervised bonus


| model          |   test_accuracy |
|:---------------|----------------:|
| Scaled KNN     |          0.9333 |
| Scaled PCA KNN |          0.9333 |

Both scaled KNN models achieve about 93.3% accuracy on 45 held-out wines. Scaler and PCA are fitted only on the training rows within each pipeline. These scores cannot be fairly ranked against the 96.6% clustering agreement: the clustering representation and centres use all feature rows, agreement assigns each cluster its majority cultivar using the revealed labels, and the supervised task predicts individual labels on held-out rows.

## B7 — Snakemake

The four rules are exactly the requested dependency structure: `all` requires both final CSVs; `fetch` creates the concrete CSV; `session_a` needs the CSV and its script; `session_b` needs its script. Each analysis script creates its output directory and regenerates its ancillary tables and figures. The two final CSVs are the declared completion targets; if an ancillary PNG alone is removed, force the relevant rule to recreate it, for example `snakemake --cores 1 --forcerun session_a`.

Reproduce from inside PW4 with:

```bash
snakemake --cores 1
```

Validation was performed in a separate clean copy so the delivered results were preserved. The captured logs are in `results/workflow_checks/`.

1. The initial dry run planned `fetch`, `session_a`, `session_b` and `all`, because the target files were absent.
2. A build with no `data/` or `results/` downloaded concrete and ran both analyses successfully.
3. Running again reported that nothing needed doing: targets and dependencies were up to date.
4. Changing K in `sessionA.py` reran only `session_a` and the final aggregation `all`. `session_b` was unchanged. `fetch` did not rerun because its output already existed and its declared dependencies had not changed. The K change was confined to the validation copy.

## B8 — Commit and report

This delivered folder is ready to place in your own CSPC checkout. No remote repository was connected or pushed from this workspace. Perform the required Git actions in your VSCode terminal from the CSPC repository:

```bash
git add PW4
git commit -m "Complete PW4 machine learning practical"
git push
```

Read and adapt the reasoning in this README into your own words before submitting, as required by the assignment. The archived results and figures are actual computed outputs; attendance requirements remain part of the course instructions.
