import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

#PART 1

#SESSION 1
df = pd.read_csv("heart-disease.csv")
print(df.shape)

continuous = df[["age", "chol", "trestbps", "thalach", "target"]] #Target is added for Session 2

#PLOTTING HISTOGRAM
#1. Creating panel (2, 2) like 2 graphs above, 2 graphs below
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

#2. Histogram of first graph | pos: (0, 0)
axes[0, 0].hist(continuous["age"], bins=10) #bins divides the graph into 10 intervals
axes[0, 0].set_title("Age Distribution")

#3. Same pattern with others
axes[0, 1].hist(continuous["chol"], bins=10) #bins divides the graph into 10 intervals
axes[0, 1].set_title("Cholesterol Distribution")

axes[1, 0].hist(continuous["trestbps"], bins=10) #bins divides the graph into 10 intervals
axes[1, 0].set_title("Resting Blood Pressure Distribution")

axes[1, 1].hist(continuous["thalach"], bins=10) #bins divides the graph into 10 intervals
axes[1, 1].set_title("Max Heart Rate Distribution")

plt.tight_layout()
plt.savefig("distributions.png")
plt.show()

#CHECKING WHETHER GRAPHS ARE NORMALLY DISTRIBUTED
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

stats.probplot(continuous["age"], dist="norm", plot=axes[0, 0])
axes[0, 0].set_title("QQ Age Distribution")

stats.probplot(continuous["trestbps"], dist="norm", plot=axes[0, 1])
axes[0, 1].set_title("QQ Resting Blood Pressure Distribution")

stats.probplot(continuous["chol"], dist="norm", plot=axes[1, 0])
axes[1, 0].set_title("QQ Cholesterol Distribution")

stats.probplot(continuous["thalach"], dist="norm", plot=axes[1, 1])
axes[1, 1].set_title("QQ Max Heart Rate Distribution")

plt.tight_layout()
plt.savefig("qqplots.png")
plt.show()

for column in ["age", "trestbps", "chol", "thalach"]:
    W, p = stats.shapiro(continuous[column])
    print(f"{column}: p = {p}")

    if p < 0.05:
        print("Not normally distributed")
    else:
        print("Approximately normally distributed")

#SESSION 2
h_ind = continuous["target"] == 0
healthy = continuous["thalach"][h_ind]
print(healthy)

disease = continuous[continuous["target"] == 1]["thalach"]
print(disease)

#Histograms for thalach sorted by target
fig, axes = fig, axes = plt.subplots(1, 3, figsize=(10, 4))

axes[0].hist(healthy, bins=10)
axes[0].set_title("Healthy Distribution")

axes[1].hist(disease, bins=10)
axes[1].set_title("Disease Distribution")

axes[2].hist(continuous["thalach"], bins=10)
axes[2].set_title("Thalach Distribution")
plt.tight_layout()
plt.savefig("target_distros.png")
plt.show()

#Checking whether these graphs normally distributed
fig, axes = plt.subplots(1, 3, figsize=(10, 4))

stats.probplot(healthy, dist="norm", plot=axes[0])
axes[0].set_title("QQ Healhty Distribution")

stats.probplot(disease, dist="norm", plot=axes[1])
axes[1].set_title("QQ Disease Distribution")

stats.probplot(continuous["thalach"], dist="norm", plot=axes[2])
axes[2].set_title("QQ Thalach Distribution")

plt.tight_layout()
plt.savefig("qqtarget.png")
plt.show()

W, p = stats.shapiro(healthy)
if p < 0.05:
    print("Healthy: Not normally distributed")
else:
    print("Healthy: Approximately normally distributed")

W, p = stats.shapiro(disease)
if p < 0.05:
    print("Disease: Not normally distributed")
else:
    print("Disease: Approximately normally distributed")

#Checking whether age and thalach rise/fall together (relationship)
r, p = stats.pearsonr(continuous["age"], continuous["thalach"])
print(f"Correlation between Age and Max Heart Rate: {r} - {p}")

plt.scatter(continuous["age"], continuous["thalach"])

plt.xlabel("Age")
plt.ylabel("Thalach")
plt.title("Relationship between Age and Thalach")

plt.savefig("relationship_age_thalach.png")
plt.show()

#PART 2
df = pd.read_csv("chemicals_cancer.csv")

r_benz, p_benz = stats.pearsonr( df["benzene"], df["malignancy"] )
r_cadm, p_cadm = stats.pearsonr( df["cadmium"], df["malignancy"])

print("Benzene:", r_benz, p_benz)
print("Cadmium:", r_cadm, p_cadm)

#Checking whether pollution index affects to the correlation
pollution_eff = df[(df["pollution_index"] > 40) & (df["pollution_index"] < 60)]

r_benz, p_benz = stats.pearsonr(pollution_eff["benzene"], pollution_eff["malignancy"] )
r_cadm, p_cadm = stats.pearsonr(pollution_eff["cadmium"], pollution_eff["malignancy"])

print("Benzene (confounder: pollution):", r_benz, p_benz)
print("Cadmium (confounder: pollution):", r_cadm, p_cadm)

