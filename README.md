# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW1/Lab A/.
## Setup
Create the environment for a given lab:
conda env create -f PW1/Lab A/environment.yml
conda activate cspc
---
## PW1 - Lab A: Reproducible Foundations
Computer Science for Physics and Chemistry PW1 – Lab A
**What I built:**
- I built CSPC repository structure, created Conda environment, added radioactive decay simulation tests and compared the perfomance of NumPy and pure Python.
**Speed comparison (loop vs NumPy):**
- loop : 4.116025 s
- numpy : 0.000329 s
- speed-up: 12498.10x faster
**Tests:** all passing? yes
**Conclusion:**
- In this lab I learnt how to create a project environment, used Git and Github for version control and made a perfomance test. As result, I observed that NumPy works significantly faster than pure Python. Overall, I did not have any problems with this lab and I understood how version control, automated testing are used and how to compare the perfomance of different programs.

## PW1 - Lab B: Data, Plotting and Automation
Computer Science for Physics and Chemistry PW1 - Lab B
**What the data showed:**
- The number of remaining radioactive atoms decreased over time. Individual simulation runs showed random fluctuations, while their average followed a smoother decay curve.
**Comparison with the analytical law:**
- If your figure shows this agreement: the observed average closely followed the analytical law N(t) = N₀e⁻λt. Small differences between individual runs and the theoretical curve were consistent with the random nature of radioactive decay.
**Snakemake pipeline:**
- The Snakemake pipeline runs the simulation, averaging and plotting steps in the correct order and reruns affected steps when their inputs or scripts change.
**Conclusion:**
- In this lab I learnt how to analyse and plot simulation results and compare them with a theoretical prediction. I also learnt how Snakemake automates a workflow and keeps its outputs up to date.
---
## PW2 - Lab A: Motion from Tracking Data
Computer Science for Physics and Chemistry PW2 – Lab A
**What I built:**
- I calculated velocity and acceleration from measured position data using 'np.gradient'. Then, I integrated the acceleration to reconstruct velocity and position using SciPy’s 'cumulative_trapezoid'. I also created a figure showing position, velocity and acceleration over time.
**Results:**
- Mean acceleration: −8.58 m/s², compared with the theoretical value of −9.81 m/s².
- Maximum difference between the measured and reconstructed positions: approximately 0.785 m.
**Noise observation:**
- Differentiation amplified small errors in the position measurements, making the calculated acceleration noisy. Integration allowed positive and negative noise contributions to partly cancel.
**Conclusion:**
- In this lab I learned how numerical differentiation and integration work with measured data. The mean acceleration differed from the theoretical value, but integrating back reconstructed the measured position within approximately 0.785 m. This demonstrated how differentiation amplifies noise, while integration can reduce its effect.

**## PW2 - Lab B: Optimization in Chemistry**
Computer Science for Physics and Chemistry PW2 – Lab B
**What I built:**
- I compared gradient descent, Newton’s method and SLSQP on two functions. Then, I used optimization to fit a reaction rate, find a chemical equilibrium and locate a titration equivalence point.
**Comparison of optimization methods:**
- For f(x) = (x − 3)^2 + 1, all three methods found the minimum at x ≈ 3.
- For g(x) = x^4 − 3x^2 + x + 5, gradient descent reached x ≈ −1.301 from x0 = 0 and x ≈ 1.131 from x0 = 2.
- Newton’s method reached a maximum from x0 = 0 and a minimum from x0 = 2. This showed why I needed to check the second derivative after finding a stationary point.
- SLSQP reached the minimum at x ≈ −1.301 from both starting points.
**Chemistry results:**
- Fitted reaction rate constant: k = [insert your printed value].
- Equilibrium extent: x ≈ 0.664 with both Newton’s method and SLSQP.
- Equilibrium amounts: H2 ≈ 0.336 mol, I2 ≈ 0.336 mol and HI ≈ 1.328 mol.
- Titration equivalence point: [insert your printed value] mL.
**Conclusion:**
- In this lab I learnt that optimization results can depend on the starting point and the method. Newton’s method finds a stationary point, which can be a maximum, so checking the second derivative is important. I also used optimization to fit experimental data and find an equilibrium, and used the steepest part of a pH curve to locate the equivalence point.
---

## PW3 - Lab A: Data, Distributions, Testing and Causation
Computer Science for Physics and Chemistry PW3 – Lab A
**What I built:**
- In this Lab I learned how to work with data in csv file by using pandas and check how values are distributed:
    The Q–Q plots suggested that age and thalach were approximately normal visually, while cholesterol and resting blood pressure showed clearer deviations. However, the Shapiro–Wilk test gave p < 0.05 for all four variables, so the null hypothesis of normality was rejected for each variable..

- Correlation between patients' age and maximum heart rate:
    Correlation between these two variables is -0.3. This is weak negative correlation, which means that thalach tends to decrease for older patients but again relationship is weak and it does not explain the thalach very well.

- Correlation between malignancy and chemicals (finding the confounder):
    At first the relationship between Chemicals and Malignancy was (Benzene: 0.384..; Cadmium: 0.879..;). At first glance, Cadmium seems the cause of high malignancy. This is false effect created by pollution. After restricting pollution (so they probably the same [40; 60]), we can observe how results changed (Benzene: 0.7016..; Cadmium: 0.315..). Cadmium correlation decreased, while Benzene stayed strong. That means the actual cause of high malignancy was Benzene (not Cadmium) and confounder was pollution_index variable. In all cases above p-value is less that 0.05 which means that the correlation is significant.
**Conclusion:**
- In this Lab I learned how to does derivation and integration in numpy works and what causes errors to appear. As a result, I observed that while derivating even small errors in measured data can be amplified and increase error. However, while integrating, vice versa, as it is a sum noisy parts are canceled out. Overall, I did not have any problems with this lab and I have done derivation, integration, comparison of obtained datas and built a plot.
---

## PW4 - Lab A: Regression and Classification
Computer Science for Physics and Chemistry PW4 – Lab A
**What I built:**
- I used the concrete dataset to predict compressive strength from the ingredients and age. I removed 25 duplicate rows and compared linear regression with polynomial regression.
- I also used KNN and a decision tree to classify whether the concrete strength reached 40 MPa.

**Regression results:**
- Linear regression: test RMSE ≈ 11.19 MPa and test R² ≈ 0.58.
- Degree-3 polynomial regression: test RMSE ≈ 5.96 MPa and test R² ≈ 0.88.
- Degree 4 gave a very good result on training data but a very bad result on test data. This showed overfitting.

**Classification results:**
- Scaled KNN with 7 neighbours: test accuracy ≈ 83.6%.
- Decision tree with maximum depth 5: test accuracy ≈ 84.6%.
- When I increased the classification threshold, fewer weak mixes were incorrectly classified as strong. However, more genuinely strong mixes were also classified as weak.

**Conclusion:**
- In this lab I learnt how to compare regression and classification models using test data. I observed that a model can fit training data very well but still make poor predictions on new data. I also learnt why scaling is important for KNN and why accuracy alone does not show which type of mistake a model makes.

## PW4 - Lab B: PCA, Clustering and Automation
Computer Science for Physics and Chemistry PW4 – Lab B
**What I built:**
- I used PCA to examine the 13 measurements in the wine dataset and compared the results before and after scaling.
- I used K-Means to group the wines without using their cultivar labels. After clustering, I compared the groups with the known cultivars.
- I created a Snakemake workflow to run the data-fetching and both sessions.

**Results:**
- Without scaling, the first principal component was dominated by proline and explained about 99.8% of the variance.
- After scaling, the first two principal components explained about 55.4% of the variance together. Eight components were needed to explain more than 90%.
- I chose 3 clusters based on the elbow plot. Clustering with standardized measurements matched the known cultivars for 172 out of 178 wines (about 96.6%). With raw measurements, it matched 125 out of 178 wines (about 70.2%).

**Conclusion:**
- In this lab I learnt why measurements should be scaled when their numerical ranges are different. PCA helped me look at the data in fewer dimensions, and K-Means found groups without knowing the cultivars beforehand. I also used Snakemake to connect the steps and rerun the affected session when its input changes.