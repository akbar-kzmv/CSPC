import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)
X = concrete.data.features
Y = concrete.data.targets
print(concrete.metadata)
print(concrete.variables.to_string(index=False))
print('Original feature order:', list(X.columns))
X = X.copy()
X.columns = ['cement', 'slag', 'ash', 'water', 'superplastic', 'coarse_agg', 'fine_agg', 'age']
y = Y.iloc[:, 0].rename('strength')
print('Renamed feature order:', list(X.columns))
os.makedirs('data', exist_ok=True)
X.assign(strength=y).to_csv('data/concrete.csv', index=False)
with open('data/concrete_metadata.txt', 'w') as f:
    f.write(str(concrete.metadata) + '\n\n' + concrete.variables.to_string(index=False))
print(X.assign(strength=y).head())
print('Shape:', X.assign(strength=y).shape)
