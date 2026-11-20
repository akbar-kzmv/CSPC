from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165) # 165 = this dataset’s UCI id
X = concrete.data.features # pandas DataFrame, one column per input
y = concrete.data.targets # pandas DataFrame with ONE column
print(concrete.metadata) # dict: source, size, missing values, ...
print(concrete.variables) # table: name, role, type, units of each variable