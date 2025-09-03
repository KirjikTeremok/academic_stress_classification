import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


df = pd.read_csv('data/academic_stress.csv')

target_column = 'Rate your academic stress index '
train_features = [x for x in df.columns if x not in [target_column, 'Timestamp']]
cat_columns = []

for column in df.columns:
  column_type = df[column].dtype
  print(f'{column} - {column_type}')
  if column_type == 'object':
    cat_columns.append(column)

cat_columns.remove('Timestamp')

encoder = OrdinalEncoder()
df_cat_encoded = encoder.fit_transform(df[cat_columns])

non_cat_columns = df.columns.difference(cat_columns)
df_encoded = pd.concat([df[non_cat_columns], pd.DataFrame(df_cat_encoded, columns=cat_columns, index=df.index)], axis=1)
df_encoded = df_encoded.dropna()

X = df_encoded[train_features]
y = df_encoded[target_column]

X_train, X_test, y_train, y_test = train_test_split(X ,y, test_size=0.2, random_state=42)

pd.concat([X_train, y_train], axis=1).to_csv('train.csv')
pd.concat([X_test, y_test], axis=1).to_csv('test.csv')

