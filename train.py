import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Load dataset
df = pd.read_csv('Housing.csv')

X = df.drop('price', axis=1)
y = df['price']

# 2. Define categorical ('yes'/'no') and numeric columns
cat_cols = ['driveway', 'recroom', 'fullbase', 'gashw', 'airco', 'prefarea']
num_cols = ['lotsize', 'bedrooms', 'bathrms', 'stories', 'garagepl']

# 3. Set up OneHotEncoder inside a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols),
        ('num', 'passthrough', num_cols)
    ]
)

# 4. Bundle preprocessing + Linear Regression into one Pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 5. Train and dump the entire pipeline
pipeline.fit(X, y)

with open('model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
    print("Model trained with OneHotEncoder and saved as model.pkl!")
