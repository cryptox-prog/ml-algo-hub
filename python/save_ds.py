import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load the dataset
data = load_breast_cancer()

# Create a DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Target'] = data.target  # Add the target column

# Save to CSV
df.to_csv('breast_cancer.csv', index=False)

print("Saved as 'breast_cancer.csv'")
