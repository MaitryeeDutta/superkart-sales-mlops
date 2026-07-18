
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Create data folder
os.makedirs("data", exist_ok=True)

# Load cleaned dataset from Hugging Face
data_url = "https://huggingface.co/datasets/Maitryee/superkart-sales-data/resolve/main/SuperKart_cleaned.csv"
df = pd.read_csv(data_url)

# Separate features and target
X = df.drop("Product_Store_Sales_Total", axis=1)
y = df["Product_Store_Sales_Total"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Combine features and target
train_data = X_train.copy()
train_data["Product_Store_Sales_Total"] = y_train

test_data = X_test.copy()
test_data["Product_Store_Sales_Total"] = y_test

# Save train and test data
train_data.to_csv("data/train.csv", index=False)
test_data.to_csv("data/test.csv", index=False)

print("Data preparation completed successfully.")
print("Train data shape:", train_data.shape)
print("Test data shape:", test_data.shape)
