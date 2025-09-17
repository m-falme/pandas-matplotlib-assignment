# 1. Load and explore a dataset
# 2. Perform basic data analysis
# 3. Visualize results with Matplotlib

import pandas as pd
import matplotlib.pyplot as plt

# Task 1: Load and Explore
try:
    # Load the dataset
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame  

    print("Dataset loaded successfully!\n")
except Exception as e:
    print(f"Error loading dataset: {e}")

# Show first 5 rows
print("First rows of the dataset:")
print(df.head(), "\n")

# Dataset info
print("Dataset Info:")
print(df.info(), "\n")

# Check for missing values
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean data 
df = df.dropna()

# Task 2: Basic Data Analysis
print("Descriptive statistics:")
print(df.describe(), "\n")

# Group by species (target column) and compute mean
grouped = df.groupby("target").mean()
print("Average values by species:\n", grouped, "\n")

# Simple observation example:
print("Observation: Petal length and width are most different across species.\n")

# Task 3: Data Visualization
# 1. Line chart
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart
grouped["petal length (cm)"].plot(kind="bar")
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram
df["sepal width (cm)"].plot(kind="hist", bins=20, edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.show()

# 4. Scatter plot. Sepal length vs petal length
df.plot(kind="scatter", x="sepal length (cm)", y="petal length (cm)")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()
