import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans


# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Display first 5 rows
print("=" * 50)
print("First 5 Rows")
print("=" * 50)
print(df.head())

# Shape of Dataset
print("\nShape of Dataset:")
print(df.shape)

# Dataset Information
print("\nDataset Information:")
df.info()

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Gender Distribution
plt.figure(figsize=(6,5))

sns.countplot(x="Gender", data=df)

plt.title("Gender Distribution")

plt.savefig("images/gender_distribution.png")

plt.show()


# Age Distribution
plt.figure(figsize=(8,5))

sns.histplot(df["Age"], bins=10, kde=True)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Number of Customers")

plt.savefig("images/age_distribution.png")

plt.show()


# Annual Income Distribution
plt.figure(figsize=(8,5))

sns.histplot(df["Annual Income (k$)"], bins=10, kde=True)

plt.title("Annual Income Distribution")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Number of Customers")

plt.savefig("images/income_distribution.png")

plt.show()


# Spending Score Distribution
plt.figure(figsize=(8,5))

sns.histplot(df["Spending Score (1-100)"], bins=10, kde=True)

plt.title("Spending Score Distribution")

plt.xlabel("Spending Score")

plt.ylabel("Number of Customers")

plt.savefig("images/spending_distribution.png")

plt.show()


# Scatter Plot
plt.figure(figsize=(8,6))

sns.scatterplot(
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    data=df
)

plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")

plt.savefig("images/scatter_plot.png")

plt.show()


# Selecting Required Features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker="o")

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("images/elbow_method.png")

plt.show()


# Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

df["Cluster"] = kmeans.fit_predict(X)

print("\nFirst 5 Rows with Cluster:")
print(df.head())


# Cluster Summary
print("\nCluster Summary:")
print(df.groupby("Cluster").mean(numeric_only=True))

print("\nNumber of Customers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())


# Customer Segmentation Graph
plt.figure(figsize=(10,7))

sns.scatterplot(
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    data=df,
    s=100
)

# Plot Cluster Centers
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")

plt.legend()

plt.savefig("images/customer_segmentation.png")

plt.show()



df.to_csv("data/customer_segments.csv", index=False)

print("\nCustomer Segments saved successfully!")

print("\nProject Completed Successfully!")