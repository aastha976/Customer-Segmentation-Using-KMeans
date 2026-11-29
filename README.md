# Customer Segmentation using K-Means Clustering

## 📌 Project Overview

This project applies the K-Means Clustering algorithm to segment customers based on their Annual Income and Spending Score. Customer segmentation helps businesses identify different groups of customers and create targeted marketing strategies.

The project also includes Exploratory Data Analysis (EDA), data visualization, the Elbow Method for selecting the optimal number of clusters, and visualization of the final customer segments.

---

## 🎯 Objective

The main objective of this project is to group customers with similar purchasing behavior using Machine Learning. These customer groups can help businesses understand customer preferences and improve marketing decisions.

---

## 🛠️ Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering

---

## 📂 Dataset

**Dataset Name:** Mall Customers Dataset

**Features Used:**
- Customer ID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

For clustering, the following two features were selected:
- Annual Income (k$)
- Spending Score (1-100)

---

## 📊 Project Workflow

1. Load the dataset.
2. Perform Exploratory Data Analysis (EDA).
3. Check dataset information and missing values.
4. Visualize customer distributions.
5. Plot Annual Income vs Spending Score.
6. Apply the Elbow Method to determine the optimal number of clusters.
7. Train the K-Means model.
8. Assign customers to clusters.
9. Visualize customer segments with cluster centroids.
10. Save the segmented dataset.

---

## 📈 Project Outputs

The project generates:

- Gender Distribution
- Age Distribution
- Annual Income Distribution
- Spending Score Distribution
- Scatter Plot
- Elbow Method Graph
- Customer Segmentation Graph
- Segmented Customer Dataset (customer_segments.csv)

---

## 📷 Project Visualizations

### Gender Distribution

![Gender Distribution](images/gender_distribution.png)

---

### Age Distribution

![Age Distribution](images/age_distribution.png)

---

### Annual Income Distribution

![Annual Income Distribution](images/income_distribution.png)

---

### Spending Score Distribution

![Spending Score Distribution](images/spending_distribution.png)

---

### Annual Income vs Spending Score

![Scatter Plot](images/scatter_plot.png)

---

### Elbow Method

![Elbow Method](images/elbow_method.png)

---

### Final Customer Segmentation

![Customer Segmentation](images/customer_segmentation.png)

---

## ▶️ How to Run

1. Clone the repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the project:

```bash
python src/customer_segmentation.py
```

---

## 📁 Project Structure

```text
Customer_Segmentation_Project/
│
├── data/
├── images/
├── notebooks/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔮 Future Improvements

- Determine the optimal number of clusters using additional evaluation metrics.
- Build an interactive dashboard using Streamlit.
- Add customer profiling for each cluster.
- Deploy the project as a web application.

---

