# California Housing Price Prediction 🏡

This repository contains a supervised machine learning project evaluating baseline and rule-based regression techniques applied to the real-world **California Housing Dataset** from `scikit-learn`. The goal is to predict the median house value for California districts based on economic and geographic features.

## 📋 Project Objectives
* Load and preprocess the California Housing dataset.
* Apply feature scaling (Standardization) to prepare the data for machine learning.
* Implement and analyze Linear Regression and Decision Tree Regressor models separately.
* Evaluate and compare performance metrics using Mean Squared Error (MSE), Mean Absolute Error (MAE), and R-squared ($R^2$) scores.

---

## ⚙️ Preprocessing Steps & Justification
1. **Data Integrity Check:** We verified the dataset for missing entries using `.isnull().sum()`. The data is entirely clean with zero missing values.
2. **Feature-Target Separation:** Separated the predictive features ($X$) from our target column ($y$: `MedHouseVal`). This acts as a mandatory barrier to prevent data leakage.
3. **Data Splitting:** Divided the data into a **80% Training set** to train the models and a **20% Testing set** to serve as an unbiased benchmark.
4. **Feature Scaling (Standardization):** Features like `Population` span into thousands, while variables like `AveRooms` sit in single digits. We used `StandardScaler` to normalize the data to a mean of 0 and standard deviation of 1, ensuring all features contribute equally during model weight updates.

---

## 🧠 Regression Algorithms Explanation

### 1. Linear Regression
* **How it works:** It attempts to map a constant trend line (or flat plane) through the data points by finding mathematical coefficients that minimize the residual distance between the line and the actual values.
* **Suitability:** It serves as a classic baseline model to test whether real estate pricing scales predictably and linearly with primary clues like median household income.

### 2. Decision Tree Regressor
* **How it works:** It functions like a logical flowchart, dividing the dataset into smaller segments by asking a sequence of nested yes/no questions based on feature thresholds (e.g., *"Is Median Income > 4.5?"*). 
* **Suitability:** Housing markets naturally rely on non-linear thresholds, regional zip code borders, and localized neighborhood clusters, making rule-based tree segmentation highly effective.

---

## 📊 Model Evaluation and Comparison

After testing both algorithms on unseen test data, the following scorecard table was generated:

| Model Name | MSE *(Lower=Better)* | MAE *(Lower=Better)* | R2 Score *(Higher=Better)* |
| :--- | :---: | :---: | :---: |
| **Decision Tree Regressor** | 0.4940 | 0.4539 | **0.6230** |
| **Linear Regression** | 0.5559 | 0.5332 | **0.5758** |

### 🛠️ Understanding the Metrics
* **MAE (Mean Absolute Error):** The average absolute amount the predictions miss the mark by. Since target values represent hundreds of thousands of dollars, an MAE of `0.4539` means the Decision Tree misses by an average of roughly **\$45,390**.
* **MSE (Mean Squared Error):** This squares individual error margins before averaging them, heavily penalizing models that make occasional, wildly unrealistic guessing errors.
* **R-squared ($R^2$) Score:** Explanatory power grade up to 1.0. A score of `0.6230` shows that the Decision Tree successfully interprets **62.30%** of the underlying variation in California housing costs.

---

## 🏁 Key Findings & Conclusion

* **Best-Performing Algorithm: Decision Tree Regressor ($R^2 = 0.6230$)**
  * *Justification:* The Decision Tree outperforms the linear model across every single evaluation metric. Real estate pricing is intrinsically non-linear; the value of a house can shift abruptly due to local school boundaries or proximity to coastlines. Because the decision tree handles these spatial jumps and step-like rule cutoffs dynamically, it mirrors the actual complexity of the housing market much more closely.
  
* **Worst-Performing Algorithm: Linear Regression ($R^2 = 0.5758$)**
  * *Reasoning:* Linear Regression forces a flat, rigid straight surface over a highly volatile geographic layout. It assumes that house values scale at a fixed, unbending rate across the entire state. This introduces high bias (underfitting), leading to larger guessing gaps and an average error that is roughly **\$8,000 higher** per house than the Decision Tree.

---

## 🚀 How to Run the Code
1. Clone this repository:
   ```bash
   git clone <your-github-repo-link>
