# 🚦 Smart Traffic Congestion Management System
### Leveraging Deep Learning (MLP) for Urban Traffic Forecasting

## 📌 Project Overview
This project provides an advanced engineering solution to urban traffic challenges. By utilizing historical data from the **MN DoT (Minnesota Department of Transportation)**, we built a predictive engine that forecasts hourly traffic volume based on a fusion of meteorological, temporal, and social indicators.

## 🚀 Key Achievements
* **Unmatched Accuracy:** Achieved an **R² score of 98.6%** using Multi-Layer Perceptron (MLP).
* **Robust Preprocessing:** Developed a pipeline for cyclical time encoding and surgical cleaning of sensor anomalies.
* **Algorithmic Benchmarking:** Conducted a rigorous comparison across 5 different models (ElasticNet, SVM, KNN, MLP, and KMeans).
* **Real-time Deployment:** Integrated the model with a **Flask-based** interactive dashboard.

## 📊 Performance Matrix (Final Results)
Our benchmarking shows the clear superiority of Neural Networks (MLP) over traditional linear models:

| Algorithm | MAE | RMSE | R² Score | Status |
| :--- | :---: | :---: | :---: | :--- |
| **MLPRegressor** | **178.48** | **233.72** | **98.6%** | **Optimal** |
| **KNN** | 472.82 | 690.85 | 87.9% | Candidate |
| **SVM** | 1416.65 | 1643.70 | 31.7% | Underfitting |
| **ElasticNet** | 1395.31 | 1648.25 | 31.3% | Baseline |
| **KMeans** | 1741.98 | 1984.86 | 0.1% | Inadequate |

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Core ML:** Scikit-Learn, TensorFlow/Keras
* **Analysis:** Pandas, NumPy, Seaborn, Matplotlib
* **Deployment:** Flask, Joblib (Model Serialization)

## 🏗️ Methodology
1. **Feature Engineering:** Extracted hour, day, and month; handled 0°K temperature outliers.
2. **Standardization:** Applied `StandardScaler` to ensure neural network stability and prevent gradient bias.
3. **Training:** Optimized the MLP architecture using the Adam optimizer and ReLU activation functions.
4. **Validation:** Evaluated using Mean Absolute Error (MAE) and R-Squared metrics.

## 👥 Prepared By:
* **Ruba AL-kadi**
* **Raghed AL-mohammadi**
* **Rana AL-ezzi**

**Supervised by:** Eng. Ayman Al-Tina