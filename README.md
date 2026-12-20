
# 🚚 Freight Rate Prediction Using LightGBM and PSO

**Developed by Rachana Hinge**

## 📌 About the Project
I built this machine learning project to predict freight rates using historical shipment data. I compared different models and used Particle Swarm Optimization (PSO) to improve LightGBM performance.

## 📊 Dataset
- 48,000 historical records (January–October).
- 12,000 records for final predictions.
- Handled missing values, invalid weights, and unseen freight lanes.

## ⚙️ My Approach
- Explored and cleaned the dataset.
- Created features for distance, weight, equipment, routes, and dates.
- Compared a historical baseline, LightGBM, and XGBoost.
- Used chronological validation to evaluate model performance.
- Applied PSO to tune LightGBM hyperparameters.

## 🏆 Results

| Metric | Score |
|---|---:|
| MAE | $139.87 |
| RMSE | $662.05 |
| R² | 0.8124 |
| MAE Improvement | 6.10% |

## 📁 Final Output
- Generated 12,000 freight rate predictions.
- Created December prediction outputs.
- Passed 18 automated tests.

## 🛠️ Tech Stack
Python, Pandas, NumPy, LightGBM, XGBoost, Scikit-learn, PSO, Matplotlib.

---

**Made by Rachana Hinge**
