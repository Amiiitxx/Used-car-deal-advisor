# 🚗 Used Car Price Prediction & Deal Advisor AI

An AI-powered application that predicts used car prices, evaluates buying deals, and provides intelligent recommendations using Machine Learning and AI Agent technologies.

## 📌 Project Overview

**Used Car Price Prediction & Deal Advisor AI** is an intelligent decision-support system designed to help users make better decisions when buying or evaluating second-hand cars.

The application combines Machine Learning models, data analytics, explainable AI, and an AI-powered agent to estimate vehicle prices and evaluate whether a listed car is a good deal.

## ✨ Key Features

- **Used Car Price Prediction** – Predict estimated market prices using trained Machine Learning models.
- **Deal Advisor** – Compare predicted prices with seller-listed prices.
- **Deal Classification** – Identify whether a vehicle represents a good deal, fair deal, or overpriced deal.
- **AI Car Assistant** – Interact with an AI-powered assistant for car-related insights.
- **SHAP Explainability** – Understand the factors influencing model predictions.
- **Model Comparison** – Compare multiple Machine Learning algorithms.
- **Car Recommendations** – Generate recommendations based on available vehicle data.
- **Loan EMI Calculator** – Estimate monthly car loan payments.

## 🧠 Machine Learning Models

The project explores and compares the following algorithms:

| Algorithm | Purpose |
|---|---|
| Linear Regression | Baseline price prediction |
| Random Forest Regressor | Ensemble-based prediction |
| XGBoost Regressor | Gradient boosting prediction |
| LightGBM Regressor | Efficient gradient boosting |

The trained models are saved using Pickle (`.pkl`) for application-level prediction.

## 🛠️ Technologies Used

**Programming Language**
- Python

**Machine Learning & Data Science**
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM

**Explainable AI**
- SHAP

**AI Agent**
- LangGraph
- Python-based AI tools and workflows

**Data Visualization**
- Matplotlib
- Seaborn

**Application**
- Streamlit

**Development Tools**
- Jupyter Notebook
- VS Code
- Git & GitHub

## 📂 Project Structure

```text
Used-car-deal-advisor/
│
├── app.py
├── requirements.txt
├── retrain_xgboost.py
├── test_agent.py
│
├── configs/
│   └── settings.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── linear_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── xgboost_model.pkl
│
├── artifacts/
│   ├── model_comparison.csv
│   ├── shap_feature_importance.csv
│   └── top_10_car_recommendations.csv
│
├── notebooks/
│   ├── 01_data_loading_and_inspection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_ml_preprocessing.ipynb
│   ├── 04_linear_regression.ipynb
│   ├── 05_random_forest.ipynb
│   ├── 06_xgboost_model.ipynb
│   ├── 07_lightgbm_model.ipynb
│   ├── 08_model_comparison.ipynb
│   ├── 09_shap_explainability.ipynb
│   └── 10_car_price_prediction.ipynb
│
├── src/
│   ├── agent/
│   │   ├── tools/
│   │   ├── chatbot.py
│   │   ├── graph.py
│   │   └── workflow.py
│   │
│   ├── data/
│   ├── features/
│   ├── models/
│   └── utils/
│
├── tests/
│
├── docs/
│
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Amiiitxx/Used-car-deal-advisor.git
```

### 2. Navigate to the Project Directory

```bash
cd Used-car-deal-advisor
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file based on `.env.example` and configure the required API credentials if your AI integration requires them.

Never upload real API keys or passwords to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

## 📊 Model Explainability

SHAP (SHapley Additive exPlanations) is used to interpret model predictions and understand how different vehicle attributes influence estimated prices.

This helps improve the transparency and interpretability of the prediction system.

## 🧪 Testing

Run the test suite using:

```bash
pytest
```

For AI agent tests:

```bash
python test_agent.py
```

## 🎯 Project Objectives

- Develop a practical Machine Learning-based vehicle price prediction system.
- Compare different regression algorithms.
- Improve prediction transparency using Explainable AI.
- Build an AI-powered assistant for used car decision support.
- Help users evaluate second-hand car deals using predicted market values.

## 🔮 Future Enhancements

- Integration with real-time used car listings.
- More advanced vehicle recommendation algorithms.
- Improved conversational AI capabilities.
- Deployment with cloud hosting.
- Continuous model improvement using updated market datasets.

## ⚠️ Disclaimer

The predicted vehicle prices are estimates generated using trained Machine Learning models. Actual market prices may vary depending on vehicle condition, location, ownership history, demand, and other factors.

This application is intended as a decision-support tool and should not be treated as a guaranteed vehicle valuation.

## 👨‍💻 Developer

**Amith Kannan**

GitHub: [@Amiiitxx](https://github.com/Amiiitxx)

## 📜 License

This project is available for educational and research purposes. Add an appropriate open-source license before permitting reuse and redistribution.

---

⭐ If you find this project interesting, consider giving the repository a star!
