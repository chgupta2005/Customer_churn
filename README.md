<<<<<<< HEAD
# 📊 Telco Customer Churn Prediction

A **Streamlit web app** that predicts whether a telecommunications customer is likely to churn (and estimates churn probability) using a machine learning model trained on the **Telco Customer Churn dataset**.  
When a customer is predicted to churn, the app also suggests **personalized retention strategies** based on their profile.

---

## 🚀 Features

- **Churn Prediction & Probability** – Predicts whether a customer is likely to churn and displays the churn probability percentage (`predict_proba`).
- **Personalized Retention Strategies** – Runs rule-based business logic (`suggest_retention_strategies`) to recommend targeted actions for at-risk customers.
- **Interactive Streamlit Form UI** – Uses an in-page `st.form` accepting 19 customer features across demographics, account details, and subscribed services.
- **Cached Model & Encoders** – Uses `@st.cache_resource` to load the pre-trained `XGBClassifier` model (`customer_churn_model.pkl`) and `LabelEncoder` mappings (`encoders.pkl`).
- **End-to-End Training Pipeline** – Includes `sample.py` for EDA, preprocessing, class-imbalance handling (`SMOTEENN`), hyperparameter tuning (`GridSearchCV` across Decision Tree, Random Forest, and XGBoost), and model serialization.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Web App:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost, Imbalanced-learn (`SMOTEENN`)
- **Visualization (Training/EDA):** Matplotlib, Seaborn

---

## 📂 Project Structure

```text
├── app.py                       # Main Streamlit web application
├── sample.py                    # EDA, SMOTEENN resampling, GridSearchCV & XGBoost training script
├── customer_churn_model.pkl     # Pre-trained XGBClassifier model and feature names
├── encoders.pkl                 # Pickled LabelEncoder dictionary for categorical features
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## ⚙️ How to Run the App Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

> **Note (Retraining the Model):** `customer_churn_model.pkl` and `encoders.pkl` are already included so the app runs out of the box. If you want to retrain the model using `sample.py`, download the Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) and update the CSV path in `sample.py` before running `python sample.py`.

---

## 📌 Retention Strategy Rules

If a customer is predicted to churn, `suggest_retention_strategies` evaluates their profile and suggests actions such as:

- **Monthly Charges > $150:** Offer a discount or bundle services to reduce monthly cost.
- **Month-to-Month Contract:** Promote longer-term contracts with discounts.
- **No Tech Support:** Offer a free or discounted Tech Support trial.
- **No Online Security:** Provide free Online Security for 3 months.
- **Senior Citizen with Tenure < 12 Months:** Assign a dedicated support representative.
- **Default Fallback:** Maintain engagement with regular offers and communication.

---

## 🎯 Use Cases

- Telecom companies identifying at-risk subscribers early
- Business analysts exploring churn drivers across customer segments
- Customer success teams designing targeted retention campaigns

---

## 📜 License

This project is licensed under the MIT License.
=======
# Customer_churn
>>>>>>> e8f59fb24467dfa75b570a7d0251460964c7a0a9
