# Telco Customer Churn Prediction

Exploratory Data Analysis (EDA) and Machine Learning classification project to predict customer churn using the Telco Customer Churn dataset (`telco_customer.csv`).

## Project Overview

1. **Exploratory Data Analysis (EDA)**
   - Target (`Churn`) distribution and class imbalance check (`No`: ~73.5%, `Yes`: ~26.5%)
   - Correlation heatmap of numerical features
   - Feature analysis against `Churn`: `tenure`, `MonthlyCharges`, `Contract`, and `PaymentMethod`

2. **Data Cleaning & Preprocessing**
   - Dropped `customerID` and duplicate records
   - Converted `TotalCharges` to numeric (`float`)
   - Train/test split (`train_test_split`)
   - Imputation (`SimpleImputer`), scaling (`StandardScaler`), one-hot encoding (`OneHotEncoder`), and target encoding (`LabelEncoder`)

3. **Modeling & Evaluation**
   - Logistic Regression (`LogisticRegression`)
   - Decision Tree (`DecisionTreeClassifier`)
   - Random Forest (`RandomForestClassifier`)
   - Soft Voting Ensemble (`VotingClassifier`)
   - Evaluated with Confusion Matrix, Classification Report, and ROC-AUC Curve
