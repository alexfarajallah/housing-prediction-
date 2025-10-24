import streamlit as st
import pandas as pd
import joblib


model = joblib.load("house_price_model.pkl")
model_features = joblib.load("model_features.pkl")

st.title("🏠 House Price Prediction")
GrLivArea = st.number_input("Above-ground living area (sq ft):", 500, 5000, step=50)
YearBuilt = st.number_input("Year built:", 1900, 2025)
GarageCars = st.slider("Number of garage cars:", 0, 4, 2)
TotalBsmtSF = st.number_input("Total basement area (sq ft):", 0, 3000, step=50)
FullBath = st.slider("Number of full bathrooms:", 0, 4, 2)
OverallQual = st.slider("Overall quality (1–10):", 1, 10, 5)


Neighborhood = st.selectbox("Neighborhood:", [
    'NAmes','CollgCr','OldTown','Edwards','Somerst','Gilbert','Sawyer','NWAmes',
    'SawyerW','BrkSide','Crawfor','Mitchel','NoRidge','Timber','IDOTRR','ClearCr',
    'SWISU','StoneBr','Blmngtn','MeadowV','BrDale','Veenker','NPkVill','Blueste'
])

SaleCondition = st.selectbox("Sale Condition:", [
    'Normal','Abnorml','Partial','AdjLand','Alloca','Family'
])


input_dict = {
    'GrLivArea': GrLivArea,
    'YearBuilt': YearBuilt,
    'GarageCars': GarageCars,
    'TotalBsmtSF': TotalBsmtSF,
    'FullBath': FullBath,
    'OverallQual': OverallQual,
    'Neighborhood': Neighborhood,
    'SaleCondition': SaleCondition
}

input_df = pd.DataFrame([input_dict])

input_encoded = pd.get_dummies(input_df, columns=['Neighborhood', 'SaleCondition'], drop_first=True)

for col in model_features:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

input_encoded = input_encoded[model_features]  
if st.button("Predict Price"):
    prediction = model.predict(input_encoded)[0]
    st.success(f"Predicted House Price: ${prediction:,.2f}")
