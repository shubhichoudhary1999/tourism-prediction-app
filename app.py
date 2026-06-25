import streamlit as st
import pandas as pd
import joblib
import urllib.request
import os

st.title("Tourism Product Purchase Prediction")

MODEL_URL = "https://huggingface.co/ShubhamAIML07/tourism-randomforest-model/resolve/main/trained_model.pkl"

if not os.path.exists("trained_model.pkl"):
urllib.request.urlretrieve(
MODEL_URL,
"trained_model.pkl"
)

model = joblib.load("trained_model.pkl")

age = st.number_input("Age", value=30)

typeofcontact = st.selectbox(
"Type of Contact",
["Self Enquiry", "Company Invited"]
)

citytier = st.number_input("City Tier", value=1)

durationofpitch = st.number_input(
"Duration Of Pitch",
value=15
)

occupation = st.selectbox(
"Occupation",
["Small Business", "Salaried", "Large Business", "Free Lancer"]
)

gender = st.selectbox(
"Gender",
["Female", "Male", "Fe Male"]
)

numberofpersonvisiting = st.number_input(
"Number Of Person Visiting",
value=2
)

numberoffollowups = st.number_input(
"Number Of Followups",
value=2
)

productpitched = st.selectbox(
"Product Pitched",
["Deluxe", "Basic", "Super Deluxe", "Standard", "King"]
)

preferredpropertystar = st.number_input(
"Preferred Property Star",
value=3
)

maritalstatus = st.selectbox(
"Marital Status",
["Unmarried", "Divorced", "Married", "Single"]
)

numberoftrips = st.number_input(
"Number Of Trips",
value=2
)

passport = st.number_input(
"Passport",
value=1
)

pitchsatisfactionscore = st.number_input(
"Pitch Satisfaction Score",
value=3
)

owncar = st.number_input(
"Own Car",
value=1
)

numberofchildrenvisiting = st.number_input(
"Number Of Children Visiting",
value=1
)

designation = st.selectbox(
"Designation",
["Manager", "Executive", "AVP", "Senior Manager", "VP"]
)

monthlyincome = st.number_input(
"Monthly Income",
value=30000
)

if st.button("Predict"):

```
input_df = pd.DataFrame({
    "Age": [age],
    "TypeofContact": [typeofcontact],
    "CityTier": [citytier],
    "DurationOfPitch": [durationofpitch],
    "Occupation": [occupation],
    "Gender": [gender],
    "NumberOfPersonVisiting": [numberofpersonvisiting],
    "NumberOfFollowups": [numberoffollowups],
    "ProductPitched": [productpitched],
    "PreferredPropertyStar": [preferredpropertystar],
    "MaritalStatus": [maritalstatus],
    "NumberOfTrips": [numberoftrips],
    "Passport": [passport],
    "PitchSatisfactionScore": [pitchsatisfactionscore],
    "OwnCar": [owncar],
    "NumberOfChildrenVisiting": [numberofchildrenvisiting],
    "Designation": [designation],
    "MonthlyIncome": [monthlyincome]
})

prediction = model.predict(input_df)

if prediction[0] == 1:
    st.success("Prediction: Customer Will Purchase")
else:
    st.error("Prediction: Customer Will Not Purchase")
```
