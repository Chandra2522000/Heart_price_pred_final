Heart Disease Prediction | PRCP-1016
A machine-learning classification project that explores patient health attributes and predicts the presence of heart disease using a tuned Gradient Boosting model. The project also includes an interactive Streamlit application for demonstrating model predictions.
Important: This is an educational prototype, not a medical device. It has not been clinically validated and must not be used to diagnose, rule out, or guide treatment for heart disease.

Project Overview
- Project ID: PRCP-1016
- Problem type: Binary classification
- Dataset size: 180 patient records
- Target: heart_disease_present (0 = no heart disease, 1 = heart disease present)
- Selected model: Tuned Gradient Boosting Classifier
- Interface: Streamlit
Dataset
The original dataset consists of two CSV files joined using patient_id:
- values.csv – patient predictor variables
- labels.csv – target labels
The modelling workflow removes patient_id from the predictor set and one-hot encodes the categorical thal variable. The resulting modelling table contains 15 predictors and one target column.

The dataset contains only 180 records. Confirm that the dataset's terms permit redistribution before publishing the CSV files in a public repository. If redistribution is not permitted, keep the data out of GitHub and explain how an authorized user can obtain it.
Workflow
1. Load and merge the source CSV files using patient_id.
2. Check data quality, missing values, duplicates, and target distribution.
3. Perform exploratory data analysis and investigate potential outliers.
4. Prepare features, encode thal, and remove the identifier column.
5. Split the data using a stratified train/test split.
6. Train and compare six classification algorithms:
   - Logistic Regression
   - K-Nearest Neighbors
   - Support Vector Machine
   - Decision Tree
   - Random Forest
   - Gradient Boosting
7. Evaluate models using stratified 5-fold cross-validation.
8. Tune selected models using GridSearchCV with ROC-AUC scoring.
9. Evaluate the selected model on the held-out test set.
10. Save the preprocessing-and-model pipeline with Joblib and use it in the Streamlit app.
Final Model – Test Results
Metric	Score
Accuracy	88.89%
Precision	80.00%
Recall	100.00%
F1-score	88.89%
ROC-AUC	95.31%
These results are from a single held-out test set of 36 records (16 positive and 20 negative cases). The small sample means the metrics have substantial uncertainty and should not be interpreted as evidence of clinical performance or generalization to other populations.
Repository Structure
PRCP-1016-Heart-Disease-Prediction/
├── Notebook/
│   └── PRCP-1016_Heart_Disease_Prediction.ipynb
├── Model/
│   └── heart_disease_prediction_model.pkl
├── Streamlit_App/
│   ├── app.py
│   ├── requirements.txt
│   ├── heart_disease_prediction_model.pkl
│   └── heart_disease_app_icon.ico
└── README.md
If the dataset is approved for redistribution, add a Dataset/ folder containing values.csv and labels.csv. Otherwise, do not commit those files.
Run the Streamlit Application
The app expects app.py and heart_disease_prediction_model.pkl to be in the same Streamlit_App/ directory.
1. Open the app folder
cd Streamlit_App
2. Install dependencies
python -m pip install -r requirements.txt
3. Start Streamlit
python -m streamlit run app.py
Streamlit will display a local address in the terminal and open the application in your browser.
Model and Reproducibility Notes
- The saved .pkl file contains a fitted scikit-learn pipeline, including preprocessing/scaling used by the selected model.
- Use a compatible Python and scikit-learn environment when loading the serialized model. The environment used for the app should match the versions in requirements.txt.
- The model expects the same feature definitions and ordering used during training. The Streamlit app prepares the input fields accordingly.
Limitations
- The dataset is small (180 observations), so estimates of performance are unstable.
- A 36-record test set is not sufficient to establish clinical safety or reliability.
- Model probability outputs are not necessarily calibrated individual risk estimates.
- Dataset representativeness, external validation, bias, and clinical utility have not been established.
- This project is intended for learning and demonstration only.
Author
Add your name and relevant profile links here if you want them displayed publicly on GitHub.