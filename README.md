# Titanic-Survival-Prediction
Machine Learning project to predict Titanic passenger survival using Logistic Regression, Decision Tree, and Random Forest, with an interactive Streamlit web application.

# Titanic Survival Prediction Using Machine Learning

1. Project Overview
This project predicts whether a passenger would survive the Titanic disaster using Machine Learning techniques. It uses passenger information such as age, gender, ticket class, fare, and family details to predict survival.

2. Objectives
- To analyze a real-world dataset.
- To perform data preprocessing and handle missing values.
- To train different Machine Learning classification algorithms.
- To tune model parameters and compare performance.
- To select the best-performing model.
- To deploy the model using Streamlit.

3. Dataset Description
 Dataset: Titanic Passenger Survival Dataset

The dataset contains passenger details and survival information.

Selected features:
- `pclass` – Passenger ticket class.
- `sex` – Gender of passenger.
- `age` – Passenger age.
- `sibsp` – Number of siblings/spouses.
- `parch` – Number of parents/children.
- `fare` – Ticket fare.
- `embarked` – Port of embarkation.

Target Variable:
- 0 – Did not survive.
- 1 – Survived.

4. Algorithms Used
The following algorithms are used:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

GridSearchCV with 5-fold cross-validation is used for hyperparameter tuning. Models are compared using accuracy, precision, recall, and F1-score.

5. Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Seaborn
- Joblib
- Streamlit
- GitHub

6. Project Structure

```text
Titanic-Survival-Prediction/
├── app.py
├── train_model.py
├── titanic_model.pkl
├── requirements.txt
└── README.md
```

7. How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

8. Prediction
Users enter passenger details into the Streamlit interface and click the **Predict Survival** button. The application displays the predicted survival result and survival probability.

9. Online Deployment
The application is deployed using Streamlit Community Cloud.

Live App: [URL](https://titanic-survival-prediction-himanshu-ik9cazkb2lapwhka3uwt79.streamlit.app/)
10. Conclusion
This project demonstrates the complete Machine Learning workflow, including data preprocessing, model training, hyperparameter tuning, performance evaluation, and deployment. It provides an interactive web application for predicting Titanic passenger survival.

11. Author:
Himanshu Badole  
