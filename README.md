# SMS Spam Detection REST API

This project implements a simple machine learning model pipeline using a public SMS spam dataset. The pipeline performs data preprocessing, model training, evaluation, and deployment through a REST API.

The model classifies SMS messages as either:

- `ham`: legitimate message
- `spam`: unwanted message

## Model Pipeline

The pipeline follows the assignment requirement:

data preprocessing -> training -> evaluation

Implementation:

SMS text data -> TF-IDF vectorization -> Logistic Regression -> evaluation metrics
The preprocessing and model are combined using a scikit-learn Pipeline, so the same transformation used during training is also applied during prediction.

Dataset
The project uses the public SMS Spam Collection dataset stored at:

data/spam.csv
The dataset contains labeled SMS messages with two classes: ham and spam.

Evaluation
The model was trained and tested using an 80/20 split.

Result:

Accuracy: 96.77%

Confusion Matrix:
[[966   0]
 [ 36 113]]
The model performs well overall. It correctly identifies legitimate messages in the test set, but some spam messages are still missed. Improving spam recall would be the main future improvement.

REST API
The trained model is deployed using FastAPI.

Run the API:

uvicorn app.main:app --reload
Open the documentation:

http://127.0.0.1:8000/docs
Prediction endpoint:

POST /predict
Example request:

{
  "message": "Congratulations! You have won a free prize. Claim now"
}
Example response:

{
  "prediction": "spam",
  "spam_probability": 0.95,
  "ham_probability": 0.05
}
How to Run
Install dependencies:

pip install -r requirements.txt
Train the model:

python train.py
Start the API:

uvicorn app.main:app --reload
Project Structure
TicketSenseAI/
  app/
    __init__.py
    main.py
  data/
    spam.csv
  model/
    model.pkl
  reports/
    monitoring.md
  train.py
  README.md
  requirements.txt
