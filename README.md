# House Price Prediction API

A production-ready machine learning API that predicts residential property prices based on key housing features using a Random Forest Regression model.

## Project Overview

This project demonstrates a complete end-to-end machine learning workflow:

- Data preprocessing  
- Model training using Scikit-Learn  
- Model evaluation  
- Model serialisation with Joblib  
- REST API development using FastAPI  
- Interactive API documentation with Swagger UI  

## Technology Stack

- Python  
- Pandas  
- Scikit-Learn  
- FastAPI  
- Uvicorn  
- Joblib  

## Model Performance

Mean Absolute Error (MAE):

$19,534.81


## API Endpoint

### Predict House Price

**POST** `/predict`

### Example Request

```json
{
  "OverallQual": 7,
  "GrLivArea": 1800,
  "GarageCars": 2,
  "GarageArea": 500,
  "TotalBsmtSF": 1000,
  "FullBath": 2,
  "YearBuilt": 2005
}

#Example Response
{
  "predicted_price": 21938.49
}

#Run Locally
#Install dependencies 
pip install -r requirements.txt

##Train model
python src/train.py

##Start API
uvicorn src.app:app --reload

##Open API documentation
http://127.0.0.1:8000/docs

##Future Improvements

Docker deployment
Cloud deployment (Azure/AWS)
CI/CD pipeline
Feature engineering enhancements
Hyperparameter tuning

Author
Deborah Cole