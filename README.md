
# SuperKart Sales Prediction MLOps Project

## Project Overview
This project builds an automated machine learning workflow to predict product-store sales for SuperKart using product and store-level information.

## Objective
The objective is to predict `Product_Store_Sales_Total` and create an MLOps workflow covering data preparation, model training, model registration, and deployment.

## Dataset
The dataset contains product and store attributes such as product weight, sugar content, product type, product MRP, store size, city type, and store type.

## Model
A Random Forest Regressor was selected as the final model after comparing Decision Tree, Random Forest, and Gradient Boosting models.

## MLOps Components
- Data registered on Hugging Face Dataset Hub
- Final model registered on Hugging Face Model Hub
- Frontend deployed on Hugging Face Spaces
- GitHub Actions workflow created for automation

## Hugging Face Links
Dataset Repository: https://huggingface.co/datasets/Maitryee/superkart-sales-data

Model Repository: https://huggingface.co/Maitryee/superkart-sales-model

Deployed App: https://huggingface.co/spaces/Maitryee/superkart-sales-prediction
