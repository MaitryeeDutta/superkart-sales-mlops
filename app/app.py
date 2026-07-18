
import gradio as gr
import pandas as pd
import joblib
import spaces
from huggingface_hub import hf_hub_download

# Load the registered model from Hugging Face Model Hub
model_path = hf_hub_download(
    repo_id="Maitryee/superkart-sales-model",
    filename="superkart_sales_model.pkl"
)

model = joblib.load(model_path)

# Prediction function for ZeroGPU Space
@spaces.GPU
def predict_sales(
    Product_Weight,
    Product_Sugar_Content,
    Product_Allocated_Area,
    Product_Type,
    Product_MRP,
    Store_Id,
    Store_Establishment_Year,
    Store_Size,
    Store_Location_City_Type,
    Store_Type
):
    input_data = pd.DataFrame({
        "Product_Weight": [Product_Weight],
        "Product_Sugar_Content": [Product_Sugar_Content],
        "Product_Allocated_Area": [Product_Allocated_Area],
        "Product_Type": [Product_Type],
        "Product_MRP": [Product_MRP],
        "Store_Id": [Store_Id],
        "Store_Establishment_Year": [Store_Establishment_Year],
        "Store_Size": [Store_Size],
        "Store_Location_City_Type": [Store_Location_City_Type],
        "Store_Type": [Store_Type]
    })

    prediction = model.predict(input_data)[0]
    return round(prediction, 2)

# Create Gradio interface
demo = gr.Interface(
    fn=predict_sales,
    inputs=[
        gr.Number(label="Product Weight", value=12.5),
        gr.Dropdown(
            choices=["Low Sugar", "Regular", "No Sugar"],
            label="Product Sugar Content",
            value="Regular"
        ),
        gr.Number(label="Product Allocated Area", value=0.05),
        gr.Dropdown(
            choices=[
                "Frozen Foods", "Dairy", "Canned", "Baking Goods",
                "Health and Hygiene", "Snack Foods", "Meat", "Household",
                "Hard Drinks", "Fruits and Vegetables", "Breads",
                "Soft Drinks", "Breakfast", "Others", "Starchy Foods", "Seafood"
            ],
            label="Product Type",
            value="Snack Foods"
        ),
        gr.Number(label="Product MRP", value=150.0),
        gr.Dropdown(
            choices=["OUT001", "OUT002", "OUT003", "OUT004"],
            label="Store ID",
            value="OUT001"
        ),
        gr.Number(label="Store Establishment Year", value=2009),
        gr.Dropdown(
            choices=["Small", "Medium", "High"],
            label="Store Size",
            value="Medium"
        ),
        gr.Dropdown(
            choices=["Tier 1", "Tier 2", "Tier 3"],
            label="Store Location City Type",
            value="Tier 2"
        ),
        gr.Dropdown(
            choices=["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"],
            label="Store Type",
            value="Supermarket Type1"
        )
    ],
    outputs=gr.Number(label="Predicted Product Store Sales Total"),
    title="SuperKart Sales Prediction",
    description="Enter product and store details to predict total product-store sales."
)

if __name__ == "__main__":
    demo.launch()
