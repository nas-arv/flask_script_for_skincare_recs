import pandas as pd
import torch
from flask import Flask, request, jsonify
import joblib
import numpy as np
import traceback
from model_classes_quantum_DCN import QuantumDCNAutoInt_v2, device

# todo: make sure the recs work, also: transfer connection with db here

app = Flask(__name__)

# taken manually from colab
# sparse_feature_sizes = [15, 5, 1845, 129, 1340, 10, 24] # the ones for sdcnv3
sparse_feature_sizes = [15, 6, 1837, 130, 1337, 11, 25] # it had crisis idk, for quantum dcn

model = QuantumDCNAutoInt_v2(vocab_sizes=sparse_feature_sizes,
                             num_dense=7,
                             embedding_dim=36,
                             num_heads=6,
                             dropout=0.1,
                             moe_experts=3).to(device)

model.load_state_dict(
    torch.load('best_model.pth', map_location=device)
)
model.eval()

encoders = joblib.load('label_encoders.joblib')
scaler = joblib.load('scaler.joblib')

sparse_features = ['skin_tone', 'skin_type', 'product_name', 'brand_name', 'highlights', 'secondary_category', 'tertiary_category']
dense_features = ['total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count', 'price_usd', 'loves_count', 'reviews', 'size']

products = pd.read_csv("product_info_edited.csv")

# function for translating
def transform_for_inference(df):
    for feat, le in encoders.items():
        if feat in df.columns:
            # encode sparse
            df[feat] = df[feat].apply(lambda x: le.transform([x])[0]
                                      if x in le.classes_
                                      else le.transform(['__unknown__'])[0])
    # scale dense
    df[dense_features] = scaler.transform(df[dense_features])
    return df

def prepare_inputs(df):
    sparse_data = df[sparse_features].values.astype(np.int64)
    sparse_tensor = torch.tensor(sparse_data, dtype=torch.float32).to(device)

    dense_data = df[dense_features].values.astype(np.float32)
    dense_tensor = torch.tensor(dense_data, dtype=torch.float32).to(device)

    return sparse_tensor, dense_tensor

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        print("Request received")
        user_data = request.json  # data will be given from android app
        print(f"Data from Android: {user_data}")

        # filter by product type user wants 
        requested_type = user_data.get('product_type', None)
        if not requested_type:
            return jsonify({"status": "error", "message": "No Product Requested", "type": "no_product_request"})

        filtered_products = products[products['secondary_category'].str.contains(
            requested_type, case=False, na=False
        )].copy()

        if filtered_products.empty:
            print("No products found for category:", requested_type)
            return jsonify({"status": "error", "message": "No products found in this category", "type": "no_product_found"})

        # add user answers to rows
        # put other columns that are user decided
        for feat in ['skin_tone', 'skin_type', 'secondary_category', 'highlights', 'price_usd']:
            filtered_products[feat] = user_data[feat]

        # transform data for model
        processed_df = transform_for_inference(filtered_products.copy())

        # convert to tensors
        sparse_tensor, dense_tensor = prepare_inputs(processed_df)

        # model prediction
        with torch.no_grad():
            logits, _ = model(sparse_tensor, dense_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            # y_final, _, _ = model(sparse_tensor, dense_tensor)

        # rank, format results
        filtered_products['score'] = probabilities

        top_5 = filtered_products.sort_values(by='score', ascending=False).head(5)
        results = top_5[['product_name', 'brand_name', 'highlights']].to_dict(orient='records')
        print(results)

        return jsonify({"status": "success", "recommendations": results})

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"status": "error", "message": traceback.format_exc(), "type": "failed_recommendation"})

# start server on localhost
if __name__ == '__main__':
    app.run(debug=True) # listen to all devices in the network