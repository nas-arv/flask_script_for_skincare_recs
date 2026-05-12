from http.client import responses

import pandas as pd
import torch
from flask import Flask, request, jsonify
import joblib
from model_classes import SDCNv3, device

# todo: connect with model classes, make sure it works?

app = Flask(__name__)

# taken manually from colab
sparse_feature_sizes = [15, 5, 1845, 129, 1340, 10, 24]

model = SDCNv3(sparse_feature_sizes=sparse_feature_sizes,
               num_dense_features=7,
               embedding_dim=32)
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
        df[feat] = df[feat].apply(lambda x: le.transform([x])[0]
                                  if x in le.classes_
                                  else 0)
        dense_feats = ['total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count', 'price_usd',
                        'loves_count', 'reviews', 'size']
        df[dense_feats] = scaler.transform(df[dense_feats])
        return df

def prepare_inputs(df):
    # replaces the one from colab
    sparse_inputs = []
    for feat in sparse_features:
        sparse_inputs.append(torch.tensor(df[feat].values, dtype=torch.long))
    dense_input = torch.tensor(df[dense_features].values, dtype=torch.float32)
    return sparse_inputs, dense_input

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        print("Request received")
        user_data = request.json  # data will be given from android app
        print(f"Data from Android: {user_data}")

        # filter by product type user wants
        filtered_products = products[products['secondary_category'].str.contains(
            user_data['requested_type'], case=False, na=False
        )].copy()

        if filtered_products.empty:
            return jsonify({"status": "error", "message": "No products found in this category"})

        # add user answers to rows
        # put other columns that are user decided
        for feat in ['skin_tone', 'skin_type', 'secondary_category', 'highlights', 'price_usd']:
            filtered_products[feat] = user_data[feat]

        # transform data fro model
        processed_df = transform_for_inference(filtered_products)

        # convert to tensors
        s_input, d_input = prepare_inputs(processed_df)

        # model prediction
        with torch.no_grad():
            y_final, _, _ = model(s_input, d_input)

        # rank, format results
        # if there's only 1 product, y_final might be a scalar, we need a numpy array
        scores = y_final.numpy() if len(filtered_products) > 1 else [y_final.item()]
        filtered_products['score'] = scores

        top_5 = filtered_products.sort_values(by='score', ascending=False).head(5)

        results = top_5[['product_name', 'brand_name', 'highlights']].to_dict(orient='records')
        print(results)
        return jsonify({"status": "success", "recommendations": results})

    except Exception as e:

        return jsonify({"status": "error", "message": str(e)})

# start server on local IP
if __name__ == '__main__':
    app.run(host='192.168.1.55', port=5000, debug=True) # listen to all devices in the network