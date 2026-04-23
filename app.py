import pandas as pd
import torch
from flask import Flask, request, jsonify
import joblib
# from model_classes import SDCNv3

app = Flask(__name__)

model = None # SDCNV3 etc.. the one dled from colab
# model.load_state_dict(torch.load('best_model.pth', map_user='cpu'))
# model.eval()

encoders = joblib.load('label_encoders.joblib')
scaler = joblib.load('scaler.joblib')

products = pd.read_csv("products_info_edited.csv") # put the latest edited csv here

# function for translating
def transform_for_inference(df):
    for feat, le in encoders.items():
        df[feat] = df[feat].apply(lambda x: le.transform([x])[0]
                                  if x in le.classes_
                                  else 0)
        dense_feats = ['price_usd', ...]
        df[dense_feats] = scaler.transform(df[dense_feats])
        return df

@app.route('/recommend', methods=['POST'])
def recommend():
    user_data = request.json # the data from the user questionnaire that will be saved as json

    # category filtering for secondary_category: for the product the user chooses
    filtered_products = products[products['secondary_category']
    .str.contains(user_data['requested_type'], case=False)].copy()

    if filtered_products.empty:
        return jsonify({"status": "error", "message": "no products found"})

    # fill the user's answers across all the filtered rows
    for feat in ['skin_tone', 'skin_type', ...]:
        filtered_products[feat] = user_data[feat]

    # preprocessing
    processed_df = transform_for_inference(filtered_products)

    # inference
    s_input, d_input, _ = prepare_inputs(processed_df, sparse_features, dense_features, 'cpu')
    with torch.no_grad():
        y_final, _, _ = model(s_input, d_input)

    # ranking
    filtered_products['score'] = y_final.numpy()
    top_5 = filtered_products.sort_values(by='score', ascending=False).head(5)

    # return results to app
    results = top_5[['product_name', 'brand_name', 'highlights']].to_dict(orient='records')
    return jsonify({"status": "success", "recommendations": results})

# start server on local IP
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True) # listen to all devices in the network