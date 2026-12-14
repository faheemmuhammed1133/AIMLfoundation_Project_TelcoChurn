# API Demo: How to Run and Review

The assignment's API Demo deliverable is the demo folder. It contains sample customer requests, a script that calls the running REST API, the saved HTTP responses, and a visual summary of those live predictions.

## Start the services

In the assignment folder, activate the existing environment, install the project dependencies, and start FastAPI:

~~~bash
source ../.venv/bin/activate
brew install libomp  # macOS only, for XGBoost
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

The interactive API page is at http://127.0.0.1:8000/docs. The health endpoint is GET /health. The CRM prediction route is POST /predict. It accepts a customers array and sorts its response from the highest score downward. The top_n parameter defaults to 500 and can be set up to 5,000.

## Replay the API Demo

Keep the API process running. In a second terminal from the same assignment folder:

~~~bash
source ../.venv/bin/activate
python demo/run_api_demo.py
python demo/create_api_preview.py
~~~

The script sends five individual requests, then one batch request to demonstrate cross-customer ranking. It checks that all five individual calls return one result and that the batch results are sorted by score. It writes the responses to demo/api_demo_results.json. The PNG preview is rebuilt from the saved batch response.

## Files in the demo folder

- sample_requests.json: five feature-only requests with demonstration IDs; no target label is sent to the API.
- run_api_demo.py: sends five single-customer calls and one five-customer ranking call.
- api_demo_results.json: exact JSON responses and HTTP statuses from the live service.
- api_demo_preview.png: readable visual summary of the live batch response.
- create_api_preview.py: regenerates the preview image from the response JSON.

The preview is a visual rendering of actual API response data. The JSON record is the authoritative request/response evidence.

## Try the Streamlit interface

In a separate terminal, run:

~~~bash
streamlit run streamlit_app.py
~~~

The default mode accepts a CSV or XLSX file with one customer per row. It shows a preview, scores the uploaded cohort, ranks customers, and offers CSV and Excel downloads. Select Enter one customer to use the manual customer form instead. The uploader accepts the workbook's space-separated field names and standard IBM Telco names such as tenure, MonthlyCharges, TotalCharges, SeniorCitizen, PaymentMethod, and customerID.

## Interpreting the response

Each result contains customer_id, churn_probability, risk_band, and risk_rank. The API uses the assignment model's score and a 0.5 display threshold for the high/watch label. These weighted-model scores are useful for ranking but are not calibrated for an Indian operator. The current model was trained on the supplied US cohort.
