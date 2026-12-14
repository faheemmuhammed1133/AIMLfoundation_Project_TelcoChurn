# API Demo Deliverable

This folder contains the case-study API Demo: sample inputs, a replay script for five individual requests and one batch-ranking request, saved responses from the live FastAPI service, and a visual response summary.

For complete instructions, see ../docs/api_demo_guide.md.

To rerun the live demonstration:

1. Start FastAPI from the assignment folder with uvicorn app.main:app --host 127.0.0.1 --port 8000.
2. In a second terminal, run python demo/run_api_demo.py.
3. Run python demo/create_api_preview.py to refresh the PNG from the saved batch response.

The exact HTTP statuses and JSON payloads are in api_demo_results.json. The image is a readable visual summary of the batch response.
