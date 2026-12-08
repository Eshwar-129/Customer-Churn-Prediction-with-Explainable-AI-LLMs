# Customer Churn Prediction with Explainable AI (XAI) & LLMs

End-to-end customer retention intelligence system combining an SMOTE-balanced ML ensemble (**XGBoost + LightGBM + Random Forest**), **SHAP & LIME** explainability, a **Generative LLM** retention strategy layer, a **FastAPI** backend, and an interactive **Streamlit** dashboard.

## Live Deployment

- **Frontend Dashboard (Streamlit Cloud)**: https://customer-churn-prediction-with-explainable-ai-llms-wzsfpucqkae.streamlit.app/
- **Backend API (Render)**: https://customer-churn-prediction-with.onrender.com
- **Interactive API Docs (Swagger UI)**: https://customer-churn-prediction-with.onrender.com/docs
- **Health Check**: https://customer-churn-prediction-with.onrender.com/health

To connect the **Streamlit Cloud** frontend to the deployed backend, set this in Streamlit Cloud **App Settings → Secrets**:
```toml
FASTAPI_URL = "https://customer-churn-prediction-with.onrender.com"
```

## Project Structure

```text
customer-churn-xai/
├── data/
│   └── churn.csv                      # IBM Telco Customer Churn dataset (7,043 rows)
├── models/
│   ├── churn_ensemble_pipeline.pkl    # Saved sklearn Pipeline (preprocessor + voting ensemble)
│   ├── shap_background.joblib         # Background matrix & feature metadata for SHAP/LIME
│   └── model_metadata.json            # Held-out test metrics (ROC-AUC, PR-AUC) & global SHAP
├── src/
│   ├── __init__.py
│   ├── preprocess.py                  # Data cleaning, ColumnTransformer, SMOTE balancing
│   ├── train.py                       # Ensemble training (XGB + LGBM + RF) & artifact export
│   ├── explain.py                     # SHAP & LIME local/global attribution engine
│   ├── llm_service.py                 # OpenRouter LLM prompt & retention strategy generator
│   └── api.py                         # FastAPI service (/health, /metrics, /predict, /explain)
├── tests/
│   └── test_pipeline.py               # Automated API and preprocessing tests
├── app.py                             # Streamlit interactive dashboard
├── requirements.txt                   # Python dependencies
└── Dockerfile                         # Backend container configuration
```

## Quickstart

### 1. Install Dependencies
```bash
uv pip install -r requirements.txt
```

### 2. Train Ensemble & Export Artifacts
```bash
python -m src.train
```

### 3. Configure OpenRouter LLM Integration (Optional)
Set environment variables in `.env` to enable live OpenRouter models (e.g., `openai/gpt-4o-mini`, `meta-llama/llama-3.1-8b-instruct:free`, `openrouter/auto`). If unset, the system serves a deterministic XAI-grounded retention narrative fallback.
```bash
set OPENROUTER_API_KEY=your_openrouter_api_key
set OPENROUTER_MODEL=openai/gpt-4o-mini
set OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

### 4. Start FastAPI Backend
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Launch Streamlit Dashboard
In a second terminal:
```bash
streamlit run app.py
```

### 6. Run Tests
```bash
pytest -v
```

### 7. Docker Deployment (Backend)
```bash
docker build -t churn-xai-api .
docker run -p 8000:8000 -e OPENROUTER_API_KEY=your_openrouter_api_key churn-xai-api
```
