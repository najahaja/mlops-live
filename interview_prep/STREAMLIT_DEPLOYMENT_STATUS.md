# Streamlit Deployment Status Correction

**Status: Deployed and live** on Streamlit Community Cloud: https://mlops-live.streamlit.app/

The repository's Streamlit demo is deployed. The older status **“Prepared, Pending Live Deployment”** in the interview-preparation materials is stale and should not be used. The demo is a read-only public UI backed by the bundled model; the core FastAPI service, MLflow registry, and SQLite operational store remain local and are not deployed as cloud services.

## Interview-materials follow-up

Update these sources, then regenerate the HTML and PDF from the corrected sources:

- `interview_prep/ML_Ops_Live_Interview_Unknowns.md` — verification matrix currently says pending and describes activation as not yet done.
- `interview_prep/ML_Ops_Live_Interview_Guide.html` — generated guide contains the same stale matrix.
- `interview_prep/ML-Ops-Live — Technical Interview Preparation Guide.pdf` — exported PDF snapshot also needs regeneration.
- `README.md` — calls the Streamlit app “cloud ready” and still gives initial deployment instructions; change this to deployed and link to the live app.

## Keep these limitations distinct

Deployment of the Streamlit demo does **not** mean the entire MLOps stack is deployed. The guide should continue to state that Docker/Kubernetes, a cloud PostgreSQL database, and live production API traffic are not implemented. The “local deployment” limitation should explicitly refer to the FastAPI/MLflow core stack, not the public Streamlit frontend.
