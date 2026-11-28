# RAG-Based Teaching AI Assistant — Streamlit Demo

## Run locally (Windows)
1. Extract this folder.
2. Open Command Prompt in this folder.
3. Create and activate a virtual environment (recommended):
   ```
   py -m venv venv
   venv\Scripts\activate
   ```
4. Install requirements:
   ```
   pip install -r requirements.txt
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
6. Open the local URL shown in the terminal (usually http://localhost:8501).
7. In the sidebar, enter a Groq API key. Upload a `.txt`, `.json`, or `.joblib` transcript, or paste lecture text; click **Process Lecture**; then ask a question.

Get a Groq API key: https://console.groq.com/keys

## Important project note
The supplied original ZIP contains `main.ipynb`, `README.md`, and `LICENSE`; it does not contain lecture videos, a Vosk model, or precomputed `embeddings.joblib`. This Streamlit app provides the interactive RAG Q&A demonstration using transcript text. The original notebook contains the video-to-audio, Vosk transcription, cleaning, embedding, and RAG pipeline. To demonstrate the complete video workflow, first run the notebook pipeline and then upload its generated transcript (`jsons/clean/*.json`) or `embeddings.joblib` here.

This is a Streamlit interface added for demonstration; it is not the original notebook's UI.
