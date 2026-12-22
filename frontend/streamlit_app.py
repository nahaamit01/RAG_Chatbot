''' To run this file: streamlit run frontend/streamlit_app.py'''

import requests
import streamlit as st
import time
import os


## Load the "Data ingestion" part if it doesn't exist..
if not os.path.exists("./chroma_db"):
    st.warning("Vector database not found. Please run ingest.py first.")
    st.stop()

st.title("🤖 MoveOS Training Material Chatbot")

# ==========================================
# USER INPUT :
# ==========================================

question = st.text_input("Ask your question...")

# ==========================================
# QUERY :
# ==========================================

if question:

    with st.spinner("Searching training manual..."):
        

        start = time.time()

        # response = requests.post(
        #     "http://127.0.0.1:8000/chat",
        #     json={
        #         "question": question
        #     }
        # )

        # end = time.time()

        # result = response.json()
        response = requests.post(
            "http://127.0.0.1:8000/chat",
            json={"question": question}
        )

        if response.status_code == 200:
            end = time.time()
            result = response.json()
            print(response.status_code)
            print(response.text)
            st.success(f"Response generated in {end-start:.2f} sec")
            st.markdown("## Answer")
            st.write(result["answer"])
        else:
            st.error(f"API Error: {response.status_code}")
            st.code(response.text)

