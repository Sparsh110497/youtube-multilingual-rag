
import streamlit as st
from rag_pipeline import build_rag_chain

st.title("YouTube Multilingual RAG Chatbot")

video_url = st.text_input("Enter YouTube Video URL")

if st.button("Process Video"):

    video_id = video_url.split("v=")[-1].split("&")[0]

    with st.spinner("Processing video..."):
        try:
            st.session_state.chain = build_rag_chain(video_id)
            st.success("Video processed successfully!")

        except Exception as e:
            st.error(f"Error: {e}")

if "chain" in st.session_state:

    question = st.text_input("Ask a question about the video")

    if st.button("Get Answer"):

        with st.spinner("Generating answer..."):
            try:
                response = st.session_state.chain.invoke(question)
                st.write(response)

            except Exception as e:
                st.error(f"Error: {e}")
