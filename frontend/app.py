import streamlit as st
import requests


API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Local Academic AI",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Local Academic AI")
st.caption("Your offline university curriculum assistant")

st.divider()

question = st.text_area(
    "Ask a question about your university curriculum",
    placeholder="Example: List all courses offered in Semester VI with their credits.",
    height=120
)

if st.button("Get Answer", type="primary", use_container_width=True):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Searching curriculum documents..."):

                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=180
                )

                response.raise_for_status()
                result = response.json()

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            st.subheader("Answer")

            if "I don't know based on the provided documents." in answer:
                st.warning(answer)
            else:
                st.markdown(answer)

            if sources:
                with st.expander("View source citations"):
                    for source in sources:
                        st.write(
                            f"📄 {source['source']} — Page {source['page']}"
                        )

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the API. Please start the FastAPI server.")

        except requests.exceptions.RequestException as error:
            st.error(f"API request failed: {error}")

st.divider()

st.caption("Powered by Ollama • ChromaDB • FastAPI • Streamlit")
st.caption("Runs locally. Answers are grounded in the provided curriculum.")
