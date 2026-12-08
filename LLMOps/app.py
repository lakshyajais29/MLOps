import os
import streamlit as st
from google import genai
from dotenv import load_dotenv
from langfuse import get_client
from rag import create_vector_store, get_context
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

GEMINI_API = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

st.set_page_config(
    page_title="LLMOps",
    page_icon=":robot_face:",
    layout="centered"
)

if not GEMINI_API or not GEMINI_MODEL:
    st.error("Please set the GEMINI_API and GEMINI_MODEL environment variables in your .env file.")
    st.stop()

st.title("AI Support Copilot")
st.caption("Your AI-Powered customer support assistant")

client = genai.Client(api_key=GEMINI_API)
langfuse = get_client()

prompt_path = Path("prompts/support_prompt.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

@st.cache_resource
def load_vector_store():
    return create_vector_store()

vector_store = load_vector_store()

question = st.text_area(
    "Ask a question about your product or service:", 
    height=100)

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question before generating an answer.")
    else:
        with st.spinner("Generating answer..."):
            with langfuse.start_as_current_observation(
                as_type="span",
                name="support-query",
                input={"question": question},
            ) as trace:
                try:
                    with langfuse.start_as_current_observation(
                        as_type="span",
                        name="retrieve-policy-context",
                        input={"query": question, "top_k": 3},
                    ) as retrieval:
                        context, sources = get_context(vector_store, question)
                        retrieval.update(
                            output={"context": context, "sources": sources}
                        )

                    prompt = prompt_template.format(
                        context=context,
                        question=question,
                    )
                    with langfuse.start_as_current_observation(
                        as_type="generation",
                        name="gemini-support-answer",
                        model=GEMINI_MODEL,
                        input=prompt,
                    ) as generation:
                        response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=prompt,
                        )
                        answer = response.text
                        generation.update(output=answer)

                    trace.update(output={"answer": answer, "sources": sources})
                    st.success("Answer generated successfully!")
                    st.text_area("Answer:", value=answer, height=350)
                    st.write("Sources:")
                    for source in sources:
                        st.write(f"- {source}")
                except Exception as e:
                    trace.update(level="ERROR", status_message=str(e))
                    st.error(f"An error occurred while generating an answer: {e}")