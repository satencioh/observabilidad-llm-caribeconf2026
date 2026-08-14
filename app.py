import streamlit as st

from rag import ask_question


st.set_page_config(
    page_title="Autover Assistant",
    page_icon="🤖",
    layout="centered",
)

st.title("Autover - Asistente de consulta de manuales")
st.write(
    "Hola, soy tu asistente de confianza. Hazme una pregunta sobre los documentos disponibles."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Escribe tu pregunta")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Consultando..."):
        answer = ask_question(prompt)

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})