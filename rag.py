# import config

# from pathlib import Path

# from langchain_openai import ChatOpenAI
# from langchain_openai import OpenAIEmbeddings

# from langchain_community.vectorstores import FAISS

# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import (
#     RunnableParallel,
#     RunnablePassthrough,
# )


# from prompts import RAG_PROMPT
# from langsmith import traceable

# VECTORSTORE_PATH = Path("vectorstore/faiss_index")


# # -----------------------------------
# # Embeddings
# # -----------------------------------

# embeddings = OpenAIEmbeddings(
#     model="text-embedding-3-small"
# )


# # -----------------------------------
# # Vector Store
# # -----------------------------------

# vectorstore = FAISS.load_local(
#     str(VECTORSTORE_PATH),
#     embeddings,
#     allow_dangerous_deserialization=True,
# )


# retriever = (
#     vectorstore.as_retriever(
#         search_kwargs={"k": 5}
#     )
#     .with_config(run_name="Retriever")
# )


# # -----------------------------------
# # Prompt
# # -----------------------------------

# prompt = RAG_PROMPT.with_config(
#     run_name="Prompt"
# )

# # -----------------------------------
# # Modelo
# # -----------------------------------

# llm = ChatOpenAI(
#     model="gpt-4o-mini",
#     temperature=0,
# ).with_config(
#     run_name="GPT-4o-mini"
# )

# # -----------------------------------
# # Output Parser
# # -----------------------------------

# parser = StrOutputParser().with_config(
#     run_name="Output Parser"
# )

# # -----------------------------------
# # Preparación de entradas
# # -----------------------------------

# inputs = RunnableParallel(
#     context=retriever,
#     question=RunnablePassthrough().with_config(
#         run_name="User Question"
#     ),
# ).with_config(
#     run_name="Prepare Context"
# )

# # -----------------------------------
# # Cadena RAG
# # -----------------------------------

# rag_chain = (
#     inputs
#     | prompt
#     | llm
#     | parser
# ).with_config(
#     run_name="Demo_RAG"
# )



# # -----------------------------------
# # Función pública
# # -----------------------------------
# @traceable(
#     name="rag_pipeline",
#     metadata={
#         "component": "demo_rag",
#         "stage": "full_pipeline",
#     },
# )
# def ask_question(question: str):
#     return rag_chain.invoke(question)

import config

from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from prompts import RAG_PROMPT
from langsmith import traceable


# -----------------------------------
# Configuración
# -----------------------------------

VECTORSTORE_PATH = Path("vectorstore/faiss_index")


# -----------------------------------
# Embeddings
# -----------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# -----------------------------------
# Vector Store
# -----------------------------------

vectorstore = FAISS.load_local(
    str(VECTORSTORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True,
)


# -----------------------------------
# Retriever
# -----------------------------------

retriever = (
    vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )
    .with_config(
        run_name="Retriever"
    )
)


# -----------------------------------
# Prompt
# -----------------------------------

prompt = RAG_PROMPT.with_config(
    run_name="Prompt"
)


# -----------------------------------
# Tool
# -----------------------------------

@tool
def calcular_dias_vacaciones(
    meses_trabajados: int
) -> float:
    """
    Calcula los días de vacaciones acumulados
    proporcionalmente al tiempo trabajado.

    La política establece 15 días de vacaciones
    por cada año trabajado.
    """

    if meses_trabajados < 0:
        raise ValueError(
            "Los meses trabajados no pueden ser negativos."
        )

    return round(
        meses_trabajados * 15 / 12,
        2
    )


# -----------------------------------
# Tool trazada en LangSmith
# -----------------------------------

@traceable(
    name="calcular_dias_vacaciones",
    metadata={
        "component": "tool",
        "stage": "business_logic",
    },
)
def ejecutar_calculo_vacaciones(
    meses_trabajados: int
):
    return calcular_dias_vacaciones.invoke(
        {
            "meses_trabajados": meses_trabajados,
        }
    )


# -----------------------------------
# Modelo
# -----------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
).with_config(
    run_name="GPT-4o-mini"
)


# -----------------------------------
# Modelo con herramientas
# -----------------------------------

tools = [
    calcular_dias_vacaciones
]

llm_with_tools = llm.bind_tools(
    tools
)


# -----------------------------------
# Pipeline RAG
# -----------------------------------

@traceable(
    name="Demo_RAG",
    metadata={
        "component": "demo_rag",
        "stage": "full_pipeline",
    },
)
def run_rag(question: str):

    # -----------------------------------
    # 1. Retrieval
    # -----------------------------------

    documents = retriever.invoke(
        question
    )

    # -----------------------------------
    # 2. Construcción del contexto
    # -----------------------------------

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # -----------------------------------
    # 3. Construcción del prompt
    # -----------------------------------

    messages = prompt.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    # -----------------------------------
    # 4. Primera llamada al LLM
    # -----------------------------------

    response = llm_with_tools.invoke(
        messages
    )

    # -----------------------------------
    # 5. Verificar si el modelo
    #    solicitó una herramienta
    # -----------------------------------

    if response.tool_calls:

        # Convertir el PromptValue
        # en una lista de mensajes
        messages = messages.to_messages()

        # Agregar la respuesta del modelo
        messages.append(response)

        # -----------------------------------
        # 6. Ejecutar las herramientas
        # -----------------------------------

        for tool_call in response.tool_calls:

            if (
                tool_call["name"]
                == "calcular_dias_vacaciones"
            ):

                meses_trabajados = tool_call[
                    "args"
                ][
                    "meses_trabajados"
                ]

                result = ejecutar_calculo_vacaciones(
                    meses_trabajados
                )

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"],
                    )
                )

        # -----------------------------------
        # 7. Segunda llamada al LLM
        # -----------------------------------

        final_response = llm_with_tools.invoke(
            messages
        )

        return final_response.content

    # -----------------------------------
    # 8. No se utilizó ninguna herramienta
    # -----------------------------------

    return response.content


# -----------------------------------
# Función pública
# -----------------------------------

def ask_question(
    question: str
):
    return run_rag(question)