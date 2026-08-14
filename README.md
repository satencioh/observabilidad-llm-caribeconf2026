# Demo de observabilidad con RAG y Streamlit

## Estructura

- ingest.py: carga PDFs, divide documentos y crea el índice FAISS.
- rag.py: carga el índice y define la cadena RAG.
- prompts.py: plantilla del prompt del sistema.
- app.py: interfaz de chat con Streamlit.
- config.py: carga variables de entorno.

## Ejecución

1. Instala dependencias:
   pip install -r requirements.txt

2. Crea un archivo `.env` con tus endpoints y claves:
   - Copia el ejemplo: `copy .env.example .env` (Windows) o `cp .env.example .env` (macOS/Linux).
   - Rellena las variables en `.env` (`OPENAI_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, etc.).

3. Crea el índice FAISS:
   python ingest.py

4. Inicia la app:
   streamlit run app.py
