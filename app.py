import streamlit as st
from pathlib import Path
from ingest import ingest_document
from rag import (
    retrieve_documents,
    generate_answer,
    collection
)

#Configure application
st.set_page_config(
    page_title="Gemini-RAG-Chatbot",
    page_icon="🤖",
    layout="wide"   
)

#Application heading
st.title("Gemini RAG Chatbot")

st.write(
    "Upload your PDF documents and ask questions " \
    "about their contents"
)

st.divider()

#Sidebar
with st.sidebar:

    st.header("📁Document Upload")

    st.write(
        "Upload PDF documents to your knowledge base."
    )

    with st.form("Upload_form"):

        uploaded_files = st.file_uploader(
            "Choose PDF documents",
            type=["pdf"],
            accept_multiple_files=True
        )

        submit_upload = st.form_submit_button(
            "Process Documents"
        )

    if submit_upload:

        if uploaded_files:
            documents_folder = Path("documents")

            documents_folder.mkdir(
                exist_ok=True
            )

            for uploaded_file in uploaded_files:
                #Get a safe filename
                filename = Path(uploaded_file.name).name

                #Create document path
                file_path = documents_folder / filename

                #Save uploaded PDF
                with open(file_path, "wb") as file:
                    file.write(
                        uploaded_file.getbuffer()
                    )

                #Process the document
                with st.spinner(
                    f"Processing {filename}"
                ):
                    ingest_document(str(file_path))

                st.success(
                    f"{filename} processed successfully!"
                )

        else:

            st.warning("Please upload a PDF first.")

    st.divider()

    st.subheader("Knowledge Base")

    st.metric(
        "Stored document chunks",
        collection.count()
    )

#Initialise chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

#Clear conversation
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []

    st.rerun()

#Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        #Display source
        if message.get("sources"):

            with st.expander("View sources"):
                for source in message["sources"]:
                    st.write(
                        f"{source['filename']}"
                        f"(Page {source['page']})"
                    )

#Chat input
question = st.chat_input(
    "Ask a question about your documents..."
)

if question:
    #check if documents exist
    if collection.count() == 0:
        st.warning(
            "Please upload and process a PDF document first."
        )

    else:
        #Save user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        #Display user question
        with st.chat_message("user"):
            st.markdown(question)

        #Generate chatbot response
        with st.chat_message("assistant"):
            with st.spinner(
                "Searching documents and generating answer..."
            ):
                #Retrieve relevant documents
                documents = retrieve_documents(question)

                #Generate gemini response
                result = generate_answer(
                    question,
                    documents
                )

                answer = result["answer"]

                sources = result["sources"]

            #Display answer
            st.markdown(answer)

            #Display document references
            if sources:

                with st.expander("View Sources"):
                    for source in sources:
                        st.write(
                            f"{source['filename']}"
                            f"(Page {source['page']})"
                        )

            #Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })