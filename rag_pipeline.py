
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


def build_rag_chain(video_id):

    try:
        ytt_api = YouTubeTranscriptApi()

        transcript_list = ytt_api.fetch(video_id, languages=["hi" , "en"])

        transcript = " ".join(chunk.text for chunk in transcript_list)

    except TranscriptsDisabled:
        print("No captions available for this video")
        raise

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.create_documents([transcript])

    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    load_dotenv()

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2
    )

    prompt = PromptTemplate(
        template="""
       you are a halpful assisstant.
       Answer ONLY from the provided transcript context.
       If the context is insufficient, just say you don't know.

       {context}
       Question: {question}
       """,
        input_variables=["context", "question"]
    )

    parallel_chain = RunnableParallel({
        'context': retriever | RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    })

    parser = StrOutputParser()

    main_chain = parallel_chain | prompt | llm | parser

    return main_chain
