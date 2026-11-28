from dataclasses import replace
import json
import logging
import time
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from app_core.models import OllamaError
from app_core.config import Settings
from app_core.db import MongoDBManager, ChromaManager, utc_now
from app_core.models import ModelManager, EmbeddingManager, LLMManager
from app_core.ingestion import DocumentProcessor
from app_core.retrieval import HybridRetriever
from app_core.rag import RAGPipeline
from app_core.evaluation import EvaluationEngine
from app_core.export import ExportManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

st.set_page_config(
    page_title="HYBRID RAG — PDF Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --yellow:#FACC15; --ink:#111111; --grey:#444444; --line:#E5E5E5; }
    .stApp { background:#FFFFFF; color:#111111; }
    section[data-testid="stSidebar"] { background:#111111; border-right:1px solid #222; }
    section[data-testid="stSidebar"] * { color:#FFFFFF; }
    section[data-testid="stSidebar"] .stRadio > label { display:none; }
    section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
        padding:10px 12px; border-radius:10px; margin:2px 0;
    }
    section[data-testid="stSidebar"] .stRadio [aria-checked="true"] {
        background:#312A00 !important; color:#FACC15 !important;
    }
    .brand { padding:20px 8px 28px; }
    .brand-main { font-size:22px; font-weight:800; letter-spacing:-0.5px; }
    .brand-sub { color:#FACC15; font-size:11px; letter-spacing:2px; font-weight:700; }
    .metric-card {
        background:#F7F7F5; border:1px solid #E5E5E5; border-radius:16px;
        padding:18px 20px; min-height:112px; box-shadow:0 8px 22px rgba(0,0,0,.03);
    }
    .metric-label { color:#666; font-size:13px; font-weight:600; }
    .metric-value { color:#111; font-size:29px; font-weight:800; margin-top:7px; }
    .metric-card { overflow:hidden; }
    .metric-card .metric-label, .metric-card .metric-value { white-space:normal; line-height:1.15; }
    .status-ok { color:#087F5B; font-weight:700; }
    .status-bad { color:#C92A2A; font-weight:700; }
    .source-card {
        background:#F7F7F5; border-left:4px solid #FACC15;
        border-radius:8px; padding:10px 12px; margin:6px 0;
    }
    .page-title { font-size:34px; font-weight:800; letter-spacing:-1px; margin-bottom:4px; }
    .page-subtitle { color:#666; margin-bottom:22px; }
    .stButton > button { border-radius:10px; border:1px solid #D8D8D8; }
    .stButton > button[kind="primary"] { background:#FACC15; color:#111; border:none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, status: str | None = None, status_label: str | None = None):
    status_html = f"<div class='{status}'>{status_label or status}</div>" if status else ""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>{status_html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def build_services(settings_dict: dict):
    settings = Settings(**settings_dict)
    settings.ensure_directories()
    mongo = MongoDBManager(settings)
    chroma = ChromaManager(settings)
    model_manager = ModelManager(settings)
    embeddings = EmbeddingManager(settings)
    llm = LLMManager(settings)
    retriever = HybridRetriever(settings, embeddings, chroma)
    processor = DocumentProcessor(settings, embeddings, mongo, chroma)
    pipeline = RAGPipeline(settings, retriever, llm)
    evaluation = EvaluationEngine(settings, retriever, mongo)
    return settings, mongo, chroma, model_manager, embeddings, llm, retriever, processor, pipeline, evaluation


if "settings" not in st.session_state:
    st.session_state.settings = Settings()

settings = st.session_state.settings
services = build_services(settings.__dict__)
(
    settings,
    mongo,
    chroma,
    model_manager,
    embeddings,
    llm,
    retriever,
    processor,
    pipeline,
    evaluation,
) = services

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-main">HYBRID RAG</div>'
        '<div class="brand-sub">PDF INTELLIGENCE</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Upload Documents",
            "Document Library",
            "Chat with Documents",
            "Retrieval Evaluation",
            "Conversation History",
            "Settings",
        ],
        label_visibility="collapsed",
    )

documents = mongo.list_documents()
conversations = mongo.list_conversations()
model_status = model_manager.model_status()


def page_header(title: str, subtitle: str):
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


if page == "Dashboard":
    page_header("Dashboard", "Live local overview of document intelligence operations")
    completed = [doc for doc in documents if doc["processing_status"] == "completed"]
    evaluation_rows = mongo.list_evaluations()
    avg_retrieval = 0
    if evaluation_rows:
        latencies = [
            row["metrics"].get("retrieval_latency_ms", 0)
            for row in evaluation_rows
        ]
        avg_retrieval = sum(latencies) / len(latencies)
    response_latencies = []
    for conversation in conversations:
        for message in mongo.list_messages(conversation["conversation_id"]):
            if message["role"] == "assistant":
                message_metadata = message.get("retrieval_metadata", {})
                latency = message_metadata.get(
                    "total_latency_ms",
                    message_metadata.get("response_latency_ms"),
                )
                if latency is not None:
                    response_latencies.append(float(latency))
    avg_response = (
        sum(response_latencies) / len(response_latencies)
        if response_latencies else 0
    )
    question_count = sum(
        len(mongo.list_messages(conversation["conversation_id"]))
        for conversation in conversations
    ) // 2

    cols = st.columns(4)
    with cols[0]: metric_card("Uploaded PDFs", str(len(documents)))
    with cols[1]: metric_card("Processed documents", str(len(completed)))
    with cols[2]: metric_card("Indexed chunks", str(sum(doc.get("chunk_count", 0) for doc in completed)))
    with cols[3]: metric_card("Conversations", str(len(conversations)))

    cols = st.columns(5)
    with cols[0]: metric_card("Questions asked", str(question_count))
    with cols[1]: metric_card("Avg retrieval latency", f"{avg_retrieval:.1f} ms")
    with cols[2]: metric_card("Avg response latency", f"{avg_response:.1f} ms")
    with cols[3]:
        metric_card("Local model", "Online" if model_status["connected"] else "Offline",
                    "status-ok" if model_status["connected"] else "status-bad",
                    "Status: OK" if model_status["connected"] else "Status: Offline")
    with cols[4]:
        mongo_ok, mongo_message = mongo.health()
        chroma_ok, chroma_message = chroma.health()
        metric_card("Data services",
                    "Ready" if chroma_ok else "Degraded",
                    "status-ok" if chroma_ok and not mongo_ok else "status-ok",
                    "Mongo: fallback" if not mongo_ok else "Mongo: connected")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Recent documents")
        if documents:
            recent = sorted(documents, key=lambda item: item["upload_timestamp"], reverse=True)[:5]
            for doc in recent:
                st.markdown(
                    f"**{doc['file_name']}**  \n"
                    f"{doc['page_count']} pages · {doc['chunk_count']} chunks · "
                    f"{doc['processing_status']}"
                )
        else:
            st.caption("No documents uploaded yet.")
    with right:
        st.subheader("Service health")
        memory = model_manager.memory_status()
        st.write("**Ollama:**", model_status["message"])
        st.write("**LLM model:**", settings.llm_model,
                 "✓" if model_status["llm_available"] else "⚠ not found")
        st.write("**Embedding model:**", settings.embedding_model,
                 "✓" if model_status["embedding_available"] else "⚠ not found")
        st.write("**MongoDB:**", mongo.status_message)
        st.write("**ChromaDB:**", chroma_message)
        st.caption(
            f"RAM available {memory['available_ram_gb']:.1f}/{memory['total_ram_gb']:.1f} GB · "
            f"Ollama model memory approx. {memory['loaded_model_mb']:.0f} MB"
        )

    if evaluation_rows:
        st.subheader("Retrieval performance")
        chart = pd.DataFrame([
            {
                "Run": row["evaluation_id"][:8],
                "Precision@K": row["metrics"]["precision_at_k"],
                "Recall@K": row["metrics"]["recall_at_k"],
                "MRR": row["metrics"]["mrr"],
            }
            for row in reversed(evaluation_rows[-10:])
        ])
        st.plotly_chart(px.bar(chart, x="Run", y=["Precision@K", "Recall@K", "MRR"], barmode="group"),
                        use_container_width=True)


elif page == "Upload Documents":
    page_header("Upload Documents", "Validate, extract, embed and index one or more PDF files")
    uploaded = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded:
        for file in uploaded:
            if not file.name.lower().endswith(".pdf"):
                st.error(f"{file.name}: unsupported file type")
                continue
            if file.size > 100 * 1024 * 1024:
                st.error(f"{file.name}: exceeds the 100 MB limit")
                continue
            if st.button(f"Process {file.name}", key=f"process_{file.name}", type="primary"):
                with st.status(f"Processing {file.name}", expanded=True) as status:
                    st.write("Validating PDF...")
                    result = processor.process(file.getvalue(), file.name)
                    if result["processing_status"] == "completed":
                        st.write(f"Indexed {result['chunk_count']} chunks")
                        status.update(label="Processing complete", state="complete")
                        st.success(f"{file.name} processed successfully")
                    else:
                        status.update(label="Processing failed", state="error")
                        st.error(result.get("error", "Unknown processing error"))


elif page == "Document Library":
    page_header("Document Library", "Search, inspect, reprocess and remove uploaded documents")
    search = st.text_input("Search document name")
    status_filter = st.selectbox("Status", ["All", "completed", "processing", "error"])
    filtered = [
        doc for doc in documents
        if search.lower() in doc["file_name"].lower()
        and (status_filter == "All" or doc["processing_status"] == status_filter)
    ]
    if not filtered:
        st.info("No documents match the current filters.")
    for doc in filtered:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 1, 1, 1.4])
            c1.write(f"**{doc['file_name']}**")
            c2.write(f"{doc['page_count']} pages")
            c3.write(f"{doc['chunk_count']} chunks")
            c4.write(doc["processing_status"])
            c5, c6, c7 = st.columns(3)
            if c5.button("View details", key=f"details_{doc['document_id']}"):
                st.json(doc)
            if c6.button("Reprocess", key=f"reprocess_{doc['document_id']}"):
                with st.spinner("Reprocessing document..."):
                    result = processor.reprocess(doc["document_id"])
                if result["processing_status"] == "completed":
                    st.success("Reprocessing complete")
                else:
                    st.error(result.get("error", "Reprocessing failed"))
            if c7.button("Delete", key=f"delete_{doc['document_id']}"):
                processor.delete(doc["document_id"])
                st.success("Document deleted")
                st.rerun()


elif page == "Chat with Documents":
    page_header("Chat with Documents", "Ask grounded questions across selected PDFs")
    completed_docs = [doc for doc in documents if doc["processing_status"] == "completed"]
    doc_options = {doc["file_name"]: doc["document_id"] for doc in completed_docs}
    selected_names = st.multiselect(
        "Document scope",
        list(doc_options),
        default=list(doc_options),
    )
    selected_ids = [doc_options[name] for name in selected_names]

    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    toolbar = st.columns([1, 1, 5])
    if toolbar[0].button("New conversation"):
        st.session_state.conversation_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.session_state.pending_question = None
        st.rerun()
    if toolbar[1].button("Clear chat"):
        st.session_state.chat_messages = []
        st.session_state.pending_question = None
        st.rerun()

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                st.markdown("**Sources**")
                seen = set()
                for source in message["sources"]:
                    key = (source["file_name"], source["page_number"])
                    if key in seen:
                        continue
                    seen.add(key)
                    st.markdown(
                        f'<div class="source-card">{source["file_name"]} — Page {source["page_number"]}</div>',
                        unsafe_allow_html=True,
                    )
                with st.expander("Retrieved excerpts"):
                    for source in message.get("retrieved", []):
                        meta = source.get("metadata", {})
                        st.caption(f"{meta.get('file_name')} — Page {meta.get('page_number')}")
                        st.write(source["text"])

    pending = st.session_state.pending_question
    question = st.chat_input(
        "Ask a question about the selected documents...",
        disabled=pending is not None,
    )
    if question:
        if not completed_docs:
            st.warning("Upload and process at least one PDF before chatting.")
        elif not selected_ids:
            st.warning("Select at least one PDF in Document scope.")
        else:
            request_id = str(uuid.uuid4())
            pending = {
                "request_id": request_id,
                "question": question,
                "status": "queued",
                "error": "",
                "partial_response": "",
                "document_ids": selected_ids,
            }
            st.session_state.pending_question = pending
            st.session_state.chat_messages.append({
                "role": "user",
                "content": question,
                "request_id": request_id,
            })
            with st.chat_message("user"):
                st.markdown(question)

    pending = st.session_state.pending_question
    should_run = pending is not None and pending["status"] == "queued"
    if pending and pending["status"] in {"failed", "running"}:
        retry_requested = st.button("Retry answer", key=f"retry_{pending['request_id']}")
        if retry_requested:
            pending["status"] = "queued"
            pending["error"] = ""
            pending["partial_response"] = ""
            should_run = True
        elif pending["status"] == "failed":
            st.error(pending.get("error") or "The answer could not be generated.")
            if pending.get("partial_response"):
                st.warning(
                    "Partial output was received but was not saved as an answer:\n\n"
                    + pending["partial_response"]
                )
        else:
            st.warning(
                "The previous request was interrupted before completion. "
                "Retry only if you want to send it again."
            )

    if should_run:
        pending["status"] = "running"
        question = pending["question"]
        request_id = pending["request_id"]
        message_area = st.chat_message("assistant")
        with message_area:
            answer_placeholder = st.empty()
            generated_parts = []
            last_render = [0.0]

            def render_token(token: str) -> None:
                generated_parts.append(token)
                now = time.monotonic()
                if now - last_render[0] >= 0.1:
                    answer_placeholder.markdown("".join(generated_parts) + "▌")
                    last_render[0] = now

            try:
                history = [
                    {"role": message["role"], "content": message["content"]}
                    for message in st.session_state.chat_messages
                    if message.get("request_id") != request_id
                ]
                answer, sources, retrieved, retrieval_metadata = pipeline.ask(
                    question,
                    pending["document_ids"],
                    history,
                    on_token=render_token,
                )
                answer_placeholder.markdown(answer)
                if sources:
                    st.markdown("**Sources**")
                    for source in sources:
                        st.markdown(
                            f'<div class="source-card">{source["file_name"]} — Page {source["page_number"]}</div>',
                            unsafe_allow_html=True,
                        )
                if retrieved:
                    with st.expander("Retrieved context"):
                        for item in retrieved:
                            meta = item.get("metadata", {})
                            st.caption(f"{meta.get('file_name')} — Page {meta.get('page_number')}")
                            st.write(item["text"])
                st.caption(
                    f"Retrieval {retrieval_metadata.get('latency_ms', 0):.0f} ms · "
                    f"Generation {retrieval_metadata.get('generation_latency_ms', 0):.0f} ms · "
                    f"Total {retrieval_metadata.get('total_latency_ms', 0):.0f} ms"
                )

                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "retrieved": retrieved,
                    "retrieval_metadata": retrieval_metadata,
                    "request_id": request_id,
                }
                st.session_state.chat_messages.append(assistant_message)

                conversation_id = st.session_state.conversation_id
                conversation = mongo.get_conversation(conversation_id)
                if not conversation:
                    conversation = {
                        "conversation_id": conversation_id,
                        "title": question[:80],
                        "created_at": utc_now(),
                    }
                conversation["updated_at"] = utc_now()
                try:
                    mongo.save_conversation(conversation)
                    mongo.save_message({
                        "message_id": f"{request_id}:user",
                        "conversation_id": conversation_id,
                        "role": "user",
                        "content": question,
                        "timestamp": utc_now(),
                        "sources": [],
                        "retrieval_metadata": {},
                    })
                    mongo.save_message({
                        "message_id": f"{request_id}:assistant",
                        "conversation_id": conversation_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": utc_now(),
                        "sources": sources,
                        "retrieval_metadata": retrieval_metadata,
                    })
                except Exception:
                    logging.getLogger(__name__).exception("Could not persist chat response")
                    st.warning("Answer generated, but conversation persistence failed.")
                st.session_state.pending_question = None
            except OllamaError as exc:
                pending["status"] = "failed"
                pending["error"] = str(exc)
                pending["partial_response"] = exc.partial_response
                logging.getLogger(__name__).warning(
                    "Chat generation failed request_id=%s error=%s",
                    request_id,
                    exc,
                )
                answer_placeholder.error(str(exc))
                st.info("Your question is preserved. Use Retry answer to try again.")
            except Exception as exc:
                pending["status"] = "failed"
                pending["error"] = "Unexpected error while preparing the answer. See the app log for details."
                pending["partial_response"] = "".join(generated_parts)
                logging.getLogger(__name__).exception(
                    "Unexpected chat failure request_id=%s",
                    request_id,
                )
                answer_placeholder.error(pending["error"])
                st.info("Your question is preserved. Use Retry answer to try again.")


elif page == "Retrieval Evaluation":
    page_header("Retrieval Evaluation", "Run and compare actual retrieval metrics")
    st.caption("Provide expected documents, pages or chunk IDs. Metrics are created only after execution.")
    dataset_text = st.text_area(
        "Evaluation dataset (JSON)",
        value=json.dumps([
            {
                "question": "Example question",
                "relevant_documents": [],
                "relevant_pages": [],
                "relevant_chunk_ids": [],
            }
        ], indent=2),
        height=260,
    )
    if st.button("Run evaluation", type="primary"):
        try:
            dataset = json.loads(dataset_text)
            if not isinstance(dataset, list):
                raise ValueError("Dataset must be a JSON array")
            with st.spinner("Executing retrieval cases..."):
                result = evaluation.run(dataset)
            c1, c2, c3, c4 = st.columns(4)
            metrics = result["metrics"]
            c1.metric("Precision@K", metrics["precision_at_k"])
            c2.metric("Recall@K", metrics["recall_at_k"])
            c3.metric("MRR", metrics["mrr"])
            c4.metric("Avg retrieval latency", f"{metrics['retrieval_latency_ms']} ms")
            st.success(f"Evaluation completed for {metrics['cases_run']} cases")
            st.json(result)
        except Exception as exc:
            st.error(str(exc))

    previous = mongo.list_evaluations()
    if previous:
        st.subheader("Previous evaluation runs")
        rows = [
            {"Timestamp": row["timestamp"], **row["metrics"]}
            for row in reversed(previous)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


elif page == "Conversation History":
    page_header("Conversation History", "Open, rename, delete and export saved conversations")
    search = st.text_input("Search conversations")
    matches = [
        conversation for conversation in conversations
        if search.lower() in conversation["title"].lower()
    ]
    if not matches:
        st.info("No conversations saved.")
    for conversation in matches:
        with st.expander(conversation["title"]):
            new_title = st.text_input(
                "Conversation title",
                value=conversation["title"],
                key=f"title_{conversation['conversation_id']}",
            )
            if st.button("Rename", key=f"rename_{conversation['conversation_id']}"):
                conversation["title"] = new_title
                conversation["updated_at"] = utc_now()
                mongo.save_conversation(conversation)
                st.success("Conversation renamed")
                st.rerun()
            messages = mongo.list_messages(conversation["conversation_id"])
            for message in messages:
                st.markdown(f"**{message['role'].title()}:** {message['content']}")
            export_manager = ExportManager()
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.download_button("TXT", export_manager.text(conversation, messages),
                               f"{conversation['conversation_id']}.txt", "text/plain",
                               key=f"txt_{conversation['conversation_id']}")
            c2.download_button("Markdown", export_manager.markdown(conversation, messages),
                               f"{conversation['conversation_id']}.md", "text/markdown",
                               key=f"md_{conversation['conversation_id']}")
            c3.download_button("JSON", export_manager.json(conversation, messages),
                               f"{conversation['conversation_id']}.json", "application/json",
                               key=f"json_{conversation['conversation_id']}")
            c4.download_button("PDF", export_manager.pdf(conversation, messages),
                               f"{conversation['conversation_id']}.pdf", "application/pdf",
                               key=f"pdf_{conversation['conversation_id']}")
            if c5.button("Delete", key=f"delete_conversation_{conversation['conversation_id']}"):
                mongo.delete_conversation(conversation["conversation_id"])
                st.success("Conversation deleted")
                st.rerun()


elif page == "Settings":
    page_header("Settings", "Configure discovered local models and retrieval behavior")
    model_status = model_manager.model_status()
    st.subheader("Local model health")
    st.write(model_status["message"])
    st.write("Available Ollama models:", ", ".join(model_status["models"]) or "None")

    st.subheader("LLM")
    llm_model = st.selectbox(
        "LLM model",
        model_status["models"] or [settings.llm_model],
        index=(
            (model_status["models"] or [settings.llm_model]).index(settings.llm_model)
            if settings.llm_model in (model_status["models"] or [settings.llm_model])
            else 0
        ),
    )
    ollama_url = st.text_input("Ollama endpoint", settings.ollama_url)
    temperature = st.slider("Temperature", 0.0, 1.0, settings.llm_temperature, 0.05)
    max_tokens = st.number_input("Maximum output tokens", 64, 4096, settings.llm_max_tokens)
    num_ctx = st.number_input("Context window tokens", 512, 8192, settings.llm_num_ctx, step=256)
    timeout = st.number_input("Read timeout (seconds)", 30, 600, settings.llm_timeout)
    connect_timeout = st.number_input(
        "Connection timeout (seconds)",
        1,
        60,
        settings.llm_connect_timeout,
    )
    keep_alive = st.text_input("Model keep-alive", settings.llm_keep_alive)

    st.subheader("Embedding")
    embedding_model = st.selectbox(
        "Embedding model",
        model_status["models"] or [settings.embedding_model],
        index=(
            (model_status["models"] or [settings.embedding_model]).index(settings.embedding_model)
            if settings.embedding_model in (model_status["models"] or [settings.embedding_model])
            else 0
        ),
    )
    embedding_dimension = st.number_input(
        "Embedding dimension",
        1,
        4096,
        settings.embedding_dimension,
    )

    st.subheader("Retrieval")
    c1, c2, c3 = st.columns(3)
    semantic_top_k = c1.number_input("Semantic top-K", 1, 100, settings.semantic_top_k)
    bm25_top_k = c2.number_input("BM25 top-K", 1, 100, settings.bm25_top_k)
    rrf_constant = c3.number_input("RRF constant", 1, 1000, settings.rrf_constant)
    c1, c2, c3 = st.columns(3)
    mmr_lambda = c1.slider("MMR lambda", 0.0, 1.0, settings.mmr_lambda, 0.05)
    final_context_count = c2.number_input("Final context count", 1, 20, settings.final_context_count)
    reranking_enabled = c3.checkbox("Enable reranking", settings.reranking_enabled)
    reranking_model = st.text_input("Optional cross-encoder model", settings.reranking_model)
    semantic_threshold = st.slider(
        "Semantic distance threshold",
        0.0,
        2.0,
        settings.semantic_distance_threshold,
        0.05,
    )

    st.subheader("PDF chunking")
    c1, c2 = st.columns(2)
    chunk_size = c1.number_input("Chunk size (characters, approx. 500 tokens)", 200, 8000, settings.chunk_size)
    chunk_overlap = c2.number_input("Chunk overlap (characters, approx. 75 tokens)", 0, 2000, settings.chunk_overlap)

    st.subheader("Database")
    mongodb_uri = st.text_input("MongoDB URI", settings.mongodb_uri, type="password")
    mongodb_database = st.text_input("MongoDB database", settings.mongodb_database)
    chroma_directory = st.text_input("ChromaDB directory", settings.chroma_directory)

    if st.button("Save settings", type="primary"):
        st.session_state.settings = replace(
            settings,
            ollama_url=ollama_url.rstrip("/"),
            llm_model=llm_model,
            embedding_model=embedding_model,
            embedding_dimension=int(embedding_dimension),
            semantic_top_k=int(semantic_top_k),
            bm25_top_k=int(bm25_top_k),
            rrf_constant=int(rrf_constant),
            mmr_lambda=float(mmr_lambda),
            final_context_count=int(final_context_count),
            reranking_enabled=reranking_enabled,
            reranking_model=reranking_model,
            mongodb_uri=mongodb_uri,
            mongodb_database=mongodb_database,
            chroma_directory=chroma_directory,
            llm_temperature=float(temperature),
            llm_max_tokens=int(max_tokens),
            llm_timeout=int(timeout),
            llm_num_ctx=int(num_ctx),
            llm_connect_timeout=int(connect_timeout),
            llm_keep_alive=keep_alive,
            semantic_distance_threshold=float(semantic_threshold),
            chunk_size=int(chunk_size),
            chunk_overlap=int(chunk_overlap),
        )
        st.success("Settings saved for this session. Add them to .env for restart persistence.")

    if st.button("Run system health check"):
        st.write(model_manager.model_status())
        st.write({"mongodb": mongo.health(), "chroma": chroma.health()})
