import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def resolve_embedding_model_name(embedding_model=None):
    if isinstance(embedding_model, str) and embedding_model.strip():
        return embedding_model.strip()

    model_name = getattr(embedding_model, "model_name", None)
    if isinstance(model_name, str) and model_name.strip():
        return model_name.strip()

    env_model = os.getenv("EMBEDDING_MODEL", "").strip()
    return env_model or DEFAULT_EMBEDDING_MODEL


def get_embedding_model(model_name=None, device=None):
    chosen_model = resolve_embedding_model_name(model_name)
    is_qwen = "qwen3-embedding" in chosen_model.lower()
    chosen_device = device or os.getenv("EMBEDDING_DEVICE", "").strip() or ("cuda" if is_qwen else "cpu")

    if is_qwen:
        return HuggingFaceEmbeddings(
            model_name=chosen_model,
            model_kwargs={"device": chosen_device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
            query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True, "batch_size": 16},
            show_progress=True,
        )

    return HuggingFaceEmbeddings(
        model_name=chosen_model,
        model_kwargs={"device": chosen_device},
        encode_kwargs={"batch_size": 32, "normalize_embeddings": True},
        show_progress=True,
    )


def get_qwen_embedding_model(device=None):
    return get_embedding_model(model_name=QWEN_EMBEDDING_MODEL, device=device)