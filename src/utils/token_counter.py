import logging
from transformers import AutoTokenizer
from utils.settings import settings

logger = logging.getLogger(__name__)

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        try:
             model_name = settings.models.embedding_model_name
             
             # Wenn es ein Ollama-Modell ist (z.B. "ollama:qwen:0.5b"), versuche den Namen für HuggingFace zu kürzen
             if model_name.startswith("ollama:"):
                 # Extrahiere den Teil nach "ollama:"
                 stripped_name = model_name[7:]
                 
                 # Konvertiere gängige Ollama-Modellnamen in HuggingFace Repos für die Token-Zählung
                 if "qwen3-embedding" in stripped_name.lower():
                     # Versuche auf das offizielle Qwen Repo zu verweisen, falls der Tokenizer kompatibel ist
                     model_name = "Qwen/Qwen3-Embedding-0.6B" # Fallback Tokenizer für Qwen-Modelle
                 elif "qwen" in stripped_name.lower():
                     model_name = "Qwen/Qwen2.5-1.5B"
                 elif "gemma" in stripped_name.lower():
                     model_name = "google/gemma-2b"
                 else:
                     logger.warning(f"Unbekanntes Ollama-Modell '{stripped_name}' für Tokenizer-Zuordnung. Verwende Fallback.")
                     raise ValueError("Unbekanntes Ollama-Modell")
                 
                 logger.debug(f"HuggingFace Tokenizer-Ersatz für Ollama-Modell: '{model_name}'.")

             _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
             logger.info(f"Tokenizer '{model_name}' geladen.")
        except Exception as e:
             logger.warning(f"Konnte Tokenizer nicht laden: {e}. Verwende Fallback (Wortzählung).")
             _tokenizer = "fallback"
    return _tokenizer

def count_tokens(text: str) -> int:
    """
    Ermittelt die Token-Länge eines Textes.
    Nutzt den HuggingFace Tokenizer des Embedding-Modells oder
    fällt auf eine Wörterschätzung zurück.
    """
    if not text:
        return 0
    tok = get_tokenizer()
    if tok == "fallback":
        return int(len(text.split()) * 1.3)
    return len(tok.encode(text, add_special_tokens=False))
