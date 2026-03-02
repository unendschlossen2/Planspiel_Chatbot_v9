"""
embedding_generator.py — Texte in Vektoren umwandeln

Dieses Modul wandelt Textabschnitte (Chunks) in numerische Vektoren (Embeddings) um.
Diese Vektoren ermöglichen die semantische Suche: Ähnliche Texte haben ähnliche Vektoren.

Es gibt zwei Hauptfunktionen:
  1. generate_embeddings_for_corpus() → Niedrig-Level: Erzeugt Embeddings für eine Liste von Strings
  2. embed_chunks()                   → Hoch-Level: Nimmt Chunk-Dictionaries und fügt Embeddings hinzu

Zwei Embedding-Modi werden unterstützt:
  - Moderne Modelle (z.B. Qwen3-Embedding): Haben eingebaute Prompts (prompt_name),
    der Text wird direkt kodiert — kein manuelles Prefix nötig
  - Legacy-Modelle (z.B. E5): Benötigen ein manuelles Prefix wie "passage: " vor Dokumenten
    und "query: " vor Suchanfragen
"""

from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
import logging

logger = logging.getLogger(__name__)


def generate_embeddings_for_corpus(
        model: Any,
        text_corpus: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = True,
        normalize_embeddings: bool = True
) -> np.ndarray:
    """
    Erzeugt Embedding-Vektoren für eine Liste von Texten.
    
    Parameter:
        model:                Das geladene SentenceTransformer-Modell
        text_corpus:          Liste der zu kodierenden Texte
        batch_size:           Wie viele Texte gleichzeitig verarbeitet werden (GPU-abhängig)
        normalize_embeddings: Wenn True, werden Vektoren auf Länge 1 normalisiert
                             (wichtig für Cosine-Similarity)
    
    Rückgabe:
        NumPy-Array mit Embedding-Vektoren, z.B. Shape (100, 1024) für 100 Texte
    """
    if not text_corpus:
        logger.warning("Textkorpus ist leer. Gebe leeres NumPy-Array für Embeddings zurück.")
        return np.array([])
    
    # ── Erkennung: Modell mit eingebauten Prompts oder Legacy? ──
    # Moderne Modelle (Qwen3) haben ein `prompts`-Attribut mit vordefinierten Prompt-Templates.
    # Bei diesen Modellen wird KEIN manuelles Prefix hinzugefügt — das Modell macht das selbst.
    use_manual_prompt = not (hasattr(model, 'prompts') and model.prompts)

    final_corpus = text_corpus
    if use_manual_prompt:
        # ── Legacy-Modus: Manuelles Prefix hinzufügen ──
        # Ältere Modelle (z.B. E5) erwarten ein Prefix wie "passage: " vor Dokumenten
        prompt = ""
        try:
            from utils.settings import settings
            from utils.file_loader import load_text_file
            prompt = load_text_file(settings.prompts.embedding_prompt_path)
            if prompt:
                logger.info(f"Lade optionalen Embedding-Prompt: '{prompt}'")
        except ImportError:
            logger.warning("Could not import settings/file_loader.")
        except Exception as e:
            logger.error(f"Konnte Embedding-Prompt nicht laden: {e}")
            raise e

        # Prefix an jeden Text anfügen (z.B. "passage: Der Deckungsbeitrag ist...")
        if prompt:
            logger.info(f"Wende Prompt '{prompt}' auf {len(text_corpus)} Dokumente an.")
            final_corpus = [prompt + " " + text for text in text_corpus]
    else:
        logger.info("Modell hat eingebaute Prompts — überspringe manuelles Prefix für Dokumente.")

    # ── Embeddings generieren ──
    # model.encode() verarbeitet alle Texte in Batches und gibt ein NumPy-Array zurück
    logger.info(f"Generiere Embeddings für {len(final_corpus)} Dokumente (Batch-Größe: {batch_size}, Normalisierung: {normalize_embeddings})...")
    try:
        embeddings = model.encode(
            final_corpus,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            device=str(model.device)
        )
        logger.info(f"{len(embeddings)} Embeddings erfolgreich generiert.")
        return embeddings
    except Exception as e:
        logger.error(f"Fehler während der Embedding-Generierung: {e}")
        raise


def embed_chunks(
        chunks_data: List[Dict[str, Any]],
        model_id: str,
        device: str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        preloaded_model: Optional[Any] = None
) -> List[Dict[str, Any]]:
    """
    Fügt Embedding-Vektoren zu einer Liste von Chunk-Dictionaries hinzu.
    
    Dies ist die Hauptfunktion, die beim Datenbank-Aufbau aufgerufen wird.
    Sie nimmt die Chunks aus text_chunking.py und ergänzt jedes Dictionary
    um einen 'embedding'-Schlüssel mit dem Vektor.
    
    Parameter:
        chunks_data:     Liste von Chunk-Dictionaries (aus text_chunking)
        model_id:        Name/Pfad des Embedding-Modells
        device:          "cuda", "rocm" oder "cpu"
        preloaded_model: Optional — falls das Modell bereits geladen ist (spart Zeit)
    """
    if not chunks_data:
        logger.warning("Leere Liste von Chunks empfangen. Keine Embeddings zu generieren.")
        return []

    # ── Modell beschaffen: Entweder übergeben oder über ModelManager laden ──
    model_to_use: Any = None
    if preloaded_model:
        logger.info(f"Verwende vorab geladenes Embedding-Modell für {len(chunks_data)} Chunks.")
        model_to_use = preloaded_model
    else:
        # ModelManager stellt sicher, dass das Modell nur einmal geladen wird (Singleton)
        from core.model_manager import get_model_manager
        logger.info(f"Rufe Embedding-Modell '{model_id}' über ModelManager ab für {len(chunks_data)} Chunks.")
        model_to_use = get_model_manager().load_embedding_model(model_name_or_path=model_id, device=device)

    if model_to_use is None:
        logger.error("Konnte kein Embedding-Modell laden. Breche Embedding-Vorgang ab.")
        return chunks_data

    # ── Texte für Embedding vorbereiten ──
    # Leere Chunks werden übersprungen, die anderen mit ihrem Index gespeichert
    texts_to_embed_map = []
    for i, chunk in enumerate(chunks_data):
        content = chunk.get("content", "")
        if content.strip():
            texts_to_embed_map.append((i, content))
        else:
            # Leerer Chunk bekommt ein leeres Embedding
            chunk['embedding'] = np.array([])

    if not texts_to_embed_map:
        logger.warning("Alle Chunk-Inhalte sind leer oder nur Whitespace. Keine Embeddings generiert.")
        return chunks_data

    # Indices und Texte trennen
    original_indices = [item[0] for item in texts_to_embed_map]
    actual_texts_to_embed = [item[1] for item in texts_to_embed_map]

    # ── Embeddings erzeugen ──
    embeddings_array = generate_embeddings_for_corpus(
        model=model_to_use,
        text_corpus=actual_texts_to_embed,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings
    )

    # ── Embeddings den richtigen Chunks zuordnen ──
    for i, original_idx in enumerate(original_indices):
        if i < len(embeddings_array):
            chunks_data[original_idx]['embedding'] = embeddings_array[i]
        else:
            # Sicherheitscheck (sollte nie eintreten)
            logger.error(f"Nichtübereinstimmung in der Embedding-Anzahl für Chunk-Index {original_idx}. Weise leeres Embedding zu.")
            chunks_data[original_idx]['embedding'] = np.array([])

    logger.info("Hinzufügen von Embeddings zu Chunk-Daten abgeschlossen.")
    return chunks_data