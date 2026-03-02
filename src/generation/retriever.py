"""
retriever.py — Suche in der Vektordatenbank (Hybrid-Retrieval)

Dieses Modul ist dafür zuständig, die relevantesten Textabschnitte aus der
Datenbank für eine Benutzerfrage zu finden. Es verwendet Hybrid-Suche:

  Hybrid-Suche = Vektorsuche + Volltextsuche (kombiniert via RRF)

  1. Vektorsuche — Semantische Ähnlichkeit (versteht den SINN der Frage)
  2. Volltextsuche — Exakte Schlüsselwörter (findet genaue Begriffe wie "ROI")
  3. RRF (Reciprocal Rank Fusion) — Fusioniert beide Ergebnislisten

Zusätzlich wird Entity-Boosting unterstützt:
  Erkannte Schlüsselbegriffe werden dem Suchtext hinzugefügt,
  damit die Volltextsuche sie stärker gewichtet.

Das Modul enthält zwei Hauptfunktionen:
  - embed_query()        → Wandelt eine Frage in einen Vektor um
  - query_vector_store() → Führt die Hybrid-Suche in LanceDB aus
"""

from typing import List, Dict, Any, Optional
import lancedb
from sentence_transformers import SentenceTransformer
import numpy as np
import logging
from utils.settings import settings

logger = logging.getLogger(__name__)


def embed_query(
        model: Any,
        query_text: str,
        normalize_embeddings: bool = True
) -> np.ndarray:
    """
    Wandelt eine Benutzerfrage in einen Embedding-Vektor um.
    
    Verwendet den internen "query"-Prompt für moderne Modelle (Qwen3).
    Für Legacy-Modelle wird der Text ohne manuelles Prefix eingebettet.
    """
    if not query_text.strip():
        return np.array([])

    try:
        # ── Moderne Modelle: Eingebauter Prompt ──
        if hasattr(model, 'prompts') and 'query' in model.prompts:
            query_embedding = model.encode(
                query_text,
                prompt_name="query",
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True
            )
        else:
            # ── Fallback ──
            query_embedding = model.encode(
                query_text,
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True
            )
        return query_embedding
    except Exception as e:
        logger.error(f"Fehler beim Embedden der Anfrage: {e}")
        return np.array([])


def query_vector_store(
        table: Any,  # lancedb.table.Table
        query_text: str,       # Text for Vector Search
        fts_query: str,        # Text for Keyword Search
        query_embedding: np.ndarray,
        top_k: int,
        filter_metadata: Optional[Dict[str, str]] = None,
        boost_entities: List[str] = None
) -> List[Dict[str, Any]]:
    """
    Führt eine hybride Suche (Vektor + Volltext) in der LanceDB-Datenbank aus.
    
    Ablauf:
      1. Suchtext vorbereiten (optional: Entity-Boosting anhängen)
      2. Hybrid-Suche ausführen (Vektor + FTS fusioniert per RRF)
      3. Fallback auf reine Vektorsuche bei FTS-Fehler
      4. Ergebnisse formatieren + Duplikate per Parent-Context-Hash entfernen
    
    Rückgabe: Liste von Chunk-Dictionaries mit document, metadata, score
    """
    if top_k <= 0 or not table:
        return []

    # ── Schritt 1: Suchtext vorbereiten (Entity-Boosting für FTS) ──
    # Wir generieren einen expliziten String für den Keyword-Volltext-Index.
    # Anstatt nur Stichwörter anzuhängen, weisen wir die Engine mit der Tantivy-Syntax
    # z.B. ^5.0 an, diese extrahierten Entitäten zwingend stark zu gewichten.
    search_text = fts_query
    if boost_entities:
        top_entities = boost_entities[:10]  # Cap at Top 10
        boost_factor = settings.pipeline.hybrid_retrieval_boost_factor * 10 # Scale up for Tantivy default (usually 1.0)
        boosted_terms = " ".join([f'"{entity}"^{boost_factor:.1f}' for entity in top_entities])
        search_text = f"{fts_query} {boosted_terms}"
        logger.debug(f"Programmatic Boosting aktiv: FTS Query lautet: '{search_text}'")

    logger.info(f"Starte Hybrid-Suche (Vector: '{query_text[:30]}...', FTS: '{search_text}')")

    try:
        # ── Schritt 2: Hybrid-Suche in LanceDB ──
        # mode="hybrid" kombiniert:
        #   - Vektorsuche (semantische Ähnlichkeit via Embedding)
        #   - FTS (exakte Keyword-Suche via Tantivy-Engine)
        # Die Ergebnisse werden intern per RRF (Reciprocal Rank Fusion) fusioniert.
        
        if query_embedding is None or query_embedding.size == 0:
            # Fehlerfall: Kein Embedding vorhanden → nur Textsuche
            logger.warning("Leeres Embedding, führe reine Textsuche aus.")
            search_query = table.search(search_text, query_type="fts").limit(top_k)
        else:
            # Standard: Hybrid-Suche mit Vektor UND Text
            search_query = table.search(query_type="hybrid").vector(query_embedding).text(search_text).limit(top_k)
        
        # ── Schritt 3: Optionaler Metadaten-Filter ──
        # Ermöglicht Einschränkung auf bestimmte Quelldateien etc.
        if filter_metadata:
             where_clauses = [f"{k} = '{v}'" for k, v in filter_metadata.items()]
             if where_clauses:
                 search_query = search_query.where(" AND ".join(where_clauses))
        
        results = search_query.to_list()
        
    except Exception as e:
        logger.error(f"[FEHLER] Fehler bei LanceDB Suche (Hybrid/FTS). Fallback deaktiviert: {repr(e)}")
        # Silent fallback to pure vector search was removed to prevent masking of FTS/Tantivy configuration issues.
        return []

    # ── Schritt 4: Ergebnis-Formatierung und Deduplizierung ──
    retrieved_chunks = []
    seen_hashes = set()  # Hash-Set zur effizienten Duplikat-Erkennung
    
    if not results:
        return []

    for item in results:
        # Metadaten extrahieren (alles außer Vektor und Score-Felder)
        meta = {k: v for k, v in item.items() if k not in ['vector', 'text', '_distance', '_relevance_score']}
        
        doc_id = str(item.get('_rowid', hash(item.get('text', ''))))

        # LanceDB gibt bei Hybrid Search '_relevance_score', bei Vektorsuche '_distance'
        score = item.get('_relevance_score', item.get('_distance', 0.0))
        
        logger.debug(f"ITEM: ID={doc_id} Score={score} TextPrefix={item.get('text', '')[:30]}...")
        
        # ── Parent-Context-Logik ──
        # Wenn ein Chunk einen Parent-Context hat (aus dem zweistufigen Chunking),
        # verwenden wir diesen als LLM-Kontext — er enthält den gesamten Abschnitt
        parent_ctx = item.get('parent_context', '')
        if not parent_ctx:
             parent_ctx = meta.get('parent_context', '')

        # Bevorzuge Parent-Context (vollständiger Abschnitt) vor Child-Text (kleiner Chunk)
        final_context_text = parent_ctx if parent_ctx and len(parent_ctx) > len(item.get('text', '')) else item.get('text')

        # ── Deduplizierung ──
        # Mehrere Child-Chunks können zum gleichen Parent-Abschnitt gehören.
        # Anstatt den gesamten Text zu hashen (teuer), hashen wir eine kleinere Signatur 
        # aus Inhalt und ID, um CPU/Memory zu sparen.
        if parent_ctx and len(parent_ctx) > len(item.get('text', '')):
            signature = parent_ctx[:100] + str(len(parent_ctx))
            content_hash = hash(signature)
        else:
            content_hash = hash(doc_id)
            
        if content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)

        retrieved_chunks.append({
            "id": doc_id,
            "document": final_context_text,          # Wird ans LLM übergeben
            "original_child_text": item.get('text'),  # Wird für Reranker-Scoring verwendet
            "metadata": meta,
            "score": score,
        })

    logger.info(f"{len(retrieved_chunks)} Chunks gefunden.")
    return retrieved_chunks
