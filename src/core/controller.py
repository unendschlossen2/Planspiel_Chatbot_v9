"""
controller.py — Zentrale Steuerung der RAG-Pipeline

Dies ist die wichtigste Datei im Projekt: Sie orchestriert alle Komponenten
und stellt zwei Hauptfunktionen bereit:

  1. rebuild_database_from_source_files() → Datenbank neu aufbauen
     Ablauf: Dateien laden → Bereinigen → Chunken → Embeddings → LanceDB befüllen

  2. get_bot_response() → Benutzeranfrage beantworten (die RAG-Pipeline)
     Ablauf: Condenser → Embedding → Hybrid-Suche → Reranking → GraphRAG → LLM

Zusätzlich enthält der Controller Hilfsfunktionen für:
  - Datenbank-Informationen abrufen (get_database_info)
  - Datenbanken löschen (delete_collection)
  - Quellenformatierung (format_all_sources)

Diese Datei ist UI-unabhängig: Sie enthält keine Streamlit-Aufrufe.
Die UI (sidebar.py, chat_interface.py) ruft diese Funktionen auf.
"""

import os
import re
import datetime
import lancedb
import shutil
import json

from pathlib import Path
from typing import Set, Tuple, Generator, Dict, Any, List, Optional

import logging
from utils.settings import settings

logger = logging.getLogger(__name__)
from core.model_manager import get_model_manager
from core.database_manager import create_and_populate_lancedb_table, establish_connection

# ── Importe aus den Verarbeitungs- und Generierungsmodulen ──
from generation.retriever import embed_query, query_vector_store
from generation.reranker import load_reranker_model, gap_based_rerank_and_filter
from generation.llm_answer_generator import generate_llm_answer
from generation.graph_rag import inject_graph_context
from generation.context_condenser import condense_query
from generation.query_expander import generate_hypothetical_answer

from utils.file_loader import load_markdown_directory, get_input_files_directory
from text_processing.text_chunking import split_markdown_by_headers
from text_processing.semantic_chunking import semantic_chunking
from text_processing.text_cleanup import normalize_markdown_whitespace
from text_processing.entity_extractor import extract_entities
from text_processing.embedding_generator import embed_chunks


# ═══════════════════════════════════════════════════════════════
# (rebuild_database_from_source_files has been moved to database_builder.py)
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# Quellenformatierung
# ═══════════════════════════════════════════════════════════════

def format_all_sources(citation_map: dict) -> str:
    """
    Formatiert die Quellen-Citations als Markdown-Liste für die Anzeige unter der Antwort.
    
    Beispiel-Ausgabe:
      - [1] **Handbuch.md** (*Deckungsbeitrag*)
      - [2] **Handbuch.md** (*Marketing-Mix*)
    """
    if not citation_map:
        return ""

    sources_list = []
    for source_id in sorted(citation_map.keys()):
        info = citation_map[source_id]
        sources_list.append(f"- [{source_id}] **{info['filename']}** (*{info['header']}*)")
    
    return "\n".join(sources_list)


# ═══════════════════════════════════════════════════════════════
# RAG-Pipeline (Kernlogik)
# ═══════════════════════════════════════════════════════════════

def get_bot_response(
    user_query: str, 
    chat_history: list,
    device: str,
    embedding_model: Any,
    reranker_model: Any = None,
    table: Any = None,
    status: Any = None
) -> Tuple[Generator[str, None, None], str, Dict[str, Any]]:
    """
    Führt die vollständige RAG-Pipeline aus und gibt eine Streaming-Antwort zurück.
    
    Die Pipeline hat 6 Stufen:
      0. Condenser:     Folge-Fragen umformulieren (optional)
      1. Embedding:     Frage in Vektor umwandeln
      2. Retrieval:     Hybrid-Suche in LanceDB (Vektor + FTS)
      3. Reranking:     Ergebnisse mit CrossEncoder neu bewerten (optional)
      4. GraphRAG:      Glossar-Definitionen einschleusen
      5. LLM-Antwort:   Streaming-Antwort generieren
    
    Rückgabe: (Generator für Token-Streaming, formatierte Quellen als String)
    """
    if not table:
        # Notfall-Fallback: Datenbank-Verbindung selbst herstellen
        logger.warning("Warnung: Keine Tabelle übergeben. Versuche Verbindung herzustellen...")
        table = establish_connection(settings.database.persist_path, settings.database.collection_name)

    debug_info = {}

    if not table:
        def err_gen(): yield "Fehler: Datenbank-Tabelle konnte nicht geladen werden."
        return err_gen(), "", debug_info

    if status:
        status.update(label="Kontext analysieren...")

    # ── Stufe 0: Context Condenser ──
    # Folge-Fragen wie "Und wie funktioniert das?" werden unter Einbeziehung
    # des Chat-Verlaufs in eigenständige Fragen umformuliert.
    search_query = user_query
    if settings.pipeline.enable_conversation_memory and len(chat_history) > 1:
        search_query = condense_query(user_query, chat_history)
        if search_query != user_query:
            logger.info(f"Condenser: '{user_query}' → '{search_query}'")

    # ── Stufe 1: Query Expansion (HyDE) ──
    # Wenn aktiviert, halluziniert das LLM eine ausführliche "Fake"-Antwort
    # auf die Suchanfrage, um das Vektor-Embedding mit relevantem Fachvokabular anzureichern.
    expanded_search_text = search_query
    if settings.pipeline.enable_query_expansion:
        if status: status.update(label="Führe Query Expansion (HyDE) aus...")
        from generation.query_expander import generate_hypothetical_answer
        hypothetical_answer = generate_hypothetical_answer(search_query)
        if hypothetical_answer:
            # Wir hängen die originale Frage und die Halluzination zusammen
            expanded_search_text = f"{search_query}\n\n{hypothetical_answer}"
            debug_info["hyde_expansion"] = hypothetical_answer
            if status: status.write("🧠 Query Expansion (HyDE) angewendet.")
            logger.info("Query Expansion (HyDE) erfolgreich angewendet.")

    logger.info(f"Suche nach Dokumenten für: '{search_query}'...")
    if status: status.update(label="Durchsuche Datenbank (Hybrid)...")
    
    # ── Stufe 2: Query-Embedding ──
    # Die Suchanfrage (oder der erweiterte Text) wird in einen Vektor umgewandelt
    query_embedding = embed_query(
        model=embedding_model, 
        query_text=expanded_search_text
    )
    
    # ── Stufe 3: Hybrid Retrieval (Vektor + FTS) ──
    # Entity-Boosting: Erkannte Schlüsselbegriffe werden dem Suchtext hinzugefügt
    query_entities = []
    if settings.pipeline.enable_hybrid_retrieval:
        # Entity-Extraktion nur auf der originalen Frage ausführen, 
        # damit halluzinierte Wörter die Volltextsuche nicht fluten
        query_entities = extract_entities(search_query)
        logger.info(f"Hybrid Retrieval - Extrahierte Entitäten: {query_entities}")

    retrieved_docs = query_vector_store(
        table=table, 
        query_text=expanded_search_text,
        fts_query=search_query,
        query_embedding=query_embedding, 
        top_k=settings.pipeline.retrieval_top_k if settings.pipeline.use_reranker else settings.pipeline.default_retrieval_top_k,
        boost_entities=query_entities
    )
    
    debug_info["initial_results_count"] = len(retrieved_docs)
    if status: status.write(f"🔍 {len(retrieved_docs)} Rohergebnisse gefunden.")
    
    final_docs = retrieved_docs
    
    # ── Stufe 3: Reranking (optional) ──
    # CrossEncoder bewertet jedes Ergebnis einzeln und filtert per Gap-Detection
    if settings.pipeline.use_reranker and reranker_model and retrieved_docs:
        if status: status.update(label="Bewerte Ergebnisse (Reranking)...")
        final_docs = gap_based_rerank_and_filter(
            user_query=search_query,
            initial_retrieved_docs=retrieved_docs,
            reranker_model=reranker_model,
            min_absolute_rerank_score_threshold=settings.pipeline.min_absolute_score_threshold,
            min_chunks_to_llm=settings.pipeline.min_chunks_to_llm,
            max_chunks_to_llm=settings.pipeline.max_chunks_to_llm,
            min_chunks_for_gap_detection=settings.pipeline.min_chunks_for_gap_detection,
            gap_detection_factor=settings.pipeline.gap_detection_factor,
            small_epsilon=settings.pipeline.small_epsilon
        )
        debug_info["reranked_docs"] = [{"id": d["id"], "score": d.get("rerank_score", 0.0)} for d in final_docs]
        if status: status.write(f"⚖️ Top {len(final_docs)} Dokumente nach Reranking ausgewählt.")

    if not final_docs:
        def no_docs_gen(): yield "Ich konnte leider keine relevanten Informationen zu Ihrer Anfrage im Handbuch finden."
        return no_docs_gen(), "", debug_info

    # ── Stufe 4: GraphRAG Light ──
    # Glossar-Definitionen für erkannte Begriffe dem Prompt hinzufügen.
    # Für das Matching wird der Child-Text verwendet (nicht der breite Parent-Context).
    retrieved_text_for_glossary = " ".join([d.get('original_child_text', d.get('document', '')) for d in final_docs])
    glossary_defs, glossary_used = inject_graph_context(search_query, retrieved_text_for_glossary)
    
    if glossary_used:
        logger.info(f"GraphRAG: {len(glossary_defs)} Definitionen gefunden. Integriere als Source.")
        # Glossar als ersten Chunk einfügen, damit es [Source ID: 1] bekommt
        glossary_chunk = {
            'document': "\n".join(glossary_defs),
            'metadata': {
                'source_filename': 'Glossar',
                'header_text': 'Begriffsdefinitionen'
            }
        }
        final_docs.insert(0, glossary_chunk)

    # ── Stufe 5: LLM-Antwort generieren (Streaming) ──
    logger.info("Generiere Antwort (Streaming)...")
    if status: status.update(label="Generiere Antwort...")
    
    llm_answer_generator, citation_map = generate_llm_answer(
        user_query=search_query,
        retrieved_chunks=final_docs,
        chat_history=chat_history
    )

    # Quellen sofort formatieren (werden unter der Antwort angezeigt)
    sources_text = format_all_sources(citation_map)

    return llm_answer_generator, sources_text, debug_info


# ═══════════════════════════════════════════════════════════════
# Hilfsfunktionen für die Datenbank-Verwaltung
# ═══════════════════════════════════════════════════════════════




def get_database_info() -> List[Dict[str, Any]]:
    """
    Sammelt Informationen über alle vorhandenen Datenbank-Tabellen.
    
    Für jede Tabelle wird zurückgegeben:
      - name:    Tabellenname
      - created: Erstellungsdatum
      - size:    Anzahl der Zeilen
      - sources: Liste der Quelldateien (aus dem Manifest)
    """
    db_path = settings.database.persist_path
    
    if not os.path.exists(db_path):
        return []

    databases = []
    try:
        db = lancedb.connect(db_path)
        table_names = db.table_names()
        
        for t_name in table_names:
            try:
                tbl = db.open_table(t_name)
                count = tbl.count_rows()
            except:
                count = "Unbekannt"
            
            # Quellen-Manifest suchen (Namenskonvention: {tabellenname}_sources.json)
            manifest_path = os.path.join(db_path, f"{t_name}_sources.json")
            source_files = []
            creation_date = "N/A"
            
            if os.path.exists(manifest_path):
                # Erstellungsdatum aus der Manifest-Datei lesen
                c_time = os.path.getctime(manifest_path)
                creation_date = datetime.datetime.fromtimestamp(c_time).strftime('%Y-%m-%d %H:%M')
                
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        source_files = json.load(f)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON-Syntaxfehler in {manifest_path}: {e}")
                except OSError as e:
                    logger.warning(f"Lese-Fehler bei {manifest_path}: {e}")
            else:
                 # Fallback: Erstellungsdatum aus dem LanceDB-Ordner
                 table_file = os.path.join(db_path, f"{t_name}.lance")
                 if os.path.exists(table_file):
                      c_time = os.path.getctime(table_file)
                      creation_date = datetime.datetime.fromtimestamp(c_time).strftime('%Y-%m-%d %H:%M')

            databases.append({
                "name": t_name,
                "created": creation_date,
                "size": f"{count} Rows",
                "sources": source_files
            })
            
    except Exception as e:
        logger.error(f"Fehler beim Scannen der LanceDB: {e}")
    
    # Neueste Datenbanken zuerst
    databases.sort(key=lambda x: x['created'], reverse=True)
        
    return databases


def delete_collection(collection_name: str) -> Tuple[bool, str]:
    """
    Löscht eine LanceDB-Tabelle und das zugehörige Quellen-Manifest.
    
    Rückgabe: (Erfolg: True/False, Statusmeldung)
    """
    db_path = settings.database.persist_path
    try:
        db = lancedb.connect(db_path)
        if collection_name in db.table_names():
            db.drop_table(collection_name)
            
        # Zugehöriges Manifest ebenfalls löschen
        manifest_path = os.path.join(db_path, f"{collection_name}_sources.json")
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
            
        return True, f"Tabelle '{collection_name}' und Manifest gelöscht."
    except Exception as e:
        return False, f"Fehler beim Löschen der Tabelle '{collection_name}': {e}"
