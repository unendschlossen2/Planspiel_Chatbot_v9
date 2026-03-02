import os
import re
import json
import lancedb
import logging
from typing import Any

from utils.settings import settings
from core.model_manager import get_model_manager
from core.database_manager import create_and_populate_lancedb_table

from utils.file_loader import load_markdown_directory, get_input_files_directory
from text_processing.text_chunking import split_markdown_by_headers
from text_processing.semantic_chunking import semantic_chunking
from text_processing.text_cleanup import normalize_markdown_whitespace
from text_processing.entity_extractor import extract_entities
from text_processing.embedding_generator import embed_chunks

logger = logging.getLogger(__name__)

def rebuild_database_from_source_files(device: str, embedding_model: Any, desired_name: str = ""):
    """
    Baut die Vektordatenbank komplett neu auf.
    
    Ablauf (6 Schritte):
      1. Tabellenname bestimmen (eindeutig, ohne Konflikte)
      2. Markdown-Dateien aus input_files/ laden
      3. Text bereinigen und in Chunks aufteilen
      4. Entitäten extrahieren (optional)
      5. Embeddings generieren und Datenbank befüllen
      6. Quellen-Manifest speichern + VRAM aufräumen
    
    Diese Funktion ist UI-unabhängig — keine Streamlit-Aufrufe.
    Fehler werden als Exceptions nach oben geworfen.
    """
    
    # ── Schritt 1: Tabellenname bestimmen ──
    db_path = settings.database.persist_path
    
    if not os.path.exists(db_path):
        os.makedirs(db_path)
        
    db = lancedb.connect(db_path)
    existing_tables = db.table_names()
    
    # Wunschname bereinigen oder aus Modellname ableiten
    base_name = desired_name.strip()
    if not base_name:
        raw_name = settings.models.embedding_model_name
        base_name = re.sub(r'[^a-zA-Z0-9_\-]+', '_', raw_name)
        if not base_name: base_name = "vector_db"
    
    # Falls Name bereits existiert → Nummerierung anhängen (z.B. "db_1", "db_2")
    final_name = base_name
    counter = 1
    while final_name in existing_tables:
        final_name = f"{base_name}_{counter}"
        counter += 1
        
    logger.info(f"Rebuild: Zieltabelle ist '{final_name}'")

    try:
        # ── Schritt 2: Quelldateien laden ──
        logger.info("Lade Quelldateien und starte Chunking...")
        input_dir = get_input_files_directory()
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Eingabeverzeichnis nicht gefunden: {input_dir}")

        file_stream = load_markdown_directory(input_dir)
        all_chunks_global = []
        source_manifest = []

        # ── Schritt 3 & 4: Bereinigen, Chunken, Entitäten extrahieren ──
        for file_item in file_stream:
            # Manifest-Eintrag direkt beim Streaming erstellen (spart Speicher)
            source_manifest.append({
                "filename": os.path.basename(file_item["source"]),
                "path": file_item["source"],
                "size": len(file_item["content"])
            })
            
            # Text bereinigen (überflüssige Leerzeilen entfernen)
            normalized_content = normalize_markdown_whitespace(file_item["content"])
            
            # Markdown in Chunks aufteilen (je nach Konfiguration)
            if settings.processing.enable_semantic_chunking:
                logger.info(f"Nutze Semantisches Chunking für '{file_item['source']}'...")
                chunks = semantic_chunking(
                    markdown_text=normalized_content,
                    source_filename=file_item["source"],
                    embedding_model=embedding_model,
                    device=device
                )
            else:
                chunks = split_markdown_by_headers(
                    markdown_text=normalized_content,
                    source_filename=file_item["source"],
                    max_tokens_per_chunk=settings.processing.max_tokens_per_chunk,
                    min_tokens_per_chunk=settings.processing.min_tokens_per_chunk
                )

            # Optional: Schlüsselbegriffe extrahieren (für Entity-Boosting in der Suche)
            if settings.processing.enable_entity_extraction:
                logger.info(f"Extrahiere Entitäten für {len(chunks)} Chunks aus '{file_item['source']}'...")
                for chunk in chunks:
                    entities = extract_entities(chunk['content'])
                    if 'metadata' not in chunk:
                        chunk['metadata'] = {}
                    chunk['metadata']['entities'] = entities

            # Chunks in die globale Liste aufnehmen
            all_chunks_global.extend(chunks)

        # ── Schritt 5: Embeddings generieren (Global Batching) ──
        logger.info(f"Generiere Embeddings für alle {len(all_chunks_global)} Chunks auf einmal (Global Batching)...")
        all_files_chunks_with_embeddings = embed_chunks(
            chunks_data=all_chunks_global,
            model_id=settings.models.embedding_model_name,
            device=device,
            preloaded_model=embedding_model,
            normalize_embeddings=True
        )

        # Datenbank befüllen (LanceDB Tabelle erstellen + FTS Index)
        logger.info(f"Fülle die Vektor-Datenbank (LanceDB - Tabelle: {final_name})...")
        create_and_populate_lancedb_table(
            chunks_with_embeddings=all_files_chunks_with_embeddings,
            db_path=settings.database.persist_path,
            table_name=final_name,
            force_rebuild_table=True
        )
        
        # ── Schritt 6: Quellen-Manifest speichern ──
        # Speichert eine JSON-Datei mit Informationen über die verarbeiteten Quelldateien
        manifest_path = os.path.join(settings.database.persist_path, f"{final_name}_sources.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(source_manifest, f, indent=2)
            
        logger.info(f"Quellen-Manifest gespeichert unter: {manifest_path}")

        # Aktive Datenbank-Tabelle in den Einstellungen aktualisieren
        settings.database.collection_name = final_name

        # VRAM aufräumen: Modelle entladen und Cache leeren
        logger.info("VRAM Cleanup: Entlade Modelle und leere Cache...")
        get_model_manager().unload_models()
        # Hinweis: Der Aufrufer (sidebar.py) muss st.cache_resource.clear() aufrufen
        logger.info("VRAM Cleanup Backend ausgeführt.")

    except Exception as e:
        logger.critical(f"Kritischer Fehler beim Neuaufbau der Datenbank: {e}")
        raise e
