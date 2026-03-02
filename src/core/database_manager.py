"""
database_manager.py — LanceDB Vektordatenbank erstellen und verbinden

Dieses Modul verwaltet die LanceDB-Datenbank, in der die Textabschnitte (Chunks)
zusammen mit ihren Embedding-Vektoren gespeichert werden.

Zwei Hauptfunktionen:
  1. create_and_populate_lancedb_table() → Neue Datenbank mit Chunks befüllen
  2. establish_connection()              → Bestehende Datenbank öffnen

Wichtig: Nach dem Befüllen wird automatisch ein Full-Text-Search (FTS) Index
erstellt, der die Hybrid-Suche (Vektor + Keyword) ermöglicht.

Datenstruktur in LanceDB:
  - vector:             Embedding-Vektor (für semantische Suche)
  - text:               Textinhalt des Chunks (für FTS und Anzeige)
  - source_filename:    Aus welcher Datei der Chunk stammt
  - header_text:        Überschriften-Pfad (z.B. "Kapitel > Abschnitt")
  - parent_context:     Gesamter Eltern-Abschnitt (für LLM-Kontext)
"""

from typing import List, Dict, Any
import lancedb
import os
import shutil
import time
import logging

logger = logging.getLogger(__name__)


def create_and_populate_lancedb_table(
        chunks_with_embeddings: List[Dict[str, Any]],
        db_path: str,
        table_name: str,
        force_rebuild_table: bool = True
) -> Any:  # Returns lancedb.table.Table
    """
    Erstellt eine neue LanceDB-Tabelle und befüllt sie mit Chunks + Embeddings.
    
    Parameter:
        chunks_with_embeddings: Liste von Chunk-Dictionaries (mit 'embedding' Key)
        db_path:                Pfad zum Datenbank-Verzeichnis
        table_name:             Name der Tabelle
        force_rebuild_table:    True = Neu erstellen, False = Bestehende laden
    """
    # Datenbank-Verzeichnis erstellen, falls nicht vorhanden
    if not os.path.exists(db_path):
        os.makedirs(db_path, exist_ok=True)

    logger.info(f"Verbinde zu LanceDB unter Pfad: {db_path}")
    db = lancedb.connect(db_path)
    
    existing_tables = db.table_names()
    logger.info(f"Vorhandene Tabellen: {existing_tables}")

    if force_rebuild_table:
        # ── Neue Tabelle erstellen (überschreibt vorhandene) ──
        logger.info(f"Force Rebuild: Erstelle Tabelle '{table_name}' neu...")
        
        # Alle möglichen Metadaten-Schlüssel sammeln (für einheitliche Spaltenstruktur)
        all_metadata_keys = set()
        for chunk in chunks_with_embeddings:
            for k in chunk.get('metadata', {}).keys():
                all_metadata_keys.add(k)
        
        # Chunks in LanceDB-Format umwandeln
        data_for_lance = []
        for chunk in chunks_with_embeddings:
            item = {
                "vector": chunk['embedding'],                          # Embedding-Vektor
                "text": chunk['content'],                              # Textinhalt (für FTS)
                "source_filename": chunk.get('source_filename', ''),   # Quelldatei
                "header_text": chunk.get('header_text', ''),           # Überschriften-Pfad
                "original_base_header": chunk.get('original_base_header', ''),
                "header_level": chunk.get('header_level', 0),          # Überschriften-Ebene (1-4)
                "parent_context": chunk.get('metadata', {}).get('parent_context', "")  # Eltern-Kontext
            }
            
            # Alle Metadaten-Schlüssel einheitlich befüllen (leerer String als Fallback)
            meta = chunk.get('metadata', {})
            for k in all_metadata_keys:
                val = meta.get(k, "")
                if isinstance(val, list):
                    item[k] = ", ".join([str(x) for x in val])
                else:
                    item[k] = val if val is not None else ""
                
            data_for_lance.append(item)

        if not data_for_lance:
            logger.warning("Keine Daten zum Einfügen gefunden.")
            return None

        try:
            # Tabelle erstellen (mode="overwrite" überschreibt vorhandene Tabelle)
            table = db.create_table(name=table_name, data=data_for_lance, mode="overwrite")
            logger.info(f"Tabelle '{table_name}' erfolgreich erstellt mit {len(data_for_lance)} Einträgen.")
            
            # ── FTS-Index erstellen ──
            # Der Full-Text-Search Index ermöglicht Keyword-Suche via Tantivy-Engine.
            # Ohne diesen Index funktioniert nur die reine Vektorsuche.
            logger.info("Erstelle Full-Text-Search (FTS) Index auf Spalte 'text'...")
            start_time = time.time()
            table.create_fts_index("text")
            logger.info(f"FTS Index erstellt in {time.time() - start_time:.2f} Sekunden.")
            
            return table
        except Exception as e:
            logger.error(f"Fehler beim Erstellen der LanceDB-Tabelle: {e}")
            return None

    else:
        # ── Bestehende Tabelle öffnen ──
        logger.info(f"Lade existierende Tabelle '{table_name}'...")
        if table_name in existing_tables:
            try:
                table = db.open_table(table_name)
                logger.info(f"Tabelle '{table_name}' geöffnet.")
                return table
            except Exception as e:
                logger.error(f"Fehler beim Öffnen der Tabelle: {e}")
                return None
        else:
            logger.warning(f"Tabelle '{table_name}' nicht gefunden.")
            return None


def establish_connection(db_path: str, table_name: str) -> Any:
    """
    Stellt eine Verbindung zu einer bestehenden Datenbank-Tabelle her.
    
    Wird beim App-Start aufgerufen, um die aktive Datenbank zu öffnen.
    Gibt None zurück, wenn die Datenbank oder Tabelle nicht existiert.
    """
    try:
        if not os.path.exists(db_path):
            return None
            
        db = lancedb.connect(db_path)
        if table_name in db.table_names():
            return db.open_table(table_name)
    except Exception as e:
        logger.error(f"Fehler bei DB-Verbindung: {e}")
        
    return None
