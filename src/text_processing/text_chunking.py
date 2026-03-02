"""
text_chunking.py — Zweistufiges Chunking von Markdown-Dokumenten

Dieses Modul zerlegt lange Markdown-Dokumente in kleinere Textabschnitte (Chunks),
die für die Vektorsuche geeignet sind. Es verwendet ein zweistufiges Verfahren:

  Stufe 1: Struktureller Split
    → Trennung an Markdown-Überschriften (# bis ####)
    → Jeder Abschnitt wird ein eigener Split

  Stufe 2: Rekursiver Split
    → Falls ein Abschnitt zu lang ist (> max_tokens), wird er weiter unterteilt
    → Dabei wird ein Overlap beibehalten (Standard: 40 Tokens),
      damit kein Kontext an den Schnittstellen verloren geht

Besonderheit: Parent-Context
    → Jeder Child-Chunk speichert den gesamten Eltern-Abschnitt als Metadaten
    → Das LLM erhält bei der Antwort nicht nur den kleinen Chunk,
      sondern auch den vollständigen Kontext des Abschnitts
"""

import re
from typing import List, Dict, Any
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)

# Standardwerte für das Chunking
DEFAULT_MAX_TOKENS_PER_CHUNK = 500   # Maximale Chunk-Größe in Tokens (~500 Wörter)
DEFAULT_CHUNK_OVERLAP = 40            # Überlappung zwischen Chunks in Tokens


def _print_feedback(message: str, level: str = "INFO"):
    """Hilfsfunktion für einheitliche Log-Ausgaben."""
    if level == "ERROR":
        logger.error(f"Chunking: {message}")
    else:
        logger.info(f"Chunking: {message}")


from utils.token_counter import count_tokens
from utils.settings import settings


def split_markdown_by_headers(
        markdown_text: str,
        source_filename: str = "unbekannt",
        max_tokens_per_chunk: int = DEFAULT_MAX_TOKENS_PER_CHUNK,
        min_tokens_per_chunk: int = 10,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Dict[str, Any]]:
    """
    Zerlegt ein Markdown-Dokument in durchsuchbare Chunks.
    
    Ablauf:
      1. Struktureller Split an Überschriften (H1-H4) → grobe Abschnitte
      2. Rekursiver Split für zu lange Abschnitte → feinere Chunks mit Overlap
      3. Parent-Context anhängen → jeder Chunk kennt seinen gesamten Eltern-Abschnitt
    
    Rückgabe: Liste von Dictionaries, jedes mit:
      - header_text: Pfad der Überschrift (z.B. "Kapitel 1 > Abschnitt 1.1")
      - content: Der eigentliche Textinhalt des Chunks
      - source_filename: Aus welcher Datei dieser Chunk stammt
      - metadata.parent_context: Der gesamte Eltern-Abschnitt
    """
    
    _print_feedback(f"Verarbeite '{source_filename}' (Max: {max_tokens_per_chunk} Tokens, Overlap: {chunk_overlap})...")

    if not markdown_text or not markdown_text.strip():
        return []

    # ── Stufe 1: Struktureller Split nach Markdown-Überschriften ──
    # MarkdownHeaderTextSplitter erkennt # bis #### und trennt dort
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    
    try:
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on, 
            strip_headers=False  # Header im Text behalten — wichtig für den Kontext!
        )
        header_splits = markdown_splitter.split_text(markdown_text)
        
    except Exception as e:
        _print_feedback(f"Fehler beim Markdown-Split: {e}. Nutze Fallback.", "ERROR")
        # Fallback: Gesamter Text als ein einziger Split (besser als gar nichts)
        from langchain_core.documents import Document
        header_splits = [Document(page_content=markdown_text, metadata={})]

    # ── Stufe 2: Rekursiver Split für zu lange Abschnitte ──
    # RecursiveCharacterTextSplitter teilt zuerst an Absätzen (\n\n),
    # dann an Zeilenumbrüchen (\n), dann an Leerzeichen, dann zeichenweise
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_tokens_per_chunk,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=count_tokens
    )

    final_chunks = []
    
    for split in header_splits:
        # Überschriften-Hierarchie aus den Metadaten auslesen
        header_meta = split.metadata
        
        # Überschriften-Pfad aufbauen (z.B. "Kapitel > Abschnitt > Detail")
        header_path_parts = []
        if "Header 1" in header_meta: header_path_parts.append(header_meta["Header 1"])
        if "Header 2" in header_meta: header_path_parts.append(header_meta["Header 2"])
        if "Header 3" in header_meta: header_path_parts.append(header_meta["Header 3"])
        if "Header 4" in header_meta: header_path_parts.append(header_meta["Header 4"])
        
        header_text = " > ".join(header_path_parts) if header_path_parts else ""
        
        # ── Parent-Context speichern ──
        # Der gesamte Inhalt dieses Abschnitts wird als "Eltern-Kontext" gespeichert.
        # Wenn das LLM später einen kleinen Chunk findet, erhält es trotzdem
        # den vollen Kontext des übergeordneten Abschnitts.
        parent_context = split.page_content
        
        # Abschnitt weiter aufteilen, falls er zu lang ist
        sub_splits = text_splitter.split_text(split.page_content)
        
        for sub_content in sub_splits:
            # Leere Chunks überspringen
            if not sub_content.strip():
                continue
                
            # Chunk als Dictionary zusammenbauen
            chunk_dict = {
                "header_text": header_text,
                "header_level": len(header_path_parts) if header_path_parts else 0,
                "content": sub_content,
                "source_filename": source_filename,
                "original_base_header": header_meta.get("Header 1", ""),
                "metadata": {
                    "parent_context": parent_context  # Gesamter Eltern-Abschnitt
                }
            }
            final_chunks.append(chunk_dict)

    _print_feedback(f"Abgeschlossen: {len(final_chunks)} Chunks generiert.")
    return final_chunks
