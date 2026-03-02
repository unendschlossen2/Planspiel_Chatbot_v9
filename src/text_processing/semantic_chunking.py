"""
semantic_chunking.py — Experimentelles Semantisches Chunking

Dieses Modul implementiert SOTA RAG Practice 4.2 (Semantic Chunking).
Statt Texte stumpf an Überschriften oder nach Token-Limits (RecursiveChunker) zu zerschneiden,
nutzt diese Methode das Embedding-Modell selbst, um thematische Brüche ("Shifts in meaning")
im Text zu erkennen.

Ablauf:
1. Text in einzelne Sätze splitten (via Regex).
2. Sätze über das Embedding-Modell in Vektoren umwandeln.
3. Cosine-Similarity zwischen aufeinanderfolgenden Sätzen berechnen.
4. An Stellen mit stark abfallender Ähnlichkeit (unter einem Threshold) neue Chunks beginnen.
"""

import re
import numpy as np
import logging
from typing import List, Dict, Any

from text_processing.embedding_generator import embed_chunks

logger = logging.getLogger(__name__)


def split_into_sentences(text: str) -> List[str]:
    """
    Teilt einen Text in einzelne Sätze auf. 
    Verwendet einen regulären Ausdruck, der typische Satzendemarkierungen (.!?) erkennt 
    und auf Großbuchstaben am Anfang des Folgesatzes achtet.
    """
    # Regex-Erklärung:
    # (?<=[.!?])    : Lookbehind für Satzabschlusszeichen
    # \s+           : Ein oder mehrere Leerzeichen/Zeilenumbrüche
    # (?=[A-ZÄÖÜ])  : Lookahead für einen Großbuchstaben (Beginn des neuen Satzes)
    #
    # Fallback für Aufzählungen oder Markdown-Eigenschaften
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ_*\-#>])', text)
    
    # Bereinigen und leere Sätze entfernen
    cleaned_sentences = [s.strip() for s in sentences if s.strip()]
    return cleaned_sentences


def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Berechnet die Kosinus-Ähnlichkeit zwischen zwei Vektoren."""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
         return 0.0
         
    return dot_product / (norm_vec1 * norm_vec2)


from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document

def semantic_chunking(
    markdown_text: str,
    source_filename: str,
    embedding_model: Any,
    device: str,
    similarity_threshold: float = 0.5,
    min_sentences_per_chunk: int = 1,
    max_sentences_per_chunk: int = 15
) -> List[Dict[str, Any]]:
    """
    Zerteilt einen Markdown-Text in Chunks basierend auf semantischer Ähnlichkeit.
    
    Neu in v9: Nutzt MarkdownHeaderTextSplitter für übergeordneten parent_context!
    """
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )
    
    try:
        header_splits = markdown_splitter.split_text(markdown_text)
        if not header_splits:
            header_splits = [Document(page_content=markdown_text, metadata={})]
    except Exception as e:
        logger.warning(f"Fehler beim MarkdownSplitter für {source_filename}: {e}")
        header_splits = [Document(page_content=markdown_text, metadata={})]

    total_chunks = []

    for split in header_splits:
        header_meta = split.metadata
        header_path_parts = []
        if "Header 1" in header_meta: header_path_parts.append(header_meta["Header 1"])
        if "Header 2" in header_meta: header_path_parts.append(header_meta["Header 2"])
        if "Header 3" in header_meta: header_path_parts.append(header_meta["Header 3"])
        if "Header 4" in header_meta: header_path_parts.append(header_meta["Header 4"])
        header_text = " > ".join(header_path_parts) if header_path_parts else "Allgemein"
        parent_context = split.page_content
        
        # Limit the parent context size to prevent LLM context bloat
        if len(parent_context) > 2000:
            parent_context = parent_context[:2000] + "... [TRUNCATED]"

        sentences = split_into_sentences(split.page_content)
        if not sentences:
            continue

        sentence_dicts = [{"content": s, "source_filename": source_filename} for s in sentences]
        
        try:
            embeddings_data = embed_chunks(
                chunks_data=sentence_dicts,
                model_id="internal_semantic_chunker",
                device=device,
                preloaded_model=embedding_model,
                normalize_embeddings=True
            )
        except Exception as e:
            logger.error(f"Fehler bei Sentence-Embeddings: {e}")
            continue

        current_chunk_sentences = []
        
        for i in range(len(embeddings_data)):
            s = sentences[i]
            current_chunk_sentences.append(s)
            
            if i == len(embeddings_data) - 1:
                break
                
            current_vec = np.array(embeddings_data[i]["embedding"])
            next_vec = np.array(embeddings_data[i+1]["embedding"])
            
            sim = compute_cosine_similarity(current_vec, next_vec)
            
            num_sentences = len(current_chunk_sentences)
            cut_here = False
            
            if num_sentences >= max_sentences_per_chunk:
                cut_here = True
            elif num_sentences >= min_sentences_per_chunk and sim < similarity_threshold:
                cut_here = True
                
            if cut_here:
                chunk_content = " ".join(current_chunk_sentences)
                chunk_dict = {
                    "content": chunk_content,
                    "source_filename": source_filename,
                    "header_text": header_text, 
                    "header_level": len(header_path_parts) if header_path_parts else 1,
                    "original_base_header": header_meta.get("Header 1", "Allgemein"),
                    "metadata": {
                        "parent_context": parent_context
                    }
                }
                total_chunks.append(chunk_dict)
                current_chunk_sentences = []
                
        if current_chunk_sentences:
             chunk_content = " ".join(current_chunk_sentences)
             chunk_dict = {
                 "content": chunk_content,
                 "source_filename": source_filename,
                 "header_text": header_text, 
                 "header_level": len(header_path_parts) if header_path_parts else 1,
                 "original_base_header": header_meta.get("Header 1", "Allgemein"),
                 "metadata": {
                     "parent_context": parent_context
                 }
             }
             total_chunks.append(chunk_dict)

    logger.info(f"[{source_filename}] Semantisches Chunking: {len(total_chunks)} Chunks generiert.")
    return total_chunks
