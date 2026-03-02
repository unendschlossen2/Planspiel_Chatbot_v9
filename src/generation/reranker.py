"""
reranker.py — KI-gestützte Neusortierung und Filterung der Suchergebnisse

Der Reranker ist die "Qualitätskontrolle" nach der Suche. Er bewertet jedes
Suchergebnis einzeln mit einem CrossEncoder-Modell und sortiert/filtert sie.

CrossEncoder vs. BiEncoder:
  - BiEncoder (Embedding-Modell): Bewertet Query und Dokument GETRENNT
    → Schnell, aber weniger genau
  - CrossEncoder (Reranker): Bewertet Query und Dokument ZUSAMMEN als Paar
    → Langsamer, aber deutlich genauer

Die Reranking-Pipeline hat 4 Stufen:
  1. Scoring:         CrossEncoder bewertet jedes (Query × Dokument)-Paar
  2. Normalisierung:  Min-Max-Skalierung auf 0.0 – 1.0
  3. Score-Threshold:  Dokumente unter dem Mindest-Score werden verworfen
  4. Gap-Detection:    Erkennt Score-Lücken und schneidet dort ab

Beispiel Gap-Detection:
  Scores: [0.95, 0.90, 0.88, 0.85, ▼ 0.30, 0.25, 0.15]
                                     ↑ Große Lücke hier!
  → Nur die Top 4 werden ans LLM übergeben
"""

from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
import numpy as np
import logging
import torch

logger = logging.getLogger(__name__)


def load_reranker_model(model_id: str, device: Optional[str] = None) -> Optional[CrossEncoder]:
    """
    Lädt ein CrossEncoder-Reranker-Modell von HuggingFace.
    
    Enthält einen Padding-Fix: Einige Modelle (z.B. Qwen3-basierte) liefern kein
    pad_token mit, was bei Batch-Verarbeitung zu Fehlern führt. Hier wird
    automatisch ein passendes Padding-Token gesetzt.
    """
    from core.model_manager import get_model_manager
    manager = get_model_manager()
    if hasattr(manager, 'reranker_model') and manager.reranker_model is not None:
        return manager.reranker_model

    logger.info(f"Lade Reranker-Modell '{model_id}'...")
    try:
        try:
            logger.debug("Versuche lokales Reranker-Modell zu laden (local_files_only=True)...")
            model = CrossEncoder(model_id, device=device, trust_remote_code=True, local_files_only=True)
            logger.info("Reranker-Modell erfolgreich (lokal) geladen.")
        except Exception as e:
            logger.info("Lokales Laden fehlgeschlagen. Lade online herunter (local_files_only=False)...")
            model = CrossEncoder(model_id, device=device, trust_remote_code=True, local_files_only=False)
            logger.info("Reranker-Modell erfolgreich heruntergeladen und geladen.")

        # ── Padding-Fix ──
        # Einige Modelle liefern kein pad_token mit, was bei Batches > 1 crasht
        tokenizer = model.tokenizer
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                # EOS-Token als Padding verwenden (sicherer Standard)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
                logger.debug(f"Padding fehlte -> Nutze EOS: '{tokenizer.pad_token}'")
            else:
                # Neues [PAD]-Token erstellen
                tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                model.model.resize_token_embeddings(len(tokenizer))
                logger.debug("Padding fehlte -> Neues [PAD] Token erstellt.")

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # pad_token_id in die Modell-Config synchronisieren
        # (Qwen3-Reranker hat tokenizer.pad_token, aber model.config.pad_token_id ist None)
        if getattr(model.model.config, 'pad_token_id', None) is None and tokenizer.pad_token_id is not None:
            model.model.config.pad_token_id = tokenizer.pad_token_id
            logger.debug(f"model.config.pad_token_id synced -> {tokenizer.pad_token_id}")

        logger.info(f"CrossEncoder '{model_id}' erfolgreich geladen.")
        manager.reranker_model = model
        return model

    except Exception as e:
        logger.error(f"Fehler beim Laden des Reranker-Modells '{model_id}': {e}")
        return None


def gap_based_rerank_and_filter(
        user_query: str,
        initial_retrieved_docs: List[Dict[str, Any]],
        reranker_model: CrossEncoder,
        min_absolute_rerank_score_threshold: float = 0.001,
        min_chunks_to_llm: int = 1,
        max_chunks_to_llm: int = 5,
        min_chunks_for_gap_detection: int = 4,
        gap_detection_factor: float = 0.2,
        small_epsilon: float = 1e-5
) -> List[Dict[str, Any]]:
    """
    Rerankt Dokumente via CrossEncoder und filtert per Gap-Detection.
    
    Die 4-Stufen-Pipeline:
      1. Scoring: CrossEncoder bewertet jedes Query-Dokument-Paar
      2. Normalisierung: Min-Max-Skalierung auf 0.0 – 1.0
      3. Score-Threshold: Mindest-Score anwenden
      4. Gap-Detection: Score-Lücken erkennen → dort abschneiden
    
    Rückgabe: Gefilterte und sortierte Liste der relevantesten Dokumente
    """
    num_initial = len(initial_retrieved_docs)
    logger.info(f"Starte Reranking für {num_initial} Dokumente.")

    if not initial_retrieved_docs:
        return []

    # Kein Reranker vorhanden → einfach die Top-N zurückgeben
    if not reranker_model:
        logger.warning("Kein Reranker-Modell bereitgestellt. Überspringe Reranking.")
        return initial_retrieved_docs[:min(num_initial, max_chunks_to_llm)]

    # ══════════════════════════════════════════════════════
    # Stufe 1: CrossEncoder-Scoring
    # ══════════════════════════════════════════════════════
    # WICHTIG: Für das Scoring verwenden wir den CHILD-Text (original_child_text),
    # nicht den Parent-Context. Der Parent ist oft zu breit (z.B. ganzes Kapitel).
    # Der Parent wird erst später ans LLM übergeben.
    
    doc_contents = []
    valid_docs_indices = []
    for i, doc in enumerate(initial_retrieved_docs):
        # Bevorzuge Child-Text für Scoring, Fallback auf Parent (document)
        scoring_text = doc.get("original_child_text") or doc.get("document", "")
        if isinstance(scoring_text, str) and scoring_text.strip():
            doc_contents.append(scoring_text)
            valid_docs_indices.append(i)
        else:
            logger.debug(f"Überspringe Dokument {i} (ID: {doc.get('id', 'N/A')}): Kein valider Inhalt.")

    if not doc_contents:
        logger.warning("Keine Dokumente mit validem Inhalt für Reranking.")
        return []

    # ══════════════════════════════════════════════════════
    # Stufe 2: Min-Max-Normalisierung
    # ══════════════════════════════════════════════════════
    # CrossEncoder gibt rohe Logits zurück (z.B. 3.2, -1.5, -3.1).
    # Min-Max-Normalisierung skaliert auf 0.0 – 1.0, damit die
    # relative Relevanz innerhalb des aktuellen Batches sichtbar wird.
    
    logger.info(f"Reranke {len(doc_contents)} Dokumente...")
    sentence_pairs = [[user_query, content] for content in doc_contents]

    try:
        # Wrap inference in autocast for massive hardware acceleration on GPUs
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        
        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=(device_type == "cuda")):
            raw_scores = reranker_model.predict(sentence_pairs, show_progress_bar=False)
            
        raw_scores = np.array(raw_scores, dtype=np.float64)
        
        # Sigmoid-Aktivierung: Wandelt rohe Logits (z.B. -10 bis +10) in absolute Wahrscheinlichkeiten (0.0 bis 1.0) um.
        # Dadurch wird der Threshold objektiv anwendbar, unabhängig davon, was das Maximum im aktuellen Batch ist.
        if len(raw_scores) > 0:
            scores = np.where(raw_scores >= 0, 
                              1.0 / (1.0 + np.exp(-raw_scores)), 
                              np.exp(raw_scores) / (1.0 + np.exp(raw_scores)))
        else:
             scores = np.array([])
    except Exception as e:
        logger.error(f"Reranking-Fehler: {e}")
        return initial_retrieved_docs[:min(num_initial, max_chunks_to_llm)]

    # Scores den Dokumenten zuweisen und nach Relevanz sortieren
    reranked_docs = []
    for i, score in enumerate(scores):
        doc_copy = initial_retrieved_docs[valid_docs_indices[i]].copy()
        doc_copy['rerank_score'] = float(score)
        reranked_docs.append(doc_copy)

    reranked_docs.sort(key=lambda x: x['rerank_score'], reverse=True)

    top_scores = ", ".join(f"{d['rerank_score']:.4f}" for d in reranked_docs[:10])
    logger.info(f"Top Scores: [{top_scores}]")

    # ══════════════════════════════════════════════════════
    # Stufe 3: Absoluter Score-Threshold
    # ══════════════════════════════════════════════════════
    # Alle Dokumente unter dem Mindest-Score werden verworfen.
    # Falls KEIN Dokument den Threshold erreicht, werden trotzdem
    # die besten min_chunks_to_llm Dokumente ans LLM geschickt (Fallback).
    
    relevant_docs = [d for d in reranked_docs if d['rerank_score'] >= min_absolute_rerank_score_threshold]
    num_relevant = len(relevant_docs)
    logger.info(f"{num_relevant}/{len(reranked_docs)} Docs >= Threshold {min_absolute_rerank_score_threshold:.4f}")

    if num_relevant == 0:
        # Kein Dokument erreichte den Threshold → Fallback auf die besten N
        if min_chunks_to_llm > 0 and reranked_docs:
            fallback_cnt = min(min_chunks_to_llm, len(reranked_docs))
            logger.warning(f"Kein Doc erreichte Threshold. Fallback: Top {fallback_cnt}.")
            return reranked_docs[:fallback_cnt]
        return []

    # Zu wenige Dokumente → alle zurückgeben (kein Gap-Check nötig)
    if num_relevant <= min_chunks_to_llm:
        logger.info(f"Relevante Docs ({num_relevant}) <= Min ({min_chunks_to_llm}). Alle zurückgeben.")
        return relevant_docs

    # Nicht genug Dokumente für Gap-Detection → Top-N zurückgeben
    if num_relevant < min_chunks_for_gap_detection:
        count = min(num_relevant, max_chunks_to_llm)
        logger.info(f"Zu wenige Docs für Gap-Analyse ({num_relevant}). Gebe {count} zurück.")
        return relevant_docs[:count]

    # ══════════════════════════════════════════════════════
    # Stufe 4: Gap-Detection
    # ══════════════════════════════════════════════════════
    # Sucht nach signifikanten Score-Lücken in der sortierten Liste.
    # Beispiel: [0.95, 0.90, 0.88, ▼ 0.30] → Große Lücke bei 0.88→0.30
    # → Nur die ersten 3 werden ans LLM übergeben.
    
    scores_arr = np.array([d['rerank_score'] for d in relevant_docs])

    if len(scores_arr) < 2:
        return relevant_docs[:min(len(scores_arr), max_chunks_to_llm)]

    # Deltas berechnen: Positive Werte = Abfall von Score[i] zu Score[i+1]
    deltas = np.diff(scores_arr) * -1

    if len(deltas) == 0:
        return relevant_docs[:min(num_relevant, max_chunks_to_llm)]

    median_delta = np.median(deltas)
    logger.info(f"Gap Detection: Median Delta = {median_delta:.4f}")

    # Gap-Threshold: Der größere Wert von absolutem Faktor und 3× Median
    # Selbst bei sehr kleinem oder null Median (z.B. [0.99, 0.99, 0.99, 0.2])
    # greift der gap_detection_factor als absoluter Mindest-Abfall.

    # Gap-Threshold: Der größere Wert von absolutem Faktor und 3× Median
    gap_threshold = max(gap_detection_factor, median_delta * 3.0)
    logger.info(f"Gap Detection Threshold: {gap_threshold:.4f} (Factor={gap_detection_factor})")

    # Erste signifikante Lücke finden
    cutoff_idx = num_relevant  # Standard: Alle nehmen
    for i, delta in enumerate(deltas):
        if delta > gap_threshold:
            cutoff_idx = i + 1
            logger.info(f"Gap nach Chunk {cutoff_idx} erkannt (Delta {delta:.4f} > {gap_threshold:.4f}).")
            break

    if cutoff_idx == num_relevant:
        logger.info("Keine signifikante Gap oberhalb des Thresholds erkannt.")

    # Ergebnis auf [min_chunks, max_chunks] begrenzen
    final_count = max(min_chunks_to_llm, cutoff_idx)
    final_count = min(final_count, max_chunks_to_llm, num_relevant)

    logger.info(f"Wähle Top {final_count} Dokumente.")
    return relevant_docs[:final_count]
