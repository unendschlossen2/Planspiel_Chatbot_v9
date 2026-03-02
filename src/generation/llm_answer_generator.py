"""
llm_answer_generator.py — Antwortgenerierung durch das Sprachmodell (LLM)

Dies ist die letzte Stufe der RAG-Pipeline: Hier wird die eigentliche Antwort
generiert. Das LLM erhält:
  - Den System-Prompt (Verhaltensregeln und Formatierungsanweisungen)
  - Die gefundenen Kontext-Chunks (mit Quellenangaben)
  - Die Benutzerfrage

Das LLM antwortet im Streaming-Modus: Die Antwort wird Token für Token
generiert und sofort an die Oberfläche geschickt (sichtbar als blinkender Cursor).

Zusätzlich wird eine Citation-Map erstellt, die jeder Quelle eine ID zuordnet.
So kann das LLM in seiner Antwort auf "[Source ID: 1]" verweisen.
"""

import re
from typing import List, Dict, Any, Optional, Generator, Tuple
from core.model_manager import get_model_manager
from utils.settings import settings
from utils.file_loader import load_text_file, get_absolute_path
import logging
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

from utils.token_counter import count_tokens

# Regex zum Entfernen des Quellen-Footers aus Assistenten-Nachrichten
_SOURCE_FOOTER_RE = re.compile(r"\n---\n\*\*Quellen\*\*.*", re.DOTALL)


def format_retrieved_context(retrieved_chunks: List[Dict[str, Any]]) -> Tuple[str, Dict[int, Dict[str, str]]]:
    """
    Formatiert die gefundenen Chunks als strukturierten Kontext-String für das LLM.
    
    Jeder Chunk wird so formatiert:
      [Source ID: 1]
        Quelldatei: Handbuch.md
        Spezifische Überschrift: Kapitel > Abschnitt
        Inhalt: Der eigentliche Text...
      ---
    
    Rückgabe:
      - context_str:  Der formatierte Kontext-String
      - citation_map: Dictionary {1: {"filename": "...", "header": "..."}, 2: ...}
                      (wird für die Quellenangabe unter der Antwort verwendet)
    """
    if not retrieved_chunks:
        return "Kein relevanter Kontext wurde aus dem Handbuch abgerufen.", {}

    grouped_chunks = {}
    
    for chunk in retrieved_chunks:
        metadata = chunk.get('metadata', {})
        document_content = chunk.get('document', "N/A")

        source_filename = metadata.get('source_filename', 'Unbekannte Quelle')
        header_text = metadata.get('header_text', 'N/A')
        
        # Eindeutige Signatur aus Dateiname und Überschrift 
        signature = (source_filename, header_text)
        
        if signature not in grouped_chunks:
            grouped_chunks[signature] = []
        # Vermeiden von expliziten Duplikaten durch Deduplizierungs-Fehler etc.
        if document_content not in grouped_chunks[signature]:
             grouped_chunks[signature].append(document_content)

    context_str = ""
    citation_map = {}
    current_source_id = 1

    for (source_filename, header_text), contents in grouped_chunks.items():
        source_id = current_source_id
        current_source_id += 1
        
        # Citation-Map befüllen (für die Quellenangabe in der UI)
        citation_map[source_id] = {
            "filename": source_filename,
            "header": header_text.split(" > ", 1)[1] if " > " in header_text else header_text
        }
        
        # Chunks mit gleichem Header einfach aneinander hängen
        merged_content = "\n\n[...] ".join(contents)
        
        context_str += f"[Source ID: {source_id}]\n"
        context_str += f"  Quelldatei: {source_filename}\n"
        context_str += f"  Spezifische Überschrift: {header_text}\n"
        context_str += f"  Inhalt: {merged_content}\n---\n"

    return context_str, citation_map


def generate_llm_answer(
        user_query: str,
        retrieved_chunks: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]] = None
) -> Tuple[Generator[str, None, None], Dict[int, Dict[str, str]]]:
    """
    Generiert eine LLM-Antwort basierend auf der Benutzerfrage und den
    gefundenen Kontext-Chunks.
    
    Ablauf:
      1. Kontext-Chunks als strukturierten String formatieren
      2. System-Prompt aus Datei laden (Verhaltensregeln für das LLM)
      3. Chat-Historie formatieren (für Kontext-Awareness)
      4. Nachricht an Ollama senden (Streaming-Modus)
      5. Generator zurückgeben, der Token für Token liefert
    
    Rückgabe:
      - content_generator: Generator der Textfragmente liefert (für Streaming)
      - citation_map: Quellenverzeichnis für die UI
    """
    # Kontext formatieren und Citation-Map erstellen
    formatted_context, citation_map = format_retrieved_context(retrieved_chunks)

    # Benutzernachricht zusammenbauen: Kontext + Frage
    user_content = f"Kontext-Schnipsel:\n{formatted_context}\n\nBenutzerfrage:\n{user_query}"

    # System-Prompt aus Datei laden (enthält Verhaltensregeln und Formatierungsanweisungen)
    system_instruction = load_text_file(
        settings.prompts.system_prompt_path
    )

    try:
        # Ollama-Client über den ModelManager holen
        llm_client = get_model_manager().load_llm(settings.models.server_url)
        
        if not llm_client:
            raise Exception("Kritischer Fehler: Ollama Client konnte nicht initialisiert werden.")

        logger.info(f"Sende Anfrage an Ollama Modell '{settings.models.llm_model_name}'...")
        
        messages = [{"role": "system", "content": system_instruction}]
        
        # --- Context Token Math ---
        # wir wissen, dass das modell ein Limit hat. Für LLaMA3 ist das oft 8k.
        # Aber Ollama hat standardmäßig oft num_ctx=2048 (oder was auch immer in settings steht).
        # Wir gehen von einem sehr sicheren Budget aus:
        MAX_SAFE_CONTEXT = settings.pipeline.max_context_window
        
        system_tokens = count_tokens(system_instruction)
        query_tokens = count_tokens(user_content)
        # Der Platz, der für die Historie noch uebig bleibt:
        budget_for_history = MAX_SAFE_CONTEXT - system_tokens - query_tokens - settings.pipeline.max_tokens - 100
        
        logger.debug(f"Tokens | System: {system_tokens}, Query+Chunks: {query_tokens}, Budget left for History: {budget_for_history}")

        # Historie einfügen, sofern Platz ist 
        if chat_history and len(chat_history) > 0 and budget_for_history > 0:
             # Filtere die aktuelle Benutzerfrage heraus
             filtered_history = [msg for msg in chat_history if msg.get("content") != user_query]
             
             history_to_append = []
             tokens_used = 0
             
             # Gehe RÜCKWÄRTS durch die Historie (neueste zuerst einfügen)
             for msg in reversed(filtered_history):
                 if not msg.get("content") or msg.get("role") not in ["user", "assistant"]:
                     continue
                 
                 clean_content = msg["content"]
                 if msg["role"] == "assistant":
                     # Quellen-Footer aus der vorherigen Assistenten-Antwort entfernen
                     clean_content = _SOURCE_FOOTER_RE.sub("", clean_content).strip()
                 
                 msg_tokens = count_tokens(clean_content)
                 if tokens_used + msg_tokens <= budget_for_history:
                     # Vorne anfügen, damit beim LLM die chro. Reihenfolge passt (Alt -> Neu -> Vorliegend)
                     history_to_append.insert(0, {"role": msg["role"], "content": clean_content})
                     tokens_used += msg_tokens
                 else:
                     logger.info(f"Token-Limit erreicht. Ältere Konversationen ({len(filtered_history)-len(history_to_append)}) abgeschnitten.")
                     break
                     
             if history_to_append:
                 messages.extend(history_to_append)

        messages.append({"role": "user", "content": user_content})

        # Ollama Chat API im Streaming-Modus aufrufen
        stream_response = llm_client.chat(
            model=settings.models.llm_model_name,
            messages=messages,
            options={
                'temperature': settings.pipeline.temperature,
                'num_predict': settings.pipeline.max_tokens,  # Maximale Antwortlänge
            },
            stream=True  # Streaming aktivieren → Antwort wird Token für Token geliefert
        )

        import time
        start_time = time.time()

        def content_generator():
            """Generator der Token für Token aus der Ollama-Antwort liefert und die Zeit misst."""
            for chunk in stream_response:
                # Ollama-Chunk-Struktur: {'message': {'role': 'assistant', 'content': 'Token...'}}
                if 'message' in chunk and 'content' in chunk['message']:
                     yield chunk['message']['content']
            
            # Wenn der Stream fertig ist, berechne die Dauer
            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"Gesamte Generierungszeit (Total Generation Time): {duration:.2f} Sekunden.")
        
        return content_generator(), citation_map

    except Exception as e:
        error_message = f"Fehler bei der Interaktion mit dem Ollama Modell: {e}"
        logger.error(error_message)
        # Bei Fehler: Fehlermeldung als "Antwort" zurückgeben
        def error_generator():
            yield error_message
        return error_generator(), {}