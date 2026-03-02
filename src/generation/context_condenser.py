"""
context_condenser.py — Folge-Fragen in eigenständige Fragen umschreiben

Problem ohne Condenser:
  Benutzer: "Was ist der Deckungsbeitrag?"  → Suche funktioniert ✅
  Benutzer: "Und wie berechnet man ihn?"    → Suche findet nichts ❌
  (Weil "ihn" ohne Kontext keinen Sinn ergibt)

Lösung mit Condenser:
  "Und wie berechnet man ihn?" wird umformuliert zu:
  "Wie berechnet man den Deckungsbeitrag?" → Suche funktioniert ✅

Der Condenser nutzt das LLM, um Folge-Fragen mithilfe des Chat-Verlaufs
in eigenständige, suchbare Fragen umzuschreiben.
"""

import re
import logging
from typing import List, Dict

from core.model_manager import get_model_manager
from utils.settings import settings
from utils.file_loader import load_text_file

logger = logging.getLogger(__name__)

# Maximale Anzahl an Nachrichten für den Condenser (3 Frage-Antwort-Paare = 6 Nachrichten)
MAX_HISTORY_MESSAGES = 6

# Regex zum Entfernen des Quellen-Footers aus Assistenten-Nachrichten
# (Die Quellen sind für die Umformulierung irrelevant)
_SOURCE_FOOTER_RE = re.compile(r"\n---\n\*\*Quellen\*\*.*", re.DOTALL)


def _clean_assistant_message(content: str) -> str:
    """Entfernt den Quellen-Footer aus einer Assistenten-Nachricht."""
    return _SOURCE_FOOTER_RE.sub("", content).strip()


def _format_history(chat_history: List[Dict[str, str]]) -> str:
    """
    Formatiert die letzten Nachrichten als lesbaren Chat-Verlauf für das LLM.
    
    - Die aktuelle Benutzerfrage wird NICHT einbezogen (wird separat übergeben)
    - Assistenten-Nachrichten werden auf 300 Zeichen gekürzt
    - Der Quellen-Footer wird entfernt
    """
    # Letzte N Nachrichten nehmen, aber ohne die aktuelle Benutzerfrage
    recent = chat_history[-(MAX_HISTORY_MESSAGES + 1):-1]

    lines = []
    for msg in recent:
        role = "Benutzer" if msg["role"] == "user" else "Assistent"
        content = msg["content"]
        
        # Assistenten-Nachrichten bereinigen und kürzen
        if msg["role"] == "assistant":
            content = _clean_assistant_message(content)
            if len(content) > 300:
                content = content[:300] + "…"
        
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def condense_query(user_query: str, chat_history: List[Dict[str, str]]) -> str:
    """
    Schreibt eine Folge-Frage mithilfe des Chat-Verlaufs in eine
    eigenständige, suchbare Frage um.
    
    Ablauf:
      1. Chat-Verlauf formatieren (letzte 6 Nachrichten)
      2. Prompt-Template laden (aus condenser_prompt.txt)
      3. LLM aufrufen mit Temperatur 0.0 (deterministisch)
      4. Umformulierte Frage zurückgeben
    
    Bei Fehler oder zu kurzem Verlauf wird die Original-Frage zurückgegeben.
    """
    # Kein Verlauf vorhanden → nichts umzuschreiben
    if len(chat_history) <= 1:
        return user_query

    try:
        # Prompt-Template aus Datei laden
        prompt_template = load_text_file(
            settings.prompts.condenser_prompt_path
        )

        # Chat-Verlauf formatieren
        formatted_history = _format_history(chat_history)

        # Platzhalter im Template ersetzen
        prompt = prompt_template.format(
            chat_history=formatted_history,
            follow_up_question=user_query,
        )

        # LLM aufrufen (nicht-streaming, da wir die komplette Antwort brauchen)
        llm_client = get_model_manager().load_llm(settings.models.server_url)
        if not llm_client:
            logger.warning("Condenser: Kein LLM-Client verfügbar, überspringe.")
            return user_query

        response = llm_client.chat(
            model=settings.models.llm_model_name,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.0,   # Deterministisch — wir wollen eine präzise Umformulierung
                "num_predict": 128,   # Kurze Ausgabe reicht (nur die umformulierte Frage)
            },
            stream=False,
        )

        rewritten = response["message"]["content"].strip()

        # Sicherheitsprüfung: Leere oder identische Antwort → Original zurückgeben
        if not rewritten or rewritten == user_query:
            return user_query

        return rewritten

    except Exception as e:
        # Bei jedem Fehler: Original-Frage verwenden (fail-safe)
        logger.error(f"Condenser-Fehler: {e}")
        return user_query
