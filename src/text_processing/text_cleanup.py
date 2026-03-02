"""
text_cleanup.py — Markdown-Text bereinigen

Dieses Modul normalisiert den Rohtext, bevor er in Chunks aufgeteilt wird.
Aktuell gibt es eine einzige Bereinigungsfunktion:
  - Mehrfache Leerzeilen werden auf eine einzelne reduziert
  - Leerzeichen am Anfang und Ende werden entfernt

Das verhindert, dass leere Absätze als eigene Chunks interpretiert werden
und verschwendeten Platz in der Datenbank belegen.
"""

import re
from typing import Union

# Regex vorkompilieren für bessere Leistung bei wiederholtem Aufruf
# Findet alle Stellen mit 2 oder mehr aufeinanderfolgenden Zeilenumbrüchen
MULTIPLE_NEWLINES_REGEX = re.compile(r'\n{2,}')


def normalize_markdown_whitespace(text: Union[str, None]) -> str:
    """
    Bereinigt überflüssige Leerzeilen aus Markdown-Text.
    
    Beispiel:
        Eingabe:  "Absatz 1\\n\\n\\n\\n\\nAbsatz 2"
        Ausgabe:  "Absatz 1\\nAbsatz 2"
    
    Falls kein String übergeben wird (z.B. None), wird ein leerer String zurückgegeben.
    """
    # Sicherheitscheck: Falls kein gültiger Text übergeben wird
    if not isinstance(text, str):
        return ""

    # Leerzeichen am Anfang und Ende entfernen
    processed_text = text.strip()
    
    # Mehrfache Leerzeilen auf eine einzelne reduzieren
    processed_text = MULTIPLE_NEWLINES_REGEX.sub('\n', processed_text)

    return processed_text