"""
entity_extractor.py — Schlüsselbegriffe aus Text extrahieren

Dieses Modul extrahiert wichtige Begriffe (Entitäten) aus Textabschnitten
mithilfe von regulären Ausdrücken (Regex). Es erkennt:
  - Eigennamen und Fachbegriffe (groß geschriebene Wörter)
  - Zusammengesetzte Begriffe wie "Corporate Identity" oder "TOPSIM"
  - Akronyme wie "BWL" oder "ROI"

Die extrahierten Entitäten werden für das Entity-Boosting in der
Hybrid-Suche verwendet: Wenn ein Chunk bestimmte Schlüsselbegriffe enthält,
kann er bei der Suche bevorzugt werden.

Hinweis: Diese Regex-basierte Methode ist ein schneller Ersatz für eine
langsamere LLM-basierte Extraktion und funktioniert gut für deutsche Texte,
da im Deutschen Substantive großgeschrieben werden.
"""

from typing import List
import re
import logging

logger = logging.getLogger(__name__)


def extract_entities(text: str) -> List[str]:
    """
    Extrahiert Schlüsselbegriffe aus einem Text mittels Regex.
    
    Ablauf:
      1. Alle Wörter/Phrasen finden, die mit Großbuchstaben beginnen
      2. Zu kurze Wörter filtern (≤ 2 Zeichen)
      3. Deutsche Stopwörter entfernen (Der, Die, Das, etc.)
      4. Duplikate entfernen
    
    Beispiel:
        Eingabe: "Der Deckungsbeitrag ist eine wichtige Kennzahl in der BWL."
        Ausgabe: ["Deckungsbeitrag", "Kennzahl", "BWL"]
    """
    if not text:
        return []

    try:
        # ── Regex-Muster für großgeschriebene Wörter ──
        # [A-ZÄÖÜ]  → Muss mit Großbuchstaben beginnen (inkl. deutsche Umlaute)
        # [\w]*      → Beliebig viele Buchstaben/Zahlen danach
        # (?:\s+[A-ZÄÖÜ][\w]*)* → Optional gefolgt von weiteren großgeschriebenen Wörtern
        #                          (für zusammengesetzte Begriffe wie "Corporate Identity")
        pattern = r'\b[A-ZÄÖÜ][\w]*(?:\s+[A-ZÄÖÜ][\w]*)*\b'
        
        matches = re.findall(pattern, text)
        
        # ── Filterung ──
        # Deutsche Stopwörter, die zwar großgeschrieben sind, aber keine Fachbegriffe
        stopwords = {
            "Der", "Die", "Das", "Und", "In", "Im", "Auf", "Mit", "Für", "Von", "Zu", "Bei", 
            "Ein", "Eine", "Dies", "Diese", "Dieser", "Wir", "Sie", "Es", "Ist", "Sind", 
            "Als", "Wie", "Dass", "Wenn", "Dann", "Hier", "Dort"
        }
        
        # Duplikate entfernen und filtern
        unique_entities = set()
        for m in matches:
            clean_m = m.strip()
            # Nur Begriffe mit mehr als 2 Zeichen behalten, Stopwörter ausschließen
            if len(clean_m) > 2 and clean_m not in stopwords:
                 unique_entities.add(clean_m)
                 
        return list(unique_entities)

    except Exception as e:
        logger.error(f"Fehler bei der Entity-Extraktion: {e}")
        return []
