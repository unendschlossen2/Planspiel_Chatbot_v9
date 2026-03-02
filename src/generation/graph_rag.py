"""
graph_rag.py — GraphRAG Light: Glossar-Definitionen in den LLM-Kontext einschleusen

Dieses Modul implementiert eine vereinfachte Version von GraphRAG:
Statt eines vollständigen Wissensgraphen wird ein Glossar (JSON-Datei) verwendet,
um relevante Definitionen automatisch zum LLM-Kontext hinzuzufügen.

Ablauf:
  1. Glossar einmalig von der Festplatte laden (gecacht)
  2. Benutzerfrage und Kontext nach Glossar-Begriffen durchsuchen
  3. Gefundene Definitionen als "GLOSSARY CONTEXT"-Block formatieren
  4. Dieser Block wird dem LLM zusammen mit der Frage übergeben

Besonderheit: Flexible deutsche Grammatik-Erkennung
  Ein Regex-System entfernt typische deutsche Endungen (er, en, es, em, e, s)
  und erlaubt beliebige neue Endungen. So wird z.B.:
    "Deckungsbeitragsrechnung" auch gefunden, wenn im Glossar
    "Deckungsbeitrag" steht.
"""

import json
import os
import re
import logging
from typing import Dict, List, Any, Tuple

from utils.settings import settings
from utils.file_loader import get_absolute_path

logger = logging.getLogger(__name__)

# ── Modul-Level Cache ──
# Das Glossar wird nur einmal von der Festplatte geladen. Danach werden
# alle Anfragen aus dem Speicher bedient (deutlich schneller).
_glossary_cache: List[Dict[str, Any]] = None


def load_glossary() -> List[Dict[str, Any]]:
    """
    Lädt das Glossar aus der JSON-Datei (gecacht nach erstem Aufruf).
    
    Unterstützt zwei Formate:
      - Neues Format (Liste): [{"alias": ["Begriff", "Synonym"], "definition": "..."}, ...]
      - Legacy-Format (Dict): {"Begriff": {"definition": "...", "aliases": [...]}}
    """
    global _glossary_cache
    if _glossary_cache is not None:
        return _glossary_cache

    glossary_path = get_absolute_path(settings.prompts.glossary_path)
    
    if not glossary_path.exists():
        raise FileNotFoundError(f"Glossar-Datei nicht gefunden: {glossary_path}")
    
    try:
        with open(glossary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
            # Neues Listen-Format → direkt verwenden
            if isinstance(data, list):
                _glossary_cache = data
            elif isinstance(data, dict):
                new_list = []
                for term, entry in data.items():
                    if isinstance(entry, dict):
                        new_list.append({
                            "alias": [term] + entry.get("aliases", []),
                            "definition": entry.get("definition", "")
                        })
                    else:
                        new_list.append({
                            "alias": [term],
                            "definition": entry
                        })
                _glossary_cache = new_list
            else:
                _glossary_cache = []

            # PRECOMPILE REGEXES
            for entry in _glossary_cache:
                entry["compiled_patterns"] = {
                    search_term: _build_german_flex_pattern(search_term) 
                    for search_term in entry.get("alias", [])
                }
            
            return _glossary_cache
    except Exception as e:
        logger.error(f"Fehler beim Laden des Glossars aus {glossary_path}: {e}")
        raise e


def _build_german_flex_pattern(term: str) -> re.Pattern:
    r"""
    Baut einen flexiblen Regex, der deutsche Deklinationen und Pluralformen erkennt.
    
    Beispiel:
      "Kurzfristiger Kredit" → Regex: \bkurzfristig\w*\s+kredit\w*
      
      Dieser Regex matcht dann auch:
      - "kurzfristigen Krediten"
      - "kurzfristiges Kreditgeschäft"
      - "Kurzfristiger Kredit" (Originalform)
    
    Funktionsweise:
      - Bei Wörtern > 4 Zeichen: Deutsche Suffixe entfernen (er, en, es, em, e, s)
        und \w* anhängen (erlaubt beliebige neue Endungen)
      - Bei kurzen Wörtern (≤ 4 Zeichen): Nur optionale Endungen erlauben
        (vermeidet Fehler bei Abkürzungen wie "CI" oder "BWL")
    """
    words = term.split()
    flex_words = []
    
    for w in words:
        if len(w) > 4:
            # Typische deutsche Suffixe am Wortende entfernen
            base = re.sub(r'(er|en|es|em|e|s)$', '', w.lower())
            # \w* erlaubt beliebige neue Endungen
            flex_words.append(base + r'\w*')
        else:
            # Bei kurzen Wörtern: exakter Match + optionale Endungen
            flex_words.append(re.escape(w.lower()) + r'\w*')
            
    # Wörter mit beliebig vielen Leerzeichen verknüpfen
    pattern_str = r'\b' + r'\s+'.join(flex_words)
    
    # Groß-/Kleinschreibung ignorieren
    return re.compile(pattern_str, re.IGNORECASE)




def inject_graph_context(query: str, retrieved_text: str) -> Tuple[List[str], bool]:
    """
    Sucht nach Glossar-Begriffen in der Benutzerfrage und im Kontext,
    und gibt eine Liste der gefundenen Definitionen zurück.
    
    Ablauf:
      1. Glossar laden (aus Cache)
      2. Benutzerfrage nach Begriffen durchsuchen (alle Treffer nehmen)
      3. Kontext-Text durchsuchen (maximal 3 zusätzliche Begriffe)
    
    Rückgabe: (Liste von Definitionen-Strings, True wenn Begriffe gefunden wurden)
    """
    glossary = load_glossary()
    if not glossary:
        return [], False

    found_definitions = []
    seen_definitions = set()  # Verhindert Duplikate
    
    # ── Schritt 1: Begriffe in der Benutzerfrage suchen ──
    # (Höchste Priorität — alle Treffer werden aufgenommen)
    for entry in glossary:
        aliases = entry.get("alias", [])
        definition = entry.get("definition", "")
        
        if not aliases or not definition:
            continue
            
        primary_term = aliases[0]  # Hauptbegriff (z.B. "Deckungsbeitrag")
        
        # Alle Aliase durchprobieren (z.B. "Deckungsbeitrag", "DB", "DB I")
        for search_term in aliases:
            pattern = entry.get("compiled_patterns", {}).get(search_term)
            if pattern and pattern.search(query):
                if definition not in seen_definitions:
                    # Wenn über einen Alias gefunden → beide Begriffe anzeigen
                    if primary_term.lower() == search_term.lower():
                        found_definitions.append(f"**{primary_term}**: {definition}")
                    else:
                        found_definitions.append(f"**{primary_term}** (oder *{search_term}*): {definition}")
                    seen_definitions.add(definition)
                break  # Ein Treffer pro Glossar-Eintrag reicht
            
    # ── Schritt 2: Begriffe im Kontext-Text suchen ──
    # (Nur bis zu 3 zusätzliche Definitionen, um den Kontext nicht zu überladen)
    count = 0
    for entry in glossary:
        if count >= 3: break
        
        aliases = entry.get("alias", [])
        definition = entry.get("definition", "")
        
        if not aliases or not definition:
            continue
        
        # Bereits gefundenene Begriffe überspringen
        if definition in seen_definitions:
            continue
            
        primary_term = aliases[0]
        
        for search_term in aliases:
            pattern = entry.get("compiled_patterns", {}).get(search_term)
            if pattern and pattern.search(retrieved_text):
                if definition not in seen_definitions:
                    if primary_term.lower() == search_term.lower():
                        found_definitions.append(f"**{primary_term}**: {definition}")
                    else:
                        found_definitions.append(f"**{primary_term}** (oder *{search_term}*): {definition}")
                    seen_definitions.add(definition)
                    count += 1
                break
             
    return found_definitions, bool(found_definitions)

