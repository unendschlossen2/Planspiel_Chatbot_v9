"""
chat_manager.py — Gespeicherte Chat-Verläufe verwalten

Dieses Modul speichert und lädt Chatverläufe als JSON-Dateien im Ordner saved_chats/.
Es ermöglicht dem Benutzer:
  - Chats speichern (manuell oder per Auto-Save)
  - Gespeicherte Chats wieder laden
  - Einzelne oder alle Chats löschen
  - Alle verfügbaren Chats auflisten (neueste zuerst)

Dateiformat: {timestamp}_{name}.json
  Inhalt: {"name": "...", "created_at": "...", "messages": [{role, content}, ...]}
"""

import os
import json
import datetime
import re
import shutil
from typing import List, Dict, Optional
import logging
from utils.settings import settings
from utils.file_loader import get_absolute_path

logger = logging.getLogger(__name__)


def get_chat_dir() -> str:
    """Gibt den Pfad zum Chat-Verzeichnis zurück und erstellt es, falls nicht vorhanden."""
    chat_dir = str(get_absolute_path(settings.database.saved_chats_path))
    if not os.path.exists(chat_dir):
        os.makedirs(chat_dir)
    return chat_dir


def sanitize_filename(name: str) -> str:
    """
    Bereinigt einen Dateinamen: Entfernt Sonderzeichen und begrenzt die Länge.
    
    Beispiel: "Was ist der DB I? 🤔" → "Was_ist_der_DB_I"
    """
    # Nur alphanumerische Zeichen, Bindestriche, Unterstriche und Leerzeichen erlauben
    s = re.sub(r'[^a-zA-Z0-9_\-\s]', '', name)
    # Leerzeichen durch Unterstriche ersetzen
    s = s.replace(' ', '_')
    return s[:50]  # Maximal 50 Zeichen


def save_chat(name: str, messages: List[Dict[str, str]]) -> str:
    """
    Speichert einen Chat-Verlauf als JSON-Datei.
    
    Dateiname-Format: {YYYYMMDD_HHMMSS}_{bereinigter_name}.json
    
    Rückgabe: Der generierte Dateiname (oder "" bei leerem Chat)
    """
    if not messages:
        return ""
        
    chat_dir = get_chat_dir()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = sanitize_filename(name)
    
    if not safe_name:
        safe_name = "chat"
        
    filename = f"{timestamp}_{safe_name}.json"
    filepath = os.path.join(chat_dir, filename)
    
    # Chat-Daten zusammenstellen
    data = {
        "name": name,
        "created_at": timestamp,
        "messages": messages
    }
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    return filename


def load_chat(filename: str) -> List[Dict[str, str]]:
    """Lädt die Nachrichten aus einer gespeicherten Chat-Datei."""
    filepath = os.path.join(get_chat_dir(), filename)
    if not os.path.exists(filepath):
        return []
        
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("messages", [])
    except json.JSONDecodeError as e:
        logger.error(f"Beschädigte Chat-Datei (JSON Fehler) {filename}: {e}")
        return []
    except OSError as e:
        logger.error(f"Dateizugriffsfehler bei {filename}: {e}")
        return []


def delete_chat(filename: str) -> bool:
    """Löscht eine einzelne Chat-Datei."""
    filepath = os.path.join(get_chat_dir(), filename)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
            return True
        except Exception:
            return False
    return False


def delete_all_chats() -> bool:
    """Löscht ALLE gespeicherten Chats (Ordner wird geleert und neu erstellt)."""
    chat_dir = get_chat_dir()
    try:
        if os.path.exists(chat_dir):
            shutil.rmtree(chat_dir)     # Gesamten Ordner löschen
            os.makedirs(chat_dir)        # Leeren Ordner neu erstellen
        return True
    except Exception:
        return False


def list_saved_chats() -> List[Dict[str, str]]:
    """
    Listet alle gespeicherten Chats auf, sortiert nach Datum (neueste zuerst).
    
    Rückgabe: Liste von Dictionaries mit:
      - filename:     Dateiname (für load_chat/delete_chat)
      - display_name: Anzeigename des Chats
      - date:         Formatiertes Datum (z.B. "15.02.2026 14:30")
      - snippet:      Vorschau der letzten Nachricht (max. 60 Zeichen)
    """
    chat_dir = get_chat_dir()
    files = [f for f in os.listdir(chat_dir) if f.endswith(".json")]
    
    chat_list = []
    for f in files:
        filepath = os.path.join(chat_dir, f)
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                data = json.load(file)
                
                # Vorschau: Letzte Nachricht kürzen
                snippet = ""
                msgs = data.get("messages", [])
                if msgs:
                    last_msg = msgs[-1].get("content", "")
                    snippet = (last_msg[:60] + "...") if len(last_msg) > 60 else last_msg
                
                # Datum formatieren (von YYYYMMDD_HHMMSS in DD.MM.YYYY HH:MM)
                raw_da = data.get("created_at", "")
                formatted_date = raw_da
                if len(raw_da) == 15:  # Format: YYYYMMDD_HHMMSS
                    dt = datetime.datetime.strptime(raw_da, "%Y%m%d_%H%M%S")
                    formatted_date = dt.strftime("%d.%m.%Y %H:%M")

                chat_list.append({
                    "filename": f,
                    "display_name": data.get("name", f),
                    "date": formatted_date,
                    "raw_date": raw_da,  # Zum Sortieren
                    "snippet": snippet
                })
        except:
            continue
            
    # Neueste Chats zuerst
    chat_list.sort(key=lambda x: x["raw_date"], reverse=True)
    return chat_list
