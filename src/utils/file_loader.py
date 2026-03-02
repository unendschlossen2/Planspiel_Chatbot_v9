"""
file_loader.py — Hilfsfunktionen zum Laden von Dateien

Dieses Modul stellt zwei grundlegende Funktionen bereit:
  1. get_absolute_path() — Wandelt relative Pfade in absolute Pfade um
  2. load_text_file()    — Lädt den Inhalt einer Textdatei als String

Alle Pfade werden relativ zum Projekt-Stammverzeichnis aufgelöst.
Das bedeutet: load_text_file("prompts/system_prompt.txt") findet die Datei,
egal von wo das Programm gestartet wird.
"""

import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# ─── Projekt-Stammverzeichnis automatisch ermitteln ───
# Diese Datei liegt unter: src/utils/file_loader.py
# Drei Ebenen nach oben (.parent.parent.parent) ergibt das Projektverzeichnis
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_absolute_path(relative_path: str) -> Path:
    """
    Wandelt einen relativen Pfad in einen absoluten Pfad um.
    
    Beispiel:
        get_absolute_path("config/config.yaml")
        → C:/Planspiel_Chatbot_v9/config/config.yaml
    """
    return PROJECT_ROOT / relative_path


def load_text_file(relative_path: str) -> str:
    """
    Lädt den Textinhalt einer Datei und gibt ihn als String zurück.
    
    - Der Pfad wird relativ zum Projektverzeichnis angegeben
    - Falls die Datei nicht existiert, wird ein Fehler ausgelöst (kein stilles Scheitern)
    - Leerzeichen am Anfang und Ende werden automatisch entfernt (.strip())
    
    Wird verwendet für: System-Prompt, Condenser-Prompt, Embedding-Prompt
    """
    # Relativen Pfad in absoluten Pfad umwandeln
    file_path = get_absolute_path(relative_path)
    
    # Prüfen ob die Datei existiert — falls nicht, Fehler auslösen
    if not file_path.exists():
        raise FileNotFoundError(f"Benötigte Datei nicht gefunden: {file_path}")
    
    # Datei als UTF-8-Text einlesen und zurückgeben
    try:
        return file_path.read_text(encoding="utf-8").strip()
    except Exception as e:
        logger.error(f"Fehler beim Lesen der Datei {file_path}: {e}")
        raise e


# ─── Funktionen aus text_processing/file_loader.py (integriert) ───

from typing import List, Dict, Optional, Iterator

def get_input_files_directory() -> str:
    """
    Ermittelt den absoluten Pfad zum input_files/ Ordner.
    Nutzt PROJECT_ROOT aus utils/file_loader.py.
    """
    input_dir = PROJECT_ROOT / "input_files"
    return str(input_dir)


def ensure_directory_exists(directory_path: str) -> None:
    """Erstellt ein Verzeichnis, falls es noch nicht existiert."""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        logger.info(f"Verzeichnis erstellt: {directory_path}")


def load_markdown_file(file_path: str) -> Optional[Dict[str, str]]:
    """
    Lädt eine einzelne Markdown-Datei und gibt ein Dictionary zurück.
    
    Rückgabe:
        {"source": "dateiname.md", "content": "gesamter Textinhalt"}
        oder None bei Fehler / falscher Dateiendung
    """
    # Nur .md-Dateien akzeptieren
    if not file_path.endswith(".md"):
        logger.info(f"Datei ist keine Markdown-Datei: {file_path}")
        return None
    
    if not os.path.exists(file_path):
        logger.warning(f"Datei nicht gefunden: {file_path}")
        return None

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        logger.info(f"Markdown-Datei geladen: {os.path.basename(file_path)}")
        return {"source": os.path.basename(file_path), "content": content}
    except Exception as e:
        logger.error(f"Fehler beim Laden der Markdown-Datei {file_path}: {e}")
        return None


def load_markdown_directory(directory_path: str) -> Iterator[Dict[str, str]]:
    """
    Durchsucht einen Ordner rekursiv nach Markdown-Dateien und lädt sie als Generator (Stream).
    
    os.walk() durchläuft dabei auch alle Unterordner automatisch.
    Verhindert Out-Of-Memory Fehler bei riesigen Datenmengen, da Dateien 
    einzeln (yield) in den Speicher geladen werden.
    """
    if not os.path.isdir(directory_path):
        logger.warning(f"Verzeichnis nicht gefunden: {directory_path}")
        return

    count = 0
    # Rekursiv alle .md-Dateien im Ordner finden und laden
    for root, dirs, files in os.walk(directory_path):
        for filename in files:
            if filename.endswith(".md"):
                file_path = os.path.join(root, filename)
                doc = load_markdown_file(file_path)
                if doc:
                    count += 1
                    yield doc
    
    logger.info(f"{count} Markdown-Dokumente als Stream geladen.")
