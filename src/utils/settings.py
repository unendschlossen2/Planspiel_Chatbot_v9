"""
settings.py — Konfigurationsverwaltung des Chatbots

Dieses Modul ist dafür zuständig, alle Einstellungen des Chatbots aus den
YAML-Dateien zu laden, zu validieren und als Python-Objekte bereitzustellen.

Ablauf:
  1. Die Datei config/config.yaml wird geladen (Pipeline, Datenbank, Prompts)
  2. Die Datei config/models_config.yaml wird geladen (Modell-Auswahl)
  3. Alle Werte werden durch Pydantic-Modelle validiert (z.B. "max_tokens muss > 0 sein")
  4. Eine globale `settings`-Instanz wird erstellt, die überall im Projekt importiert werden kann

Verwendung in anderen Dateien:
    from utils.settings import settings
    print(settings.pipeline.temperature)  # → 0.2
"""

import sys
import os
import yaml
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional


# ═══════════════════════════════════════════════════════════════
# ABSCHNITT 1: Pydantic-Modelle zur Validierung
# ═══════════════════════════════════════════════════════════════
# Jede Einstellungsgruppe wird als eigene Klasse definiert.
# Pydantic prüft automatisch, ob die geladenen Werte den richtigen Typ haben.
# Beispiel: Wenn max_tokens_per_chunk keine Zahl > 0 ist, wird sofort ein Fehler ausgelöst.


class PromptsConfig(BaseModel):
    """Pfade zu den Prompt-Dateien (System-Prompt, Glossar, etc.)"""
    glossary_path: str
    system_prompt_path: str
    embedding_prompt_path: str
    condenser_prompt_path: str
    hyde_prompt_path: str


class DatabaseConfig(BaseModel):
    """Einstellungen für die LanceDB-Vektordatenbank"""
    persist_path: str          # Ordner, in dem die Datenbank gespeichert wird
    saved_chats_path: str = "saved_chats" # Ordner für gespeicherte Chats
    collection_name: str       # Name der aktiven Tabelle
    force_rebuild: bool        # Wenn True: Datenbank beim Start komplett neu aufbauen


class ProcessingConfig(BaseModel):
    """Einstellungen für die Textverarbeitung (Chunking)"""
    max_tokens_per_chunk: int  # Maximale Länge (wird beim rekursiven Chunking genutzt)
    min_tokens_per_chunk: int  # Minimale Länge (Vermeidung von Mini-Zeilen)
    enable_semantic_chunking: bool = False # Nutzt Cosine-Similarity für Sentence Breaks (experimentell)
    enable_entity_extraction: bool # Entities Regex Parsing extrahieren?


class PipelineConfig(BaseModel):
    """Einstellungen für die RAG-Pipeline (Retrieval, Reranking, LLM)"""
    # --- Anzeige ---
    show_sources: bool                             # Quellenangabe unter Antworten anzeigen?
    
    # --- Retrieval ---
    use_reranker: bool                             # CrossEncoder-Reranking aktivieren?
    retrieval_top_k: int                           # Wieviele Links max. in die Hybrid-Suche geladen werden
    default_retrieval_top_k: int                   # Wie viele Links initial in der Auswahl angezeigt werden
    enable_hybrid_retrieval: bool = True           # Hybride Suche erlauben?
    hybrid_retrieval_boost_factor: float = 0.2     # Gewichtung von Volltext-Suche zu Vector-Suche
    enable_query_expansion: bool = False           # HyDE Methode (Hypothetische Dokumenten Embeddings) aktivieren?
    
    # --- Reranking & Gap-Detection ---
    min_chunks_to_llm: int                         # Mindestanzahl Chunks für LLM
    max_chunks_to_llm: int                         # Maximalanzahl Chunks für LLM
    min_absolute_score_threshold: float            # Mindest-Score nach Reranking
    min_chunks_for_gap_detection: int              # Ab wann Gap-Detection greift
    gap_detection_factor: float                    # Schwelle für Score-Lücken
    small_epsilon: float                           # Numerische Toleranz (verhindert Division durch 0)
    
    # --- LLM-Generierung ---
    temperature: float = 0.7                       # Kreativität (0 = strikt, 1 = kreativ)
    max_tokens: int = 2048                         # Maximale Antwortlänge in Tokens
    max_context_window: int = 8192                 # Schutz-Limit vor Token-Überfluss im Kontext
    
    # --- Optionale Features ---
    enable_conversation_memory: bool = False        # Folge-Fragen-Kontextualisierung
    enable_ram_cache: bool = False                  # LLM dauerhaft im VRAM halten


class ModelSelection(BaseModel):
    """Welche KI-Modelle verwendet werden sollen"""
    llm_model_name: str = "gemma3:12b"                           # Sprachmodell (Ollama)
    embedding_model_name: str = "intfloat/multilingual-e5-large"  # Embedding-Modell
    reranker_id: str = "BAAI/bge-reranker-v2-m3"                 # Reranker (CrossEncoder)
    hyde_model_name: str = ""                                    # Optionales Modell nur für HyDE-Generierung
    server_url: str = "http://localhost:11434"                    # Ollama-Server-Adresse
    available_llm_models: List[str] = []  # Alle verfügbaren LLM-Modelle aus models_config.yaml


class AppSettings(BaseModel):
    """
    Hauptklasse: Bündelt alle Einstellungsgruppen zu einem einzigen Objekt.
    
    Zugriff: settings.pipeline.temperature, settings.database.collection_name, etc.
    """
    prompts: PromptsConfig
    database: DatabaseConfig
    processing: ProcessingConfig
    pipeline: PipelineConfig
    models: ModelSelection


from utils.file_loader import get_absolute_path


# ═══════════════════════════════════════════════════════════════
# ABSCHNITT 2: Konfiguration aus YAML-Dateien laden
# ═══════════════════════════════════════════════════════════════

def load_settings() -> AppSettings:
    """
    Lädt und validiert die gesamte Konfiguration.
    
    Ablauf:
      1. config/config.yaml einlesen (Pipeline, Datenbank, Prompts, Processing)
      2. config/models_config.yaml einlesen (Modell-Auswahl)
      3. Modelle aus der Liste extrahieren (erster LLM, erstes Embedding usw.)
      4. Alles zusammenführen und durch Pydantic validieren
    
    Gibt ein AppSettings-Objekt zurück, das überall im Projekt verwendet wird.
    """
    
    # Pfade zu den Konfigurationsdateien ermitteln
    config_dir = get_absolute_path("config")
    
    if not config_dir.exists():
        print(f"WARNUNG: 'config' Verzeichnis nicht gefunden unter {config_dir}. Versuche Fallback 'config'.")
        config_dir = "config"
    
    gen_config_path = os.path.join(config_dir, "config.yaml")
    models_config_path = os.path.join(config_dir, "models_config.yaml")

    config_data = {}

    # ── Schritt 1: Hauptkonfiguration laden (config.yaml) ──
    # Enthält Pipeline-Parameter, Datenbank-Einstellungen, Prompt-Pfade
    if os.path.exists(gen_config_path):
        with open(gen_config_path, "r", encoding="utf-8") as f:
            gen_data = yaml.safe_load(f)
            if gen_data:
                config_data.update(gen_data)
    else:
        raise FileNotFoundError(f"KRITISCH: Konfigurationsdatei nicht gefunden: {gen_config_path}")

    # Sicherstellen, dass der "prompts"-Abschnitt existiert
    if "prompts" not in config_data:
        config_data["prompts"] = config_data.get("prompts", {})

    # ── Schritt 2: Modell-Konfiguration laden (models_config.yaml) ──
    # Diese Datei enthält Listen von verfügbaren Modellen.
    # Wir extrahieren daraus die konkret zu verwendenden Modelle.
    
    # Standardwerte falls die Datei fehlt oder unvollständig ist
    models_selection_data = {
         "llm_model_name": "gemma3:4b",
         "embedding_model_name": "google/embeddinggemma-300m",
         "reranker_id": "BAAI/bge-reranker-v2-m3",
         "server_url": "http://localhost:11434"
    }
    
    if os.path.exists(models_config_path):
        with open(models_config_path, "r", encoding="utf-8") as f:
            models_list = yaml.safe_load(f)
            
            if models_list:
                # Aus der Liste der Hilfsmodelle den Reranker und das Embedding-Modell finden
                if "utility_models" in models_list:
                    for m in models_list["utility_models"]:
                        if "reranker" in m.lower():
                             models_selection_data["reranker_id"] = m
                        elif "embedding" in m.lower():
                             models_selection_data["embedding_model_name"] = m
                
                # Das erste LLM-Modell in der Liste als Standard verwenden
                if "llm_models" in models_list and len(models_list["llm_models"]) > 0:
                     models_selection_data["llm_model_name"] = models_list["llm_models"][0]
                     # Alle LLM-Modelle als Auswahlliste bereitstellen
                     models_selection_data["available_llm_models"] = models_list["llm_models"]

    # Modell-Auswahl zum Gesamt-Config hinzufügen
    config_data["models"] = models_selection_data

    # ── Schritt 3: Validierung durch Pydantic ──
    # Pydantic prüft alle Werte auf den richtigen Typ und gültige Bereiche
    try:
        return AppSettings(**config_data)
    except Exception as e:
        print(f"FEHLER bei der Konfigurations-Validierung: {e}")
        raise e


# ═══════════════════════════════════════════════════════════════
# ABSCHNITT 3: Globale Settings-Instanz
# ═══════════════════════════════════════════════════════════════
# Beim Import dieses Moduls wird die Konfiguration sofort geladen.
# Alle anderen Module können dann einfach `from utils.settings import settings` verwenden.

try:
    settings = load_settings()
except Exception as e:
    print(f"Kritischer Fehler beim Laden der Settings: {e}")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════
# ABSCHNITT 4: Einstellungen zurück in YAML speichern
# ═══════════════════════════════════════════════════════════════

def save_settings_to_yaml(settings_obj: AppSettings, path: str = None):
    """
    Speichert die aktuellen Einstellungen zurück in config.yaml unter Beibehaltung von Kommentaren.
    """
    if path is None:
        path = str(get_absolute_path("config/config.yaml"))

    try:
        from ruamel.yaml import YAML
        yaml_parser = YAML()
        yaml_parser.preserve_quotes = True
        yaml_parser.indent(mapping=2, sequence=4, offset=2)
        
        # Lade die ursprüngliche Datei samt Kommentaren und Struktur
        with open(path, "r", encoding="utf-8") as f:
            yaml_content = yaml_parser.load(f)
            
        # Aktualisiere die Werte inplace
        new_data = settings_obj.model_dump()
        for root_key, sub_dict in new_data.items():
            if root_key == "models":
                continue # Model selection is stored elsewhere
            if root_key in yaml_content:
                for sub_key, sub_val in sub_dict.items():
                    # Nur die Schlüssel aktualisieren, die existieren,
                    # um unerwartete neue Felder am Ende der YAML zu vermeiden.
                    if sub_key in yaml_content[root_key]:
                        yaml_content[root_key][sub_key] = sub_val

        # Zurückschreiben
        with open(path, "w", encoding="utf-8") as f:
            yaml_parser.dump(yaml_content, f)
            
        print(f"Konfiguration gespeichert: {path}")
    except Exception as e:
        print(f"Fehler beim Speichern der Settings (ruamel): {e}")


def save_llm_model_choice(model_name: str = None, hyde_model_name: str = None):
    """
    Speichert LLM-Modell und/oder HyDE-Modell in models_config.yaml
    unter Beibehaltung von Kommentaren.
    """
    config_dir = get_absolute_path("config")
    models_config_path = os.path.join(config_dir, "models_config.yaml")
    
    try:
        from ruamel.yaml import YAML
        yaml_parser = YAML()
        yaml_parser.preserve_quotes = True
        
        with open(models_config_path, "r", encoding="utf-8") as f:
            models_data = yaml_parser.load(f)
            if models_data is None:
                models_data = {}
        
        # Haupt-LLM Auswahl
        if model_name is not None:
            llm_list = models_data.get("llm_models", [])
            if model_name in llm_list:
                llm_list.remove(model_name)
            llm_list.insert(0, model_name)
            models_data["llm_models"] = llm_list
            settings.models.llm_model_name = model_name
            
        # HyDE Modell Auswahl
        if hyde_model_name is not None:
             models_data["hyde_model_name"] = hyde_model_name
             settings.models.hyde_model_name = hyde_model_name
        
        # Zurückschreiben mit Kommentaren
        with open(models_config_path, "w", encoding="utf-8") as f:
            yaml_parser.dump(models_data, f)
            
        if model_name: print(f"LLM-Modell gewechselt zu: {model_name}")
        if hyde_model_name is not None: print(f"HyDE-Modell festgelegt auf: '{hyde_model_name}'")
    except Exception as e:
        print(f"Fehler beim Speichern der Model-Auswahl (ruamel): {e}")