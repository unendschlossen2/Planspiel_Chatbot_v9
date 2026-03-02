"""
model_manager.py — Zentrale Verwaltung aller KI-Modelle (Singleton)

Der ModelManager stellt sicher, dass jedes Modell nur EINMAL geladen wird,
egal wie oft es angefordert wird. Das spart GPU-Speicher (VRAM).

Verwaltete Modelle:
  - LLM (Ollama Client): Sprach-Modell für Antwortgenerierung
  - Embedding-Modell (SentenceTransformer): Text → Vektor für die Suche
  - Reranker-Modell (CrossEncoder): Ergebnis-Neubewertung (wird extern geladen)

Singleton-Pattern:
  ModelManager._instance → Es gibt nur eine einzige Instanz
  get_model_manager()    → Globaler Zugriff auf diese Instanz

Beispiel:
  manager = get_model_manager()
  model = manager.load_embedding_model("Qwen/...", "cuda")
  # Beim zweiten Aufruf wird das bereits geladene Modell zurückgegeben
"""

import os
import sys
from typing import Optional, Any
from sentence_transformers import SentenceTransformer
import logging
import torch

logger = logging.getLogger(__name__)

# Ollama-Bibliothek importieren (optional, da sie nur für das LLM benötigt wird)
try:
    import ollama
except ImportError:
    logger.critical("CRITICAL: 'ollama' library not found. Please install via 'pip install ollama'.")
    ollama = None


class OllamaEmbeddingClient:
    """
    Mock-Klasse für Ollama Embeddings, die das Interface von SentenceTransformers simuliert.
    Ermöglicht den nahtlosen Austausch zwischen lokalen (GGUF/Ollama) und offline (SentenceTransformers) Modellen.
    """
    def __init__(self, model_name: str, host: str):
        self.model_name = model_name
        self.host = host.rstrip('/')
        # Für Kompatibilität mit sentence_transformers Logik im embedding_generator
        self.device = "ollama_api"
        # Moderne Modelle via Ollama (GGUF) benötigen oft keinen manuellen Prompt mehr
        self.prompts = {"default": "{text}"}

    def encode(self, texts, batch_size=None, show_progress_bar=None, normalize_embeddings=None, convert_to_numpy=None, device=None):
        import requests
        import numpy as np

        if isinstance(texts, str):
            texts = [texts]

        # Die Ollama API (/api/embed) unterstützt Batches von Texten (seit v0.1.34+)
        url = f"{self.host}/api/embed"
        
        try:
            response = requests.post(url, json={
                "model": self.model_name,
                "input": texts
            }, timeout=60)
            response.raise_for_status()
            result = response.json()
            
            # API gibt ein Dictionary mit einer 'embeddings' Liste zurück
            embeddings = result.get('embeddings', [])
            
            if convert_to_numpy:
                embeddings_arr = np.array(embeddings, dtype=np.float32)
                if normalize_embeddings and embeddings_arr.size > 0:
                    norms = np.linalg.norm(embeddings_arr, axis=1, keepdims=True)
                    # Vermeide Division durch 0
                    norms[norms == 0] = 1.0
                    embeddings_arr = embeddings_arr / norms
                return embeddings_arr
            return embeddings

        except Exception as e:
            logger.error(f"Fehler bei Anfrage an Ollama Embedding API: {e}")
            raise e


class ModelManager:
    """
    Singleton-Klasse zur zentralen Verwaltung aller KI-Modelle.
    
    Jedes Modell wird nur einmal geladen und dann wiederverwendet.
    Zugriff über: get_model_manager()
    """
    _instance = None  # Singleton-Instanz (nur eine pro Programm)
    
    def __init__(self):
        self.llm_client: Optional[Any] = None             # Ollama Client
        self.embedding_model: Optional[Any] = None        # SentenceTransformer oder OllamaEmbeddingClient
        self.reranker_model: Any = None                    # CrossEncoder (extern geladen)
        
    @classmethod
    def get_instance(cls):
        """Gibt die einzige ModelManager-Instanz zurück (erstellt sie beim ersten Aufruf)."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def load_llm(self, server_url: str = None) -> Optional[Any]:
        """
        Initialisiert den Ollama Client für LLM-Anfragen.
        
        Beim ersten Aufruf wird der Client erstellt und eine Test-Verbindung hergestellt.
        Bei weiteren Aufrufen wird der bestehende Client zurückgegeben.
        
        Parameter:
            server_url: URL des Ollama-Servers (Standard: http://localhost:11434)
        """
        # Bereits geladen → sofort zurückgeben
        if self.llm_client is not None:
            return self.llm_client
        
        # ── RAM-Cache-Einstellung ──
        # OLLAMA_KEEP_ALIVE steuert, wie lange das LLM im VRAM bleibt:
        #   "-1"  = Dauerhaft geladen (schnellere Antworten, mehr VRAM-Verbrauch)
        #   None  = Ollama-Standard (5 Minuten, dann aus dem VRAM entladen)
        from utils.settings import settings
        if settings.pipeline.enable_ram_cache:
            os.environ["OLLAMA_KEEP_ALIVE"] = "-1"
            logger.info("RAM-Cache AKTIV: LLM bleibt dauerhaft im VRAM geladen.")
        else:
            os.environ.pop("OLLAMA_KEEP_ALIVE", None)

        url = server_url or "http://localhost:11434"
        logger.info(f"Initialisiere Ollama Client für URL: {url}...")
        
        try:
            if ollama is None:
                raise ImportError("Ollama library not installed. Cannot initialize client.")

            # Ollama Client instanziieren
            from ollama import Client
            self.llm_client = Client(host=url)
            
            # Test-Verbindung: Prüfen ob der Ollama-Server erreichbar ist
            try:
                self.llm_client.list()
                logger.info("Verbindung zum Ollama Server erfolgreich.")
                
                # ── Warm-Up für AMD/DirectML ──
                # Verhindert, dass der erste Request ins Timeout läuft, weil das Modell noch lädt.
                # Wir fordern das Modell auf, 0 Token zu generieren, um es in den VRAM zu laden.
                if settings.pipeline.enable_ram_cache:
                    try:
                        logger.info(f"Führe Warm-Up für Modell '{settings.models.llm_model_name}' durch...")
                        self.llm_client.generate(model=settings.models.llm_model_name, prompt="", options={"num_predict": 0})
                        logger.info("Modell erfolgreich vorgeladen (Warm-Up).")
                    except Exception as w_err:
                         logger.warning(f"Warm-Up fehlgeschlagen (nicht kritisch): {w_err}")
                         
            except Exception as e:
                logger.warning(f"WARNUNG: Konnte Ollama Server unter {url} nicht erreichen: {e}")
                logger.warning("Stelle sicher, dass 'ollama serve' läuft!")
            
            return self.llm_client
        except Exception as e:
            logger.error(f"Fehler bei der Initialisierung des Ollama Clients: {e}")
            return None

    def load_embedding_model(self, model_name_or_path: str, device: str) -> Optional[Any]:
        """
        Lädt das Embedding-Modell (SentenceTransformer oder Ollama API Client).
        
        Wird beim ersten Aufruf geladen und danach wiederverwendet.
        Unterstützt Prefix 'ollama:' im Modellnamen für Ollama-GGUF Embeddings.
        """
        # Bereits geladen → sofort zurückgeben
        if self.embedding_model is not None:
            return self.embedding_model

        if model_name_or_path.startswith("ollama:"):
            # Ollama API Backend für Embeddings (z.B. qwen3-embedding-4b als GGUF)
            actual_model_name = model_name_or_path[7:] # Präfix entfernen
            from utils.settings import settings
            host = settings.models.server_url
            
            logger.info(f"Lade Ollama Embedding-Modell '{actual_model_name}' über Host '{host}'...")
            self.embedding_model = OllamaEmbeddingClient(model_name=actual_model_name, host=host)
            
            # Optional: Test-Anfrage um sicherzustellen, dass das Modell geladen ist
            try:
                self.embedding_model.encode(["test"])
                logger.info(f"Ollama Embedding-Modell '{actual_model_name}' erfolgreich geladen (Warm-Up).")
            except Exception as e:
                logger.warning(f"Ollama Embedding Warm-Up fehlgeschlagen: {e}. Ist das Modell heruntergeladen?")
                
            return self.embedding_model
            
        # Standard: SentenceTransformers (lokal)
        logger.info(f"Lade SentenceTransformer Embedding-Modell '{model_name_or_path}' auf Gerät '{device}'...")
        try:
            # 1. Versuch: Offline laden (verhindert langsame HTTP-Checks auf HuggingFace)
            logger.debug("Versuche lokales Modell zu laden (local_files_only=True)...")
            self.embedding_model = SentenceTransformer(model_name_or_path, device=device, local_files_only=True)
            logger.info("Embedding-Modell erfolgreich (lokal) geladen.")
            return self.embedding_model
        except Exception as e:
            logger.info("Lokales Laden fehlgeschlagen. Lade online herunter (local_files_only=False)...")
            try:
                # 2. Versuch: Download zulassen
                self.embedding_model = SentenceTransformer(model_name_or_path, device=device, local_files_only=False)
                logger.info("Embedding-Modell erfolgreich heruntergeladen und geladen.")
                return self.embedding_model
            except Exception as e2:
                logger.error(f"Fehler beim Laden des Embedding-Modells: {e2}")
                return None

    def unload_models(self):
        """
        Gibt alle Modell-Ressourcen frei und leert den GPU-Speicher.
        
        Wird nach dem Datenbank-Rebuild aufgerufen, damit die Modelle
        beim nächsten Start frisch geladen werden können.
        """
        logger.info("Entlade Modelle und gebe Speicher frei...")
        
        if self.llm_client:
            from utils.settings import settings
            try:
                import requests
                import threading
                
                # Asynchrones Entladen via HTTP Request mit Timeout, 
                # damit die UI nicht blockiert, falls Ollama ausgelastet ist.
                def unload_ollama():
                    try:
                        url = f"{settings.models.server_url.rstrip('/')}/api/generate"
                        requests.post(
                            url, 
                            json={"model": settings.models.llm_model_name, "keep_alive": 0},
                            timeout=2.0
                        )
                    except Exception as ex:
                        logger.warning(f"Ollama unload timeout/error: {ex}")
                
                t = threading.Thread(target=unload_ollama)
                t.start()
                logger.info("Ollama-Modell Entlade-Signal gesendet.")
            except Exception as e:
                logger.warning(f"Konnte Ollama-Modell nicht aus VRAM entladen: {e}")
                
        self.llm_client = None
        
        if self.embedding_model:
            # Falls es ein lokales SentenceTransformer Modell ist
            if hasattr(self.embedding_model, 'cpu'):
                self.embedding_model.cpu()
            
            # Falls es ein OllamaEmbeddingClient ist, ebenfalls das Modell aus dem VRAM werfen
            if isinstance(self.embedding_model, OllamaEmbeddingClient):
                from utils.settings import settings
                try:
                    import requests
                    url = f"{settings.models.server_url.rstrip('/')}/api/generate"
                    requests.post(
                        url,
                        json={"model": self.embedding_model.model_name, "keep_alive": 0},
                        timeout=2.0
                    )
                    logger.info("Ollama-Embedding-Modell Entlade-Signal gesendet.")
                except Exception as ex:
                    logger.warning(f"Ollama Embedding unload timeout/error: {ex}")
            
            del self.embedding_model
            self.embedding_model = None
            
        if hasattr(self, 'reranker_model') and self.reranker_model:
            if hasattr(self.reranker_model, 'model') and hasattr(self.reranker_model.model, 'cpu'):
                self.reranker_model.model.cpu()
            del self.reranker_model
            self.reranker_model = None
            
        # Garbage Collection erzwingen, um verwaiste Tensoren endgültig abzuräumen
        import gc
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect() # Sicherheitshalber IPC Memory mit abräumen
            
        logger.info("Modelle entladen und VRAM freigegeben.")


def get_model_manager() -> ModelManager:
    """Globaler Zugriffspunkt auf den ModelManager (Singleton)."""
    return ModelManager.get_instance()
