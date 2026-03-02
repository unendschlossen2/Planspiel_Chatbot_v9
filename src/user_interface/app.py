"""
app.py — Haupteinstiegspunkt der Chatbot-Anwendung

Dies ist die Datei, die beim Start des Chatbots ausgeführt wird:
    streamlit run src/user_interface/app.py

Sie ist verantwortlich für:
  1. GPU erkennen (NVIDIA, AMD oder CPU)
  2. Alle KI-Modelle laden (Embedding, LLM, Reranker)
  3. Die Datenbankverbindung herstellen
  4. Die Benutzeroberfläche (Sidebar + Chat) aufbauen

Alle Modelle werden über Streamlit's @st.cache_resource gecacht —
das bedeutet, sie werden nur beim allerersten Start geladen und bleiben
danach im Speicher, auch wenn die Seite neu geladen wird.
"""

import sys
import os
sys.dont_write_bytecode = True

# Das Verzeichnis "src/" zum Python-Suchpfad hinzufügen,
# damit Imports wie "from core.controller import ..." funktionieren
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# PyTorch-Kompatibilitätfix: Verhindert einen bekannten Import-Fehler
if "torch.classes" in sys.modules:
    del sys.modules["torch.classes"]

import logging

# ── Logging einrichten ──
# Alle Log-Nachrichten werden in der Konsole angezeigt (nicht in der UI)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

# Drittanbieter-Bibliotheken (wie httpx von Ollama) spammen auf INFO, daher limitieren
logging.getLogger("httpx").setLevel(logging.WARNING)

import streamlit as st
from sidebar import render_sidebar
from chat_interface import render_chat_interface

# Imports für die gecachten Lade-Funktionen
from core.model_manager import get_model_manager
from utils.settings import settings
from utils.load_gpu import load_gpu
from generation.reranker import load_reranker_model
from core.database_manager import establish_connection


# ═══════════════════════════════════════════════════════════════
# Gecachte Lade-Funktionen
# ═══════════════════════════════════════════════════════════════
# @st.cache_resource sorgt dafür, dass diese Funktionen nur EINMAL
# ausgeführt werden. Bei jedem weiteren Aufruf wird das gespeicherte
# Ergebnis zurückgegeben — ohne erneutes Laden.

@st.cache_resource
def load_processing_device():
    """Erkennt die verfügbare GPU (CUDA/ROCm) oder fällt auf CPU zurück."""
    try:
        device = str(load_gpu())
        return device
    except RuntimeError:
        return "cpu"

@st.cache_resource
def load_models(device):
    """
    Lädt alle KI-Modelle einmalig in den Speicher:
      - Embedding-Modell (z.B. Qwen3-Embedding) → für Textsuche
      - LLM (z.B. Gemma3) via Ollama → für Antwortgenerierung
      - Reranker (optional) → für intelligente Ergebnis-Neusortierung
    """
    with st.spinner("Lade Embedding-Modelle (via ModelManager)..."):
        embedding_model = get_model_manager().load_embedding_model(
            model_name_or_path=settings.models.embedding_model_name,
            device=device
        )
        
        with st.spinner("Lade Ollama LLM Client (via ModelManager)..."):
             llm_client = get_model_manager().load_llm(settings.models.server_url)
        
        # ── Auto-Pull: Prüfe ob das konfigurierte LLM-Modell lokal verfügbar ist ──
        # Falls der Benutzer in models_config.yaml ein anderes Modell einträgt,
        # wird es hier automatisch heruntergeladen.
        if llm_client:
            try:
                model_name = settings.models.llm_model_name
                local_models = [m.get('name', m.get('model', '')) for m in llm_client.list().get('models', [])]
                
                # Exakter Vergleich: "gemma3:4b" matcht nur "gemma3:4b", nicht "gemma3:27b"
                model_found = (
                    model_name in local_models or 
                    f"{model_name}:latest" in local_models
                )
                
                if not model_found:
                    with st.spinner(f"🔽 Lade LLM-Modell '{model_name}' herunter (kann einige Minuten dauern)..."):
                        logging.getLogger(__name__).info(f"Auto-Pull: Modell '{model_name}' nicht lokal gefunden. Starte Download...")
                        llm_client.pull(model_name)
                        logging.getLogger(__name__).info(f"Auto-Pull: Modell '{model_name}' erfolgreich heruntergeladen.")
            except Exception as e:
                logging.getLogger(__name__).warning(f"Auto-Pull fehlgeschlagen: {e}")
                st.warning(f"⚠️ Konnte Modell '{settings.models.llm_model_name}' nicht automatisch laden: {e}")

        # Reranker nur laden, wenn in den Einstellungen aktiviert
        reranker_model = None
        if settings.pipeline.use_reranker:
            reranker_model = load_reranker_model(settings.models.reranker_id, device=device)
    return embedding_model, reranker_model

@st.cache_resource
def get_db_connection(collection_name: str):
    """
    Stellt die Verbindung zur LanceDB-Tabelle her.
    
    Der Parameter collection_name dient als Cache-Schlüssel:
    Wenn sich der Tabellenname ändert (z.B. nach Modellwechsel),
    wird automatisch eine neue Verbindung hergestellt.
    """
    db_path = settings.database.persist_path
    return establish_connection(db_path, collection_name)


# ═══════════════════════════════════════════════════════════════
# Hauptfunktion — Startpunkt der Anwendung
# ═══════════════════════════════════════════════════════════════

def main():
    # Streamlit-Seitenkonfiguration (Titel, Icon, Layout)
    st.set_page_config(page_title="TOPSIM Chatbot", page_icon="🤖", layout="wide")
    st.title("🤖 TOPSIM Chatbot")

    # ── Session State initialisieren ──
    # Der Session State speichert Daten zwischen Seiten-Reruns
    # (jede Benutzeraktion löst einen Rerun aus)
    
    if "device" not in st.session_state:
        st.session_state.device = load_processing_device()
    
    if "messages" not in st.session_state:
        st.session_state.messages = []  # Leerer Chat-Verlauf
    
    if "rebuild_triggered" not in st.session_state:
        st.session_state.rebuild_triggered = False  # Datenbank-Rebuild angefordert?
    
    # ── Initiale Datenbank-Erstellung (falls leer) ──
    from core.controller import get_database_info
    from core.database_builder import rebuild_database_from_source_files
    from utils.settings import save_settings_to_yaml
    
    existing_dbs = get_database_info()
    if not existing_dbs:
        st.info("Keine Datenbank gefunden. Es wird einmalig eine Initiale Datenbank aus den bereitgestellten Dateien generiert. Dies kann einige Minuten dauern...")
        
        with st.status("🛠️ Erstelle initiale Datenbank...", expanded=True) as status:
            try:
                # Nur das Embedding-Model laden, da wir den LLM Speicher noch nicht belegen wollen
                status.write("Lade Embedding-Modell...")
                embedding_model = get_model_manager().load_embedding_model(
                    model_name_or_path=settings.models.embedding_model_name,
                    device=st.session_state.device
                )
                
                status.write("Erstelle Vektordatenbank (LanceDB)...")
                # Dies erstellt die DB und entlädt danach automatisch das ModelManager-VRAM
                rebuild_database_from_source_files(
                    st.session_state.device, 
                    embedding_model,
                    desired_name="initial_db"
                )
                
                # Einstellungen speichern, damit 'initial_db' beim nächsten Start gebunden ist
                settings.database.collection_name = "initial_db"
                save_settings_to_yaml(settings)
                
                status.update(label="✅ Initiale Datenbank erstellt!", state="complete", expanded=False)
                
                # Wir löschen den Streamlit Cache, um einen supersauberen Zustand für den nächsten Schritt zu erzwingen
                st.cache_resource.clear()
            except Exception as e:
                status.update(label="❌ Fehler beim Erstellen der initialen Datenbank", state="error", expanded=True)
                st.error(f"Konnte initiale Datenbank nicht erstellen: {e}")
                logging.getLogger(__name__).exception("Fehler in Initial DB Rebuild")

    # Modelle laden über gecachte Funktion (ohne sie in den session_state zu speichern)
    load_models(st.session_state.device)
        
    # ── Datenbankverbindung laden ──
    # Wird bei jedem Rerun aufgerufen, aber get_db_connection ist gecacht
    try:
        st.session_state.db_table = get_db_connection(settings.database.collection_name)
    except Exception as e:
        st.error(f"Fehler bei DB-Verbindung: {e}")
        st.session_state.db_table = None

    # ── Benutzeroberfläche aufbauen ──
    render_sidebar()          # Linke Seitenleiste (Einstellungen, Buttons, Tabs)
    render_chat_interface()   # Hauptbereich (Chat-Verlauf + Eingabefeld)


if __name__ == "__main__":
    main()