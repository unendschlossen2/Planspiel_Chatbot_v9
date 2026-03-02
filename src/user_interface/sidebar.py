"""
sidebar.py — Seitenleiste der Chatbot-Oberfläche

Die Sidebar ist das Kontrollzentrum des Chatbots. Sie enthält:
  - Feature-Toggles (Hybrid-Suche, Reranker, Gedächtnis, RAM-Cache)
  - Aktions-Buttons (Neuer Chat, Restart, Status, Beenden)
  - Modell-Übersicht (GPU, Embedding, Reranker, LLM)
  - Drei Tabs:
      1. Chats — Gespeicherte Chat-Verläufe laden/löschen
      2. Generierung — LLM-Parameter anpassen (Temperatur, Top-K, etc.)
      3. Datenbank — Tabellen verwalten, neu erstellen, Verarbeitungsoptionen

Jede Einstellungsänderung wird sofort in config.yaml gespeichert,
sodass sie beim nächsten Start erhalten bleibt.
"""

import streamlit as st
from streamlit_extras.stylable_container import stylable_container
import os
import time
import datetime
from utils.settings import settings, save_settings_to_yaml, save_llm_model_choice
from core.model_manager import get_model_manager
from core.controller import get_database_info, delete_collection
from core.database_builder import rebuild_database_from_source_files
from core.chat_manager import save_chat, load_chat, delete_chat, list_saved_chats, delete_all_chats

import subprocess


# ═══════════════════════════════════════════════════════════════
# Hilfsfunktionen (werden von den Sidebar-Buttons aufgerufen)
# ═══════════════════════════════════════════════════════════════

def trigger_rebuild():
    """Markiert im Session State, dass ein Datenbank-Rebuild angefordert wurde."""
    st.session_state.rebuild_triggered = True


def perform_auto_save():
    """
    Speichert den aktuellen Chat-Verlauf automatisch.
    
    Wird aufgerufen vor:
    - Neuer Chat (damit der alte nicht verloren geht)
    - Restart (Sicherung vor Neustart)
    - Beenden (letzte Sicherung)
    - Laden eines anderen Chats
    """
    if "messages" in st.session_state and st.session_state.messages:
        if len(st.session_state.messages) > 0:
            timestamp_str = datetime.datetime.now().strftime('%d.%m. %H:%M')
            auto_name = f"Auto-Save {timestamp_str}"
            save_chat(auto_name, st.session_state.messages)
            st.toast(f"Automatisch gespeichert: {auto_name}", icon="💾")
            time.sleep(0.5)


def restart_app():
    """
    Startet die Chatbot-Anwendung komplett neu.
    
    Ablauf:
      1. Aktuellen Chat automatisch speichern
      2. Das Startskript (start_chatbot.bat) als neuen Prozess starten
         - 4 Sekunden Verzögerung, damit der alte Prozess beendet werden kann
         - DETACHED_PROCESS: Der neue Prozess überlebt das Beenden des alten
      3. Den aktuellen Prozess beenden
    """
    st.toast("🔄 System wird neu gestartet...", icon="🚀")
    perform_auto_save()
    time.sleep(1)
    
    # Startskript als eigenständigen Prozess starten
    try:
        bat_path = os.path.join(os.getcwd(), "start_chatbot.bat")
        # CREATE_NEW_PROCESS_GROUP (0x200) + DETACHED_PROCESS (0x08) = 0x208
        # Damit überlebt der neue Prozess das Beenden des alten
        subprocess.Popen(
            f'cmd /c "timeout /t 4 /nobreak >nul & \"{bat_path}\""',
            shell=True,
            creationflags=0x00000208
        )
    except Exception as e:
        print(f"Fehler beim Neustart: {e}")
        
    # Aktuellen Prozess beenden, Code 42 signalisiert dem Batch-Skript einen Neustart ohne Ollama-Kill
    exit_app(exit_code=42)


def log_app_state():
    """
    Gibt den kompletten Anwendungszustand in der Konsole aus.
    
    Nützlich zum Debuggen: Welche Modelle sind geladen? 
    Welche Toggles sind aktiv? Wie viele Nachrichten sind im Verlauf?
    """
    print("\n--- ANWENDUNGSZUSTAND ---")
    try:
        if hasattr(st.session_state, 'db_table') and st.session_state.db_table:
             tbl = st.session_state.db_table
             c = tbl.count_rows()
             print(f"Datenbank-Status: Tabelle '{tbl.name}' geladen mit {c} Elementen.")
        else:
            print("Datenbank-Status: Tabelle nicht geladen (oder nicht im Session State).")
    except Exception as e:
        print(f"Datenbank-Status: Fehler beim Zugriff auf die DB - {e}")

    print("\n[Steuerung]")
    print(f"  Hybrid Suche: {'Aktiv' if settings.pipeline.enable_hybrid_retrieval else 'Inaktiv'}")
    print(f"  Quellen: {'Aktiv' if settings.pipeline.show_sources else 'Inaktiv'}")
    print(f"  Reranker: {'Aktiv' if settings.pipeline.use_reranker else 'Inaktiv'}")
    print(f"  Gedächtnis: {'Aktiv' if settings.pipeline.enable_conversation_memory else 'Inaktiv'}")
    print(f"  RAM-Cache: {'Aktiv' if settings.pipeline.enable_ram_cache else 'Inaktiv'}")

    print("\n[Konfiguration]")
    print(f"  {st.session_state.device}")
    print(f"  {os.path.basename(settings.models.embedding_model_name)}")
    print(f"  {os.path.basename(settings.models.reranker_id)}")
    print(f"  {os.path.basename(settings.models.llm_model_name)}")
    print(f"  {settings.models.server_url}")
    
    print("\n[Session-Zustand]")
    print(f"  Anzahl Nachrichten im Chat-Verlauf: {len(st.session_state.get('messages', []))}")
    print("--- ENDE ZUSTAND ---\n")


import streamlit.components.v1 as components

def exit_app(exit_code=0):
    """
    Beendet die gesamte Anwendung.
    
    Ablauf:
      1. Abschiedsmeldung in der UI anzeigen
      2. Datenbankverbindung sauber trennen (verhindert Lock-Fehler in LanceDB)
      3. Alle Modelle aus dem Speicher entladen
      4. Ollama-Prozess beenden (gibt GPU-Speicher frei)
      5. Python-Prozess hart beenden (os._exit)
    """
    import logging
    import gc
    import os
    import subprocess
    import time
    logger = logging.getLogger(__name__)

    # Feedback in der Oberfläche
    st.toast("🔴 System wird heruntergefahren...", icon="🛑")
    
    # Abschiedsmeldung anzeigen
    components.html("""
        <div style='text-align: center; padding: 20px; font-family: sans-serif; color: #000000'>
            <h1>Anwendung beendet.</h1>
            <p>Sie können diesen Tab jetzt schließen.</p>
        </div>
    """, height=200)
    
    logger.info("'App beenden' geklickt. Schließe Datenbank und beende RAG-Backend...")
    time.sleep(1)
    
    # ── 1. Datenbank sauber schließen ──
    # Wenn st.session_state.db_table (LanceDB Objekt) noch aktiv ist, blockiert es Dateizugriffe (Locks)
    if 'db_table' in st.session_state:
        del st.session_state.db_table
        gc.collect() # Erzwingt die Garbage Collection, um den File Descriptor sofort freizugeben
        
    time.sleep(1)
    
    try:
        # ── 2. Modelle aus dem Speicher entladen ──
        get_model_manager().unload_models()
        
    except Exception as e:
        logger.error(f"Fehler beim Entladen der Modelle: {e}")
        
    # ── 3. Applikation ordnungsgemäß an das Batch-Skript übergeben ──
    # Wir beenden den Streamlit Python-Prozess sauber mit Exit-Code 0.
    # Das start_chatbot.bat Skript fängt diesen auf, beendet Ollama via taskkill und schließt das Konsolenfenster.
    logger.info(f"Übergebe Shutdown-Kontrolle an start_chatbot.bat (Exit-Code {exit_code})...")
    os._exit(exit_code)


# ═══════════════════════════════════════════════════════════════
# Hauptfunktion: Sidebar rendern
# ═══════════════════════════════════════════════════════════════

def render_sidebar():
    """Baut die gesamte Seitenleiste der Chatbot-Oberfläche auf."""

    with st.sidebar:
        st.subheader("⚙️ Steuerung")
        
        # ── Hilfsfunktion: Kompakter Toggle mit Beschreibung ──
        # Erstellt ein Label links und einen Toggle-Schalter rechts
        def compact_toggle(label, key, current_val, desc=None):
            col1, col2 = st.columns([0.75, 0.25])
            with col1:
                st.markdown(f"{label}")
                if desc:
                    st.caption(desc)
            with col2:
                return st.toggle("Platzhaltertext", value=current_val, key=key, label_visibility="collapsed")

        # ══════════════════════════════════════════════════════
        # Feature-Toggles
        # ══════════════════════════════════════════════════════
        # Jeder Toggle ändert sofort die Einstellung und speichert sie in config.yaml
        
        with st.container(border=True):

            # Hybrid-Suche: Vektor + Volltextsuche kombinieren
            new_val_hybrid = compact_toggle("🚀 Hybrid Suche", "toggle_hybrid_fts", settings.pipeline.enable_hybrid_retrieval, "Vektor + Volltextsuche")
            if new_val_hybrid != settings.pipeline.enable_hybrid_retrieval:
                settings.pipeline.enable_hybrid_retrieval = new_val_hybrid
                save_settings_to_yaml(settings)
                st.rerun()

            # Quellen: Quellenangabe unter jeder Antwort anzeigen
            new_val_sources = compact_toggle("📚 Quellen", "toggle_sources", settings.pipeline.show_sources, "Quellen im Chat anzeigen")
            if new_val_sources != settings.pipeline.show_sources:
                settings.pipeline.show_sources = new_val_sources
                save_settings_to_yaml(settings)
                st.rerun()
            
            # Reranker: KI-gestützte Neusortierung der Suchergebnisse
            new_val_re = compact_toggle("⚖️ Reranker", "toggle_rerank", settings.pipeline.use_reranker, "KI-gestützte Neusortierung")
            if new_val_re != settings.pipeline.use_reranker:
                settings.pipeline.use_reranker = new_val_re
                save_settings_to_yaml(settings)
                st.rerun()

            # Gedächtnis: Folge-Fragen kontextualisieren (Context-Condenser)
            new_val_mem = compact_toggle("🧠 Gedächtnis", "toggle_memory", settings.pipeline.enable_conversation_memory, "Folge-Fragen kontextualisieren")
            if new_val_mem != settings.pipeline.enable_conversation_memory:
                settings.pipeline.enable_conversation_memory = new_val_mem
                save_settings_to_yaml(settings)
                st.rerun()

            # Query Expansion: HyDE (Hypothetical Document Embeddings)
            new_val_hyde = compact_toggle("🪄 Query Expansion", "toggle_hyde", settings.pipeline.enable_query_expansion, "HyDE (LLM-Halluzination)")
            if new_val_hyde != settings.pipeline.enable_query_expansion:
                settings.pipeline.enable_query_expansion = new_val_hyde
                save_settings_to_yaml(settings)
                st.rerun()

            # RAM-Cache: LLM dauerhaft im VRAM halten (schnellere Antworten)
            new_val_cache = compact_toggle("💾 RAM-Cache", "toggle_ram_cache", settings.pipeline.enable_ram_cache, "LLM dauerhaft im VRAM halten")
            if new_val_cache != settings.pipeline.enable_ram_cache:
                settings.pipeline.enable_ram_cache = new_val_cache
                save_settings_to_yaml(settings)
                st.rerun()

        st.divider()

        # ══════════════════════════════════════════════════════
        # Aktions-Buttons
        # ══════════════════════════════════════════════════════

        # Zeile 1: Neuer Chat (speichert den aktuellen automatisch)
        with stylable_container(
            key="big_button",
            css_styles="""
                button {
                    height: 100px;
                }
                """,
        ):
            if st.button("💬 Neuer Chat", use_container_width=True):
                perform_auto_save()
                st.session_state.messages = []
                st.rerun()
                
        st.divider()        
        
        # Zeile 2: Restart und Status nebeneinander
        col_mid1, col_mid2 = st.columns([0.5, 0.5])
        with col_mid2:
            if st.button("⚠️ Restart", type="primary", key="restart_btn", use_container_width=True):
                perform_auto_save()
                restart_app()
        with col_mid1:
             if st.button("📋 Status", on_click=log_app_state, use_container_width=True):
                 pass

        # Zeile 3: Beenden (beendet Chatbot + Ollama)
        if st.button("☢️ Beenden", key="exit_btn_main", type="primary", use_container_width=True):
            perform_auto_save()
            exit_app()

        # ══════════════════════════════════════════════════════
        # Modell-Übersicht
        # ══════════════════════════════════════════════════════
        # Zeigt auf einen Blick, welche Modelle geladen sind

        with st.container(border=True):
            st.markdown("#### Modelle")
            st.code(f"""
💻: {st.session_state.device}
🔍: {os.path.basename(settings.models.embedding_model_name)}
⚖️: {os.path.basename(settings.models.reranker_id.lstrip("ollama:"))}
💬: {os.path.basename(settings.models.llm_model_name)}""", language=None)
            st.markdown(f"**LLM Server:** `{settings.models.server_url}`")

            # Erweiterte System-Einstellungen (normalerweise zugeklappt)
            with st.expander("🔧 System & Pfade", expanded=False):
                st.caption("Nach Änderung ggf. neustarten.")
                
                st.markdown("##### Modell-Pfade")
                
                # Server-URL ändern
                srv_url = st.text_input("LLM Server URL", value=settings.models.server_url, help="Adresse des lokalen OpenAI-kompatiblen Servers (z.B. http://localhost:8080/v1)")
                if srv_url != settings.models.server_url:
                    settings.models.server_url = srv_url
                    save_settings_to_yaml(settings)
                    st.rerun()

                # Embedding-Modell ändern
                emb_model = st.text_input("Embedding Model ID/Path", value=settings.models.embedding_model_name, help="HuggingFace ID oder Pfad zum Embedding-Modell.")
                if emb_model != settings.models.embedding_model_name:
                    settings.models.embedding_model_name = emb_model
                    save_settings_to_yaml(settings)

                # Reranker-Modell ändern
                rerank_model = st.text_input("Reranker Model ID/Path", value=settings.models.reranker_id, help="HuggingFace ID oder Pfad zum Reranker-Modell.")
                if rerank_model != settings.models.reranker_id:
                    settings.models.reranker_id = rerank_model
                    save_settings_to_yaml(settings)

                # HyDE-Modell ändern
                hyde_model = st.text_input("HyDE Modell (Optional)", value=settings.models.hyde_model_name, help="Spezifisches Modell (z.B. gemma:2b) nur für die HyDE Query-Expansion. Leer lassen für Haupt-LLM.")
                if hyde_model != settings.models.hyde_model_name:
                    save_llm_model_choice(hyde_model_name=hyde_model)
                    st.rerun()

                st.divider()


        # ══════════════════════════════════════════════════════
        # Drei Tabs: Chats, Generierung, Datenbank
        # ══════════════════════════════════════════════════════
        
        tab_chats, tab_gen, tab_db = st.tabs(["💬 Chats", "🎨 Generierung", "🗄️ Datenbank"])
        
        # ──────────────────────────────────────────────────────
        # TAB 1: Gespeicherte Chats
        # ──────────────────────────────────────────────────────
        with tab_chats:
            st.markdown("#### Gespeicherte Chats")
            
            # Alle gespeicherten Chat-Dateien auflisten
            saved_chats = list_saved_chats()
            if not saved_chats:
                st.caption("Keine gespeicherten Chats.")
            else:
                for chat in saved_chats:
                    with st.expander(f"{chat['date']} - {chat['display_name']}", expanded=False):
                        # Vorschau der letzten Nachricht
                        if chat['snippet']:
                            st.caption(f"📝 *{chat['snippet']}*")
                        
                        c1, c2 = st.columns(2)
                        with c1:
                            # Chat laden: Aktuellen erst speichern, dann den gewählten laden
                            if st.button("📂 Laden", key=f"load_{chat['filename']}", use_container_width=True):
                                perform_auto_save()
                                loaded_msgs = load_chat(chat['filename'])
                                if loaded_msgs:
                                    st.session_state.messages = loaded_msgs
                                    st.toast("Chat geladen!", icon="📂")
                                    time.sleep(0.5)
                                    st.rerun()
                        with c2:
                            # Chat löschen
                            if st.button("🗑️ Löschen", key=f"del_c_{chat['filename']}", type="secondary", use_container_width=True):
                                delete_chat(chat['filename'])
                                st.toast("Gelöscht.", icon="🗑️")
                                time.sleep(0.5)
                                st.rerun()

            st.divider()
            st.markdown("#### Aktuellen Chat Speichern")
            
            # Manuelles Speichern mit benutzerdefiniertem Namen
            timestamp_str = datetime.datetime.now().strftime('%d.%m. %H:%M')
            chat_name = st.text_input("Name für Speicherung", placeholder=f"Chat {timestamp_str}")
            
            if st.button("💾 Speichern", use_container_width=True, key="save_chat_btn_manual"):
                name_to_save = chat_name if chat_name else f"Chat {timestamp_str}"
                if "messages" in st.session_state and st.session_state.messages:
                    fn = save_chat(name_to_save, st.session_state.messages)
                    if fn:
                        st.success(f"Gespeichert: {name_to_save}")
                        time.sleep(0.5)
                        st.rerun()
                else:
                    st.warning("Chat ist leer.", icon="⚠️")

            st.divider()
            st.markdown("#### Alle Chats Löschen")
            
            # Alle Chats auf einmal löschen (mit Sicherheitsabfrage via Expander)
            with st.expander("🗑️ Alle Löschen"):
                st.warning("Achtung: Löscht ALLE gespeicherten Chats!")
                if st.button("Alles unwiderruflich löschen", type="primary"):
                     if delete_all_chats():
                         st.success("Alles gelöscht.")
                         time.sleep(0.5)
                         st.rerun()

        # ──────────────────────────────────────────────────────
        # TAB 2: Generierungs-Parameter
        # ──────────────────────────────────────────────────────
        with tab_gen:
            # ── LLM-Modell Auswahl ──
            # Dropdown mit allen verfügbaren Modellen aus models_config.yaml
            available_models = settings.models.available_llm_models
            if available_models and len(available_models) > 1:
                st.markdown("#### 🤖 LLM-Modell")
                
                # Prüfe welche Modelle bereits lokal heruntergeladen sind
                downloaded_models = set()
                try:
                    llm_client = get_model_manager().llm_client
                    if llm_client:
                        local_list = llm_client.list().get('models', [])
                        for m in local_list:
                            name = m.get('name', m.get('model', ''))
                            downloaded_models.add(name)
                            # Ollama speichert z.B. "gemma3:4b" als "gemma3:4b"
                            # aber ":latest"-Tags entfernen für exakten Vergleich
                            if name.endswith(':latest'):
                                downloaded_models.add(name.replace(':latest', ''))
                except Exception:
                    pass
                
                # Prüft ob ein Modellname exakt in den heruntergeladenen Modellen ist
                def is_model_downloaded(name):
                    """Exakter Vergleich: 'gemma3:4b' matcht NUR 'gemma3:4b', nicht 'gemma3:27b'."""
                    return name in downloaded_models or f"{name}:latest" in downloaded_models

                # Anzeige-Labels mit Download-Status
                def format_model(name):
                    return f"✅ {name}" if is_model_downloaded(name) else f"⬇️ {name}"
                
                current_idx = 0
                if settings.models.llm_model_name in available_models:
                    current_idx = available_models.index(settings.models.llm_model_name)
                
                selected_model = st.selectbox(
                    "Modell wählen",
                    options=available_models,
                    index=current_idx,
                    format_func=format_model,
                    label_visibility="collapsed",
                    help="✅ = Bereits heruntergeladen, ⬇️ = Wird beim Wechsel heruntergeladen"
                )
                
                if selected_model != settings.models.llm_model_name:
                    save_llm_model_choice(selected_model)
                    
                    if is_model_downloaded(selected_model):
                        # Modell ist bereits da → einfach neu laden
                        st.toast(f"🔄 Wechsel zu {selected_model}...", icon="✅")
                        st.cache_resource.clear()
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        # Modell muss heruntergeladen werden → Neustart nötig
                        st.toast(f"⬇️ {selected_model} wird nach dem Neustart heruntergeladen...", icon="🔽")
                        time.sleep(1)
                        restart_app()
                
                st.divider()

            # LLM-Parameter: Temperatur und maximale Antwortlänge
            with st.expander("🌈 Generations-Parameter", expanded=False):
                temperature = st.slider(
                    "Kreativität (Temp)",
                    min_value=0.0, max_value=1.0, value=settings.pipeline.temperature, step=0.1,
                    help="Höhere Werte machen die Antworten kreativer/zufälliger."
                )
                if temperature != settings.pipeline.temperature:
                    settings.pipeline.temperature = temperature
                    save_settings_to_yaml(settings)

                max_tokens = st.slider(
                    "Max. Ausgabe-Länge",
                    min_value=128, max_value=8192, value=settings.pipeline.max_tokens, step=128,
                    help="Maximale Anzahl an Tokens, die das Modell generieren darf."
                )
                if max_tokens != settings.pipeline.max_tokens:
                    settings.pipeline.max_tokens = max_tokens
                    save_settings_to_yaml(settings)
            
            # Retrieval-Parameter: Wie viele Chunks werden abgerufen/ans LLM übergeben
            with st.expander("🔎 Retrieval Parameter"):
                top_k = st.slider("Retrieval Top-K", 1, 50, settings.pipeline.retrieval_top_k)
                if top_k != settings.pipeline.retrieval_top_k:
                    settings.pipeline.retrieval_top_k = top_k
                    save_settings_to_yaml(settings)
                    
                min_chunks = st.slider("Min Chunks LLM", 1, 10, settings.pipeline.min_chunks_to_llm)
                if min_chunks != settings.pipeline.min_chunks_to_llm:
                    settings.pipeline.min_chunks_to_llm = min_chunks
                    save_settings_to_yaml(settings)
                    
                max_chunks = st.slider("Max Chunks LLM", 1, 20, settings.pipeline.max_chunks_to_llm)
                if max_chunks != settings.pipeline.max_chunks_to_llm:
                    settings.pipeline.max_chunks_to_llm = max_chunks
                    save_settings_to_yaml(settings)
            
            # Reranker-Feineinstellungen (nur sichtbar wenn Reranker aktiv)
            if settings.pipeline.use_reranker:
                with st.expander("⚖️ Reranker Erweitert"):
                    # Mindest-Score: Ergebnisse unter diesem Wert werden verworfen
                    score_thresh = st.slider("Min Score Threshold", 0.0, 1.0, settings.pipeline.min_absolute_score_threshold, 0.001, format="%.3f")
                    if score_thresh != settings.pipeline.min_absolute_score_threshold:
                        settings.pipeline.min_absolute_score_threshold = score_thresh
                        save_settings_to_yaml(settings)
                    
                    # Gap-Factor: Schwelle für die Gap-Detection (höher = weniger aggressiv)
                    gap_factor = st.slider("Gap Factor", 0.0, 1.0, settings.pipeline.gap_detection_factor, 0.05)
                    if gap_factor != settings.pipeline.gap_detection_factor:
                        settings.pipeline.gap_detection_factor = gap_factor
                        save_settings_to_yaml(settings)

            st.info("Wirkt sich auf nächste Antwort aus.")


        # ──────────────────────────────────────────────────────
        # TAB 3: Datenbank-Verwaltung
        # ──────────────────────────────────────────────────────
        with tab_db:
            st.markdown("#### Datenbank-Wahl")
            
            # ── Aktive Tabelle auswählen ──
            # Zeigt alle verfügbaren LanceDB-Tabellen in einem Dropdown
            collections = get_database_info() 
            
            if collections:
                options = [c['name'] for c in collections]
                current_active = settings.database.collection_name
                try:
                    idx = options.index(current_active)
                except ValueError:
                    idx = 0
                    if options: settings.database.collection_name = options[0]

                selected_db = st.selectbox(
                    "Aktiv:",
                    options=options,
                    index=idx,
                    label_visibility="collapsed"
                )
                
                # Bei Auswahländerung: neue Tabelle aktivieren
                if selected_db != settings.database.collection_name:
                    settings.database.collection_name = selected_db
                    st.success(f"Aktiviert: {selected_db}")
                    save_settings_to_yaml(settings)
                    st.rerun()
            else:
                st.warning("Keine DB gefunden.")
            
            st.divider()
            
            # ── Verarbeitungs-Optionen (für Datenbank-Rebuild) ──
            with st.expander("🛠️ Verarbeitungs-Optionen"):
                st.caption("Änderungen wirken nur bei 'Neu erstellen' oder 'Rebuild'.")
                
                # Chunking-Parameter
                max_tokens = st.number_input("Max Tokens/Chunk", value=settings.processing.max_tokens_per_chunk, step=50)
                if max_tokens != settings.processing.max_tokens_per_chunk:
                    settings.processing.max_tokens_per_chunk = max_tokens
                    save_settings_to_yaml(settings)

                min_tokens = st.number_input("Min Tokens/Chunk", value=settings.processing.min_tokens_per_chunk, step=5)
                if min_tokens != settings.processing.min_tokens_per_chunk:
                    settings.processing.min_tokens_per_chunk = min_tokens
                    save_settings_to_yaml(settings)

                st.divider()

                enable_sem = st.checkbox("Experimentell: Semantisches Chunking", value=settings.processing.enable_semantic_chunking, help="Ignoriert Token-Limits und trennt Absätze über Vektorsimilarität der Sätze.")
                if enable_sem != settings.processing.enable_semantic_chunking:
                    settings.processing.enable_semantic_chunking = enable_sem
                    save_settings_to_yaml(settings)
                
                # Entity-Extraktion: Schlüsselbegriffe aus Chunks extrahieren
                enable_extraction = st.checkbox("Entity Extraction (via Regex)", value=settings.processing.enable_entity_extraction, help="Extrahiert wichtige Begriffe (Capitalized Phrases) für Hybrid-Search-Boosting.")
                if enable_extraction != settings.processing.enable_entity_extraction:
                    settings.processing.enable_entity_extraction = enable_extraction
                    save_settings_to_yaml(settings)

            st.divider()

            # ── Tabellen-Liste mit Lösch-Funktion ──
            st.markdown("#### Verwaltung")
            if collections:
                for col in collections:
                    # Aktive Tabelle grün markieren, andere weiß
                    prefix = "🟢 " if col['name'] == settings.database.collection_name else "⚪ "
                    
                    with st.expander(f"{prefix}{col['name']}", expanded=False):
                        st.caption(f"📅 {col['created']} | 📏 {col['size']}")
                        
                        # Quelldateien dieser Tabelle anzeigen
                        sources = col.get("sources", [])
                        if sources:
                            st.markdown(f"**Quellen ({len(sources)}):**")
                            # Removed the inner expander and just list the items directly
                            for s in sources:
                                fn = s.get('filename', 'Unknown')
                                if len(fn) > 25: fn = fn[:22] + "..."
                                st.text(f"- {fn}")
                        else:
                            st.caption("- Keine Quellen -")

                        # Einzelne Tabelle löschen
                        if st.button("🗑️ Löschen", key=f"del_{col['name']}", type="secondary"):
                            success, msg = delete_collection(col['name'])
                            if success:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)
            
            st.divider()

            # ── Neue Datenbank erstellen ──
            st.markdown("#### Neu erstellen")
            new_db_name = st.text_input("Name:", placeholder=os.path.basename(settings.models.embedding_model_name))
            
            if st.button("✨ Erstellen", key="rebuild_btn", use_container_width=True, type="primary"):
                 st.session_state.desired_db_name = new_db_name
                 trigger_rebuild()



    # ══════════════════════════════════════════════════════
    # Datenbank-Rebuild ausführen (außerhalb der Sidebar)
    # ══════════════════════════════════════════════════════
    # Dieser Block wird nur ausgeführt, wenn trigger_rebuild() aufgerufen wurde.
    # Er läuft bewusst AUSSERHALB der sidebar, damit der Status-Indikator
    # im Hauptbereich angezeigt wird.
    
    if st.session_state.rebuild_triggered:
        with st.status("🛠️ Erstelle Datenbank...", expanded=True) as status:
            st.write("Lade Dokumente & Embeddings...")
            try:
                from user_interface.app import load_models
                embedding_model, _ = load_models(st.session_state.device)
                
                # Kompletten Rebuild ausführen: Dateien laden → Chunking → Embedding → DB
                rebuild_database_from_source_files(
                    st.session_state.device, 
                    embedding_model,
                    desired_name=st.session_state.get('desired_db_name', '')
                )
                
                # Cache leeren, damit die neue Tabelle beim nächsten Rerun geladen wird
                st.cache_resource.clear()
                st.toast("Datenbank erfolgreich erstellt!", icon="✅")
                status.update(label="✅ Fertig!", state="complete", expanded=False)
                
            except Exception as e:
                status.update(label="❌ Fehler!", state="error", expanded=True)
                st.error(f"Fehler beim Erstellen der Datenbank: {e}")
                import logging
                logging.getLogger(__name__).exception(f"DEBUG TRACEBACK: {e}")
                
        st.session_state.rebuild_triggered = False
        time.sleep(1)
        st.rerun()
