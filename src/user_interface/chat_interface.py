"""
chat_interface.py — Chat-Ansicht mit Streaming-Antworten

Dieses Modul rendert den Hauptbereich der Chatbot-Oberfläche:
  - Bisherige Nachrichten anzeigen (Benutzer + Assistent)
  - Eingabefeld für neue Fragen
  - Streaming-Antwort vom LLM (Token für Token mit blinkendem Cursor)
  - Quellenangabe unter jeder Antwort (integriert zur Vermeidung von Duplikaten)

Das eigentliche "Denken" passiert nicht hier — dafür wird die Funktion
get_bot_response() aus controller.py aufgerufen, die den gesamten
RAG-Pipeline-Ablauf steuert.
"""

import streamlit as st
import time
import logging
from core.controller import get_bot_response
from utils.settings import settings

logger = logging.getLogger(__name__)


def render_chat_interface():
    """Baut die Chat-Ansicht auf und verarbeitet neue Benutzereingaben."""
    
    # ── Bisherige Nachrichten anzeigen ──
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ── Eingabefeld für neue Fragen ──
    if prompt := st.chat_input("Stellen Sie Ihre Frage an das TOPSIM Handbuch...", key="chat_input"):
        logger.info(f"Neue Anfrage erhalten: '{prompt}'")
        
        # Benutzernachricht sofort im Chat anzeigen und im Verlauf speichern
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # ── Assistenten-Antwort generieren (Streaming) ──
        with st.chat_message("assistant"):
            # Leerer Platzhalter — wird während des Streamings schrittweise befüllt
            placeholder = st.empty()
            
            # RAG-Pipeline ausführen: Suche → Reranking → LLM-Antwort
            with st.status("Analysiere Handbuch & generiere Antwort...", expanded=True) as status:
                from user_interface.app import load_models
                embedding_model, reranker_model = load_models(st.session_state.device)
                
                response_generator, sources, debug_info = get_bot_response(
                    user_query=prompt, 
                    chat_history=st.session_state.messages,
                    device=st.session_state.device,
                    embedding_model=embedding_model,
                    reranker_model=reranker_model,
                    table=st.session_state.get('db_table', None),
                    status=status
                )
                status.update(label="Antwort abgeschlossen", state="complete", expanded=False)
            
            # Streaming: Antwort Token für Token anzeigen
            full_response = ""
            for chunk in response_generator:
                full_response += chunk
                # Blinkender Cursor "▌" zeigt dem Benutzer, dass noch geschrieben wird
                placeholder.markdown(full_response + "▌")
            
            # ── Quellen-Integration (Fix für Ghost-Sources) ──
            # Wir hängen die Quellen direkt an den Antwort-String an, bevor die 
            # Nachricht final gerendert und gespeichert wird.
            if sources and settings.pipeline.show_sources:
                full_response += f"\n\n---\n**Quellen**\n\n{sources}"

            # Finale Antwort ohne Cursor anzeigen
            placeholder.markdown(full_response)

        # ── Antwort im Chat-Verlauf speichern ──
        # Die Nachricht enthält nun bereits die Quellen (falls aktiviert), 
        # was doppelte Anzeigen nach einem UI-Rerun verhindert.
        st.session_state.messages.append({"role": "assistant", "content": full_response})