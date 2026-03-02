"""
query_expander.py — Advanced Query Expansion via HyDE (Hypothetical Document Embeddings)

Anstatt die (oft sehr kurze) Benutzerfrage ('Was ist der ROI?') einzubetten, 
nutzen wir das LLM, um eine hypothetische, strukturierte Antwort zu halluzinieren,
und suchen DANN nach dieser Antwort. 

Das Vektor-Embedding eines langen, fachlich-klingenden Blocks findet 
das echte Dokument viel korrekter als das Embedding einer 4-Wort-Frage.
"""

import logging
import time
from typing import Any

from core.model_manager import get_model_manager
from utils.settings import settings
from utils.file_loader import load_text_file

logger = logging.getLogger(__name__)


def generate_hypothetical_answer(user_query: str) -> str:
    """
    Generiert eine hypothetische Handbuch-Antwort für die Benutzerfrage.
    
    Ablauf:
      1. Lädt den strengen HyDE-Prompt (der das LLM anweist, fachlich zu halluzinieren).
      2. Ruft das LLM auf.
      3. Gibt den halluzinierten Textblock zurück.
      
    Falls das LLM fehlschlägt, wird ein leerer String zurückgegeben,
    sodass das System elegant auf die normale Vektorsuche umschalten kann.
    """
    if not user_query.strip():
        return ""

    try:
        # Prompt laden
        prompt_template = load_text_file(settings.prompts.hyde_prompt_path)
        prompt = prompt_template.format(user_query=user_query)

        logger.info(f"Führe HyDE-Expansion für Anfrage aus: '{user_query}'...")
        
        # LLM abrufen
        llm_client = get_model_manager().load_llm(settings.models.server_url)
        if not llm_client:
            logger.error("LLM Client für HyDE nicht verfügbar.")
            return ""

        # Verwende das spezifische HyDE-Modell falls angegeben, sonst Fallback aufs Standard-LLM
        target_model = settings.models.hyde_model_name.strip()
        if not target_model:
            target_model = settings.models.llm_model_name
            
        logger.info(f"Sende HyDE generierung an Modell: '{target_model}'.")

        # Wir können die Temperatur leicht anheben für kreative Halluzination (z.B. 0.7)
        # Wenn wir aber den Pipeline-Standard nutzen (meist 0.2), ist das LLM konservativer.
        # Ein gesundes Mittelmaß für Expansion ist 0.5.
        start_time = time.time()
        response = llm_client.generate(
            model=target_model,
            prompt=prompt,
            stream=False,
            options={"temperature": 0.5, "num_predict": 256} 
        )
        duration = time.time() - start_time

        hypothetical_answer = response.get("response", "").strip()
        
        # Log-Ausgabe formatiert und mit Dauer
        logger.info(f"HyDE-Generierung abgeschlossen in {duration:.2f}s.")
        logger.debug(
            f"\n{'='*50}\n"
            f"HyDE (Halluzinierte Antwort):\n"
            f"{'-'*50}\n"
            f"{hypothetical_answer}\n"
            f"{'='*50}"
        )
        
        return hypothetical_answer

    except Exception as e:
        logger.error(f"Fehler bei der HyDE Query Expansion: {e}")
        return ""
