"""
load_gpu.py — GPU-Erkennung für PyTorch

Erkennt beim Start, welche Grafikkarte verfügbar ist:
  - NVIDIA GPU → CUDA (Standard für Deep Learning)
  - AMD GPU    → ROCm (AMD-Äquivalent zu CUDA)
  - Keine GPU  → CPU (deutlich langsamer, aber funktioniert)

Die erkannte GPU wird für das Embedding-Modell und den Reranker verwendet.
Das LLM (Ollama) hat eine eigene GPU-Erkennung und wird hier nicht gesteuert.
"""

import torch
import logging

logger = logging.getLogger(__name__)

# Versuch, torch-directml zu laden (für AMD/Intel auf Windows ohne ROCm/CUDA)
try:
    import torch_directml
    has_directml = True
except ImportError:
    has_directml = False


def load_gpu():
    """
    Erkennt die verfügbare GPU und gibt ein PyTorch-Device-Objekt zurück.
    
    Rückgabe:
        torch.device("cuda") — wenn eine NVIDIA oder AMD GPU erkannt wird
        torch.device("cpu")  — wenn keine GPU verfügbar ist
    """
    if torch.cuda.is_available():
        # GPU gefunden — prüfen ob NVIDIA oder AMD
        device_name = torch.cuda.get_device_name(0)
        device = torch.device("cuda")
        
        # AMD-GPUs melden sich mit "AMD" oder "Radeon" im Namen
        if ("AMD" in device_name or "Radeon" in device_name):
            if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                logger.info(f"Verwende AMD ROCm GPU: {device_name}")
            else:
                logger.warning(f"AMD GPU erkannt ({device_name}), aber PyTorch unterstützt kein ROCm. Falle auf CPU/DirectML zurück.")
                device = torch.device("cpu")
        else:
            logger.info(f"Verwende CUDA GPU: {device_name}")
            
    # Fallback auf DirectML für AMD/Intel unter Windows
    elif has_directml:
        # Hinweis: DirectML hat keinen einfachen Weg, den GPU-Namen abzufragen,
        # aber es nutzt die primäre DirectX12-GPU.
        device = torch_directml.device()
        logger.info(f"Verwende DirectML GPU: {device}")
        
    else:
        # Keine GPU erkannt — auf CPU ausweichen
        device = torch.device("cpu")
        logger.info("Verwende CPU - (Keine GPU erkannt)")

    return device