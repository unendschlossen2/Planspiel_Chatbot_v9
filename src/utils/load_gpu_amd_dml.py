"""
load_gpu._amd_dml.py — GPU-Erkennung explizit für DirectML (AMD Fallback)

Dieses Skript ist ein CLONE / ERSATZ für load_gpu.py. 
Es erzwingt die Nutzung von DirectML (DirectX 12 API) anstelle von CUDA/ROCm.
Nutze diese Datei, wenn ROCm auf deiner AMD-Grafikkarte nicht funktioniert.
"""

import torch
import logging

logger = logging.getLogger(__name__)

# Versuch, torch-directml zu laden
try:
    import torch_directml
    has_directml = True
except ImportError:
    has_directml = False


def load_gpu():
    """
    Erkennt die verfügbare GPU und gibt ein PyTorch-Device-Objekt zurück.
    ERZWINGT DirectML, ignoriert CUDA/ROCm vollständig.
    """
    
    # ── CUDA/ROCm IGNORIEREN ──
    # Wir überspringen torch.cuda.is_available() absichtlich, 
    # damit das System garantiert den DirectML Pfad nimmt.

    # Fallback auf DirectML für AMD unter Windows
    if has_directml:
        # Hinweis: DirectML hat keinen einfachen Weg, den GPU-Namen abzufragen,
        # aber es nutzt die primäre DirectX12-GPU (z.B. deine 7900 XTX).
        device = torch_directml.device()
        logger.info(f"Verwende DirectML GPU (CUDA/ROCm übersprungen): {device}")
        
    else:
        # Keine GPU / DirectML Bibliotheken nicht gefunden — auf CPU ausweichen
        device = torch.device("cpu")
        logger.warning("DirectML Bibliothek ('torch-directml') nicht gefunden!")
        logger.info("Falle auf CPU zurück - (Keine GPU Treiber aktiv)")

    return device
