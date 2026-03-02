# Anleitung: DirectML Fallback für AMD (z.B. RX 7900 XTX)

Wenn die native PyTorch-ROCm Installation (Option 2 im Tester) fehlschlägt oder dein System aus anderen Gründen instabil läuft, kannst du auf **DirectML** zurückgreifen.

DirectML nutzt Microsofts DirectX 12 Schnittstelle, um KI-Operationen auf nahezu jeder modernen Grafikkarte (inklusive deiner 7900 XTX) ausführen zu können, ohne spezielle Treiber-APIs wie ROCm oder CUDA zu benötigen.

## 1. PyTorch + DirectML Installieren

1. Führe die Datei `test_gpu_install.bat` im Ordner `GPU_TEST` aus.
2. Wähle **Option [3]** (AMD Grafikkarte - DirectML).
3. Das Skript installiert die Basisversion von PyTorch zusammen mit dem Paket `torch-directml`.

## 2. Projektdateien anpassen (Die "Clones" nutzen)

Im Projekt gibt es drei Skripte, die standardmäßig nach CUDA/ROCm suchen. Für den DirectML-Modus müssen diese Skripte durch speziell angepasste "Clones" ersetzt werden.

Gehe in das Verzeichnis `src/` deines Projekts und führe folgende Umbenennungen durch:

### A) GPU-Erkennung anpassen
1. Gehe in `src/utils/`.
2. Lösche (oder sichere) die Originaldatei `load_gpu.py`.
3. Benenne die Datei `load_gpu_amd_dml.py` um in `load_gpu.py`.

### B) Reranker anpassen
1. Gehe in `src/generation/`.
2. Lösche (oder sichere) die Originaldatei `reranker.py`.
3. Benenne die Datei `reranker_amd_dml.py` um in `reranker.py`.
*(Erklärung: Der Clone entfernt spezielle CUDA-Befehle (`torch.autocast`), die mit DirectML abstürzen würden).*

### C) Model Manager anpassen
1. Gehe in `src/core/`.
2. Lösche (oder sichere) die Originaldatei `model_manager.py`.
3. Benenne die Datei `model_manager_amd_dml.py` um in `model_manager.py`.
*(Erklärung: Der Clone entfernt CUDA-Cache-Leerungsbefehle (`empty_cache()`), da der Arbeitsspeicher bei DirectML automatisch von Windows verwaltet wird).*

## 3. Ollama (LLM) mit DirectML

Für Ollama musst du normalerweise nichts tun. Ollama hat seine eigene, sehr robuste AMD GPU Erkennung eingebaut. Selbst wenn PyTorch (für Embeddings/Reranker) über DirectML läuft, wird Ollama mit hoher Wahrscheinlichkeit native GPU-Beschleunigung für die Texterstellung (Llama 3, Mistral, etc.) nutzen.

## 4. Chatbot Starten

Sobald die Installation durchgelaufen ist und die 3 Dateien umbenannt wurden, kannst du wie gewohnt die `start_chatbot.bat` ausführen. Im Terminalfenster solltest du nun Meldungen sehen wie:

`[INFO] Verwende DirectML GPU (CUDA/ROCm übersprungen): ...`
