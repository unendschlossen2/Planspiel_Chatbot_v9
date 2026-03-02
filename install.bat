@echo off
REM ═══════════════════════════════════════════════════════════════
REM install.bat — Erstinstallation des RAG-Chatbots
REM ═══════════════════════════════════════════════════════════════
REM Dieses Skript ist die EINZIGE .bat-Datei im frischen Download.
REM Nach erfolgreicher Installation erstellt es automatisch:
REM   - start_chatbot.bat (zum Starten des Chatbots)
REM   - .setup_done       (Marker fuer abgeschlossene Installation)
REM
REM Ablauf:
REM   1. Prueft ob Ollama und Python installiert sind
REM   2. Erstellt eine virtuelle Python-Umgebung (venv)
REM   3. Installiert PyTorch (NVIDIA/AMD/CPU — wird abgefragt)
REM   4. Installiert alle weiteren Abhaengigkeiten
REM   5. Laedt optional die KI-Modelle herunter
REM   6. Generiert start_chatbot.bat (via Python-Hilfsskript)
REM ═══════════════════════════════════════════════════════════════

REM ═══════════════════════════════════════════════════════════════
REM Schritt 1: Voraussetzungen pruefen
REM ═══════════════════════════════════════════════════════════════

echo Pruefe, ob Ollama installiert ist...
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo [FEHLER] Ollama wurde nicht gefunden. Bitte installieren Sie Ollama von https://ollama.com/download und versuchen Sie es erneut.
    pause
    exit /b
)
echo Ollama gefunden.

echo Pruefe, ob Python installiert ist...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python ist nicht installiert oder nicht im PATH. Bitte installieren Sie Python und versuchen Sie es erneut.
    pause
    exit /b
)
echo Python gefunden.

REM ═══════════════════════════════════════════════════════════════
REM Schritt 2: Virtuelle Umgebung erstellen
REM ═══════════════════════════════════════════════════════════════
echo Pruefe, ob venv existiert...
if not exist "venv" (
    echo Erstelle virtuelle Umgebung...
    python -m venv venv
) else (
    echo Virtuelle Umgebung existiert bereits.
)

echo Aktiviere venv...
call venv\Scripts\activate

echo Aktualisiere pip...
python -m pip install --upgrade pip

REM ═══════════════════════════════════════════════════════════════
REM Schritt 3: GPU-spezifisches PyTorch installieren
REM ═══════════════════════════════════════════════════════════════
echo ===========================================
echo Schritt 3: Grafikkarten-Konfiguration
echo ===========================================
echo Bitte waehlen Sie Ihre Hardware:
echo [1] NVIDIA Grafikkarte (CUDA 12.4)
echo [2] AMD Grafikkarte (ROCm 7.2 - Nur RX 7000/9000 Serie, erfordert Python 3.12)
echo [3] AMD Grafikkarte (DirectML - Stabil, fuer die meisten Karten)
echo [4] Keine Grafikkarte / CPU-Modus
echo.
set /p GPU_TYPE=Ihre Auswahl (1-4): 

echo.
echo [INFO] Entferne vorhandene PyTorch-Installation fuer sauberen Wechsel...
python -m pip uninstall -y torch torchvision torchaudio torch-directml 2>nul

if "%GPU_TYPE%"=="1" goto GPU_NVIDIA
if "%GPU_TYPE%"=="2" goto GPU_AMD_ROCM
if "%GPU_TYPE%"=="3" goto GPU_DIRECTML
goto GPU_CPU

:GPU_NVIDIA
echo.
echo [INFO] Nutze NVIDIA CUDA 12.4
echo [INFO] Installiere PyTorch fuer NVIDIA GPU...
python -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
goto INSTALL_REST

:GPU_AMD_ROCM
echo.
echo [INFO] Nutze AMD ROCm 7.2 (Nur fuer RX 7000/9000 Serie)
echo [INFO] WICHTIG: ROCm 7.2 auf Windows benoetigt zwingend Python 3.12!
python -c "import sys; exit(0 if sys.version_info.major == 3 and sys.version_info.minor == 12 else 1)"
if %errorlevel% neq 0 (
    echo [FEHLER] Python 3.12 ist fuer ROCm 7.2 erforderlich. Ihre Version ist abweichend.
    echo Bitte nutzen Sie DirectML [Option 3] oder installieren Sie Python 3.12.
    pause
    exit /b
)

echo [INFO] Installiere ROCm SDK (Schritt 1/2)...
python -m pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_core-7.2.0.dev0-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_devel-7.2.0.dev0-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm_sdk_libraries_custom-7.2.0.dev0-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2/rocm-7.2.0.dev0.tar.gz

if %errorlevel% neq 0 (
    echo.
    echo [FEHLER] Der Download des ROCm SDKs ist fehlgeschlagen!
    pause
    exit /b
)

echo [INFO] Installiere PyTorch-Pakete (Schritt 2/2)...
python -m pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torch-2.9.1%%2Brocmsdk20260116-cp312-cp312-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torchaudio-2.9.1%%2Brocmsdk20260116-cp312-cp312-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2/torchvision-0.24.1%%2Brocmsdk20260116-cp312-cp312-win_amd64.whl

if %errorlevel% neq 0 (
    echo.
    echo [FEHLER] Der Download von PyTorch ist fehlgeschlagen!
    pause
    exit /b
)
goto INSTALL_REST

:GPU_DIRECTML
echo.
echo [INFO] Nutze Microsoft DirectML (Breite Kompatibilitaet)
echo [INFO] Installiere Standard-PyTorch + torch-directml...
python -m pip install --no-cache-dir torch torchvision torchaudio
python -m pip install --no-cache-dir torch-directml
goto INSTALL_REST

:GPU_CPU
echo [INFO] Installiere Standard PyTorch (CPU-only)...
python -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
goto INSTALL_REST

REM ═══════════════════════════════════════════════════════════════
REM Schritt 4: Restliche Abhaengigkeiten installieren
REM ═══════════════════════════════════════════════════════════════
:INSTALL_REST
echo.
echo [INFO] Verifiziere Python Version in venv:
python --version
echo Installiere restliche Abhaengigkeiten...
python -m pip install -r requirements.txt

REM ═══════════════════════════════════════════════════════════════
REM Schritt 5: KI-Modelle herunterladen (optional)
REM ═══════════════════════════════════════════════════════════════
echo.
echo ===========================================
echo Schritt 5: Modelle herunterladen (Optional)
echo ===========================================
echo Moechten Sie die benoetigten KI-Modelle jetzt herunterladen?
echo (Benoetigt Internetverbindung und ca. 5-10 GB Speicherplatz)
echo.
set /p DOWNLOAD_CHOICE=Jetzt herunterladen? (j/n): 

if /i "%DOWNLOAD_CHOICE%"=="j" (
    echo [INFO] Starte Modell-Download...
    python scripts\download_models.py
) else (
    echo [SKIP] Modell-Download uebersprungen.
    echo [!] Hinweis: Die Modelle werden beim ersten Start automatisch heruntergeladen.
)

REM ═══════════════════════════════════════════════════════════════
REM Schritt 6: start_chatbot.bat generieren
REM ═══════════════════════════════════════════════════════════════
echo.
echo [INFO] Erstelle start_chatbot.bat...

python scripts\create_start_bat.py

if %errorlevel% neq 0 (
    echo [ERROR] Konnte start_chatbot.bat nicht erstellen.
    pause
    exit /b 1
)

REM ═══════════════════════════════════════════════════════════════
REM Schritt 7: Abschluss
REM ═══════════════════════════════════════════════════════════════
echo Setup abgeschlossen am %DATE% %TIME% > .setup_done

echo.
echo ========================================================
echo   Installation erfolgreich abgeschlossen!
echo ========================================================
echo.
echo   Starte den Chatbot mit: start_chatbot.bat
echo.

pause