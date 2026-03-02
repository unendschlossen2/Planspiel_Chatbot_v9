@echo off
REM ═══════════════════════════════════════════════════════════════
REM test_gpu_install.bat — GPU-Installation testen & verifizieren
REM ═══════════════════════════════════════════════════════════════
REM Dieses Skript hilft dabei, die korrekte PyTorch-Version fuer Ihre
REM Grafikkarte zu finden. Es installiert PyTorch neu und prueft sofort,
REM ob die GPU erkannt wird.
REM ═══════════════════════════════════════════════════════════════

echo.
echo ===========================================
echo   GPU-Installation & Test-Tool (ROCm 7.2)
echo ===========================================
echo.
echo Dieses Tool wird vorhandene PyTorch-Installationen ENTFERNEN
echo und die gewaehlte Version neu installieren.
echo.
echo [WICHTIG] Fuer ROCm 7.2 unter Windows wird Python 3.12 benoetigt.
echo [WICHTIG] Der AMD Adrenalin Treiber 26.1.1+ muss installiert sein.
echo.
echo Bitte waehlen Sie Ihre Hardware:
echo [1] NVIDIA Grafikkarte (CUDA 12.4)
echo [2] AMD Grafikkarte (ROCm 7.2 - RX 7000/9000 Serie, Win 11)
echo [3] AMD Grafikkarte (DirectML - Stabil, fuer alle AMD Karten)
echo [4] Keine Grafikkarte / CPU-Modus
echo.
set /p GPU_TYPE=Ihre Auswahl (1-4): 

echo.
echo [INFO] Pruefe Python Version...
python --version 2>&1 | findstr /i "3.12" >nul
if %errorlevel% neq 0 (
    echo [WARN] ROCm 7.2 erfordert Python 3.12. Ihre Version weicht ab!
    if "%GPU_TYPE%"=="2" (
        echo [FEHLER] Installation von ROCm wird wahrscheinlich fehlschlagen.
        pause
    )
)

echo.
echo [INFO] Versuche virtuelle Umgebung zu aktivieren...
if exist "..\venv\Scripts\activate.bat" (
    call ..\venv\Scripts\activate.bat
    echo [OK] Venv aktiviert.
) else (
    if exist "venv\Scripts\activate.bat" (
        call venv\Scripts\activate.bat
        echo [OK] Venv aktiviert.
    ) else (
        echo [WARN] Keine Venv gefunden. Installation erfolgt global!
    )
)
echo.
echo [INFO] Entferne vorhandene PyTorch-Installation...
pip uninstall -y torch torchvision torchaudio torch-directml 2>nul
echo.

if "%GPU_TYPE%"=="1" goto GPU_NVIDIA
if "%GPU_TYPE%"=="2" goto GPU_AMD_ROCM
if "%GPU_TYPE%"=="3" goto GPU_DIRECTML
goto GPU_CPU

:GPU_NVIDIA
echo [INFO] Installiere PyTorch (CUDA 12.4)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
goto VERIFY

:GPU_AMD_ROCM
echo [INFO] Installiere PyTorch (ROCm 7.2)...
echo [INFO] Installiere ROCm SDK Komponenten zuerst...
pip install rocm-core rocm-libs --index-url https://download.pytorch.org/whl/rocm7.2
echo [INFO] Installiere PyTorch fuer ROCm 7.2...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2
goto VERIFY

:GPU_DIRECTML
echo [INFO] Installiere PyTorch (Base + DirectML)...
pip install torch torchvision torchaudio
pip install torch-directml
goto VERIFY

:GPU_CPU
echo [INFO] Installiere PyTorch (CPU)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
goto VERIFY

:VERIFY
echo.
echo ===========================================
echo   Verifikation der Installation
echo ===========================================
echo.
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'ROCm/CUDA verfuegbar: {torch.cuda.is_available()}'); print(f'Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}'); print(f'HIP Version: {torch.version.hip if hasattr(torch.version, \"hip\") else \"N/A\"}'); from importlib.util import find_spec; has_dml = find_spec('torch_directml') is not None; print(f'DirectML installiert: {has_dml}'); import torch_directml if has_dml else None; print(f'DirectML Device: {torch_directml.device()}') if has_dml else None;"
echo.
echo.
if %errorlevel% equ 0 (
    echo [OK] Der Test war erfolgreich (siehe Ausgaben oben).
) else (
    echo [FEHLER] PyTorch konnte nicht korrekt geladen werden.
)
echo.
pause
