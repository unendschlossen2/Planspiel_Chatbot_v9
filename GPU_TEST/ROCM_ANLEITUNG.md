# Anleitung zur Einrichtung von AMD ROCm auf Windows (ROCm 7.2)

Diese Anleitung hilft dir dabei, die korrekte Version von PyTorch mit nativer ROCm-Unterstützung für deine AMD-Grafikkarte (insbesondere RX 7000 / 9000 Serie) zu installieren.

## 1. Voraussetzungen prüfen (WICHTIG)

ROCm 7.2 auf Windows hat sehr spezifische Anforderungen. Ohne diese wird die GPU nicht erkannt oder die Installation schlägt fehl.

### Hardware & OS
- **GPU:** AMD Radeon RX 7000 oder 9000 Serie (z.B. RX 7900 XTX).
- **Betriebssystem:** Windows 11 (empfohlen).

### Software & Treiber
- **Treiber:** Installiere den **AMD Software: Adrenalin Edition 26.1.1** oder neuer. Dieser Treiber enthält die notwendigen Bibliotheken für ROCm 7.2.
  - Download: [AMD Treiber & Support](https://www.amd.com/de/support)
- **Python:** Du **musst Python 3.12** verwenden. Die PyTorch ROCm-Wheels für Windows sind aktuell explizit für Python 3.12 kompiliert.

## 2. Installation via PyTorch-ROCm

Die Installation nutzt die offizielle PyTorch-Infrastruktur. Wir empfehlen die Installation in einer virtuellen Umgebung (Venv).

### Schritt-für-Schritt (Manuell):
Falls du das Skript nicht nutzen möchtest, sind dies die Befehle:

1. **Venv erstellen & aktivieren:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. **ROCm-Komponenten & PyTorch installieren:**
   AMD empfiehlt, `rocm-core` und `rocm-libs` zusammen mit PyTorch zu installieren, um Abhängigkeiten korrekt aufzulösen:
   ```powershell
   pip install rocm-core rocm-libs torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2
   ```

## 3. Das Test-Skript nutzen

Das mitgelieferte Skript `test_gpu_install.bat` automatisiert diesen Prozess:

1. Führe `test_gpu_install.bat` aus.
2. Wähle Option **[2] (AMD ROCm 7.2)**.
3. Das Skript prüft deine Python-Version und installiert alles Notwendige.

## 4. Verifizierung

Nach der Installation sollte die Ausgabe so aussehen:
- `ROCm/CUDA verfuegbar: True`
- `Device Name: AMD Radeon RX 7900 XTX`
- `HIP Version: 7.2.x`

## 5. Fehlerbehebung & Fallback (DirectML)

Falls ROCm nicht funktioniert (z.B. bei älteren Karten der RX 5000/6000 Serie oder Treiberproblemen):

1. Nutze `test_gpu_install.bat` Option **[3] (DirectML)**.
2. DirectML ist die stabilste Schnittstelle für AMD unter Windows, da sie direkt auf DirectX 12 aufsetzt.
3. In Python wird DirectML so angesprochen:
   ```python
   import torch
   import torch_directml
   device = torch_directml.device()
   # x = torch.tensor([1, 2]).to(device)
   ```
   *Hinweis: ROCm ist deutlich performanter als DirectML, wenn es von der Karte unterstützt wird.*
