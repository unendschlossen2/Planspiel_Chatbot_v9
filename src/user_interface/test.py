import requests

# Passen Sie diesen Namen an den exakten Namen an, der bei "ollama list" angezeigt wird!
# Wenn Sie ein spezielles Qwen-Embedding-Modell geladen haben, tragen Sie es hier ein.
MODEL_NAME = "qwen3-embedding:latest" 
OLLAMA_HOST = "http://localhost:11434"

def test_old_api():
    print("--- Teste ALTE API (/api/embeddings) ---")
    print("-> Diese API nutzt den Parameter 'prompt' und ist für Ollama < 0.1.34")
    url = f"{OLLAMA_HOST}/api/embeddings"
    payload = {
        "model": MODEL_NAME,
        "prompt": "Das ist ein kurzer Test."
    }
    try:
        response = requests.post(url, json=payload)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            vec = response.json().get("embedding", [])
            print(f"✅ Erfolg! Vektor generiert. Länge des Vektors: {len(vec)}")
            print(f"Erste 3 Werte: {vec[:3]}")
        else:
            print(f"❌ Fehler: {response.text}")
    except Exception as e:
        print(f"❌ Verbindungsfehler: {e}")

def test_new_api():
    print("\n--- Teste NEUE API (/api/embed) ---")
    print("-> Diese API nutzt den Parameter 'input' (Batches) und ist für Ollama >= 0.1.34")
    url = f"{OLLAMA_HOST}/api/embed"
    payload = {
        "model": MODEL_NAME,
        "input": ["Das ist ein kurzer Test.", "Das ist noch ein Test."]
    }
    try:
        response = requests.post(url, json=payload)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            vecs = response.json().get("embeddings", [])
            print(f"✅ Erfolg! {len(vecs)} Vektoren generiert.")
            if vecs:
                print(f"Länge des ersten Vektors: {len(vecs[0])}")
        else:
            print(f"❌ Fehler: {response.text}")
    except Exception as e:
        print(f"❌ Verbindungsfehler: {e}")

if __name__ == "__main__":
    print(f"Sende Anfragen an Ollama auf {OLLAMA_HOST} für Modell '{MODEL_NAME}'...\n")
    test_old_api()
    test_new_api()