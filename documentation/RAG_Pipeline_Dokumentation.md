# TOPSIM Chatbot — Vollständige Technische Dokumentation

| | |
|---|---|
| **Autor** | Pero Juric |
| **Projekt** | TOPSIM Planspiel RAG-Chatbot |
| **Version** | 9.0 |
| **Stand** | Februar 2026 |

> Dieses Dokument erklärt die gesamte Architektur und alle Verarbeitungsschritte des TOPSIM RAG-Chatbots. Es richtet sich an Personen, die das Konzept von RAG-Chatbots (Retrieval-Augmented Generation) verstehen möchten und die genaue Arbeitsweise dieses Projekts nachvollziehen wollen.

> Für Optimale Ansicht bitte in einem Mermaid fähigen Editor öffnen

---

## Inhaltsverzeichnis

1. [Was ist ein RAG-Chatbot?](#1-was-ist-ein-rag-chatbot)
2. [Projektstruktur](#2-projektstruktur)
3. [Gesamter Programmfluss](#3-gesamter-programmfluss)
4. [Phase 1 — Textverarbeitung (Ingestion)](#4-phase-1--textverarbeitung-ingestion)
5. [Phase 2 — Embedding-Generierung](#5-phase-2--embedding-generierung)
6. [Phase 3 — Datenbank & Speicherung](#6-phase-3--datenbank--speicherung)
7. [Phase 4 — Abfrage & Retrieval](#7-phase-4--abfrage--retrieval)
8. [Phase 5 — Reranking & Filterung](#8-phase-5--reranking--filterung)
9. [Phase 6 — Antwortgenerierung (LLM)](#9-phase-6--antwortgenerierung-llm)
10. [Zusatzmodule](#10-zusatzmodule)
11. [Konfiguration](#11-konfiguration)
12. [Modelle & Hardware](#12-modelle--hardware)

---

## 1. Was ist ein RAG-Chatbot?

Ein **RAG-Chatbot** (Retrieval-Augmented Generation) ist ein KI-System, das zwei Technologien vereint:

1. **Retrieval** (Abruf): Relevante Textabschnitte werden aus einer Wissensdatenbank gesucht.
2. **Generation** (Erzeugung): Ein großes Sprachmodell (LLM) formuliert eine menschenlesbare Antwort — aber ausschließlich auf Basis der abgerufenen Informationen.

### Warum RAG statt reines LLM?

| Eigenschaft | Reines LLM | RAG-Chatbot |
|-------------|-----------|-------------|
| Wissensquelle | Trainiertes Wissen (veraltet, allgemein) | Aktuelle, spezifische Dokumente |
| Halluzinationen | Häufig — das LLM „erfindet" | Selten — Antwort basiert auf echten Quellen |
| Nachvollziehbarkeit | Keine Quellenangabe | Quellenangabe mit Datei und Überschrift |
| Aktualisierbarkeit | Nur durch Neutraining | Dokument austauschen → sofort aktuell |

In diesem Projekt dient das **TOPSIM-Planspiel-Handbuch** (eine Markdown-Datei) als Wissensbasis. Der Chatbot kann Fragen zu Spielregeln, Kennzahlen und Abläufen beantworten.

---

## 2. Projektstruktur

```
Planspiel_Chatbot_v9/
├── config/                        # Konfigurationsdateien
│   ├── config.yaml                # Hauptkonfiguration (Pipeline, Modelle, DB)
│   └── models_config.yaml         # Modell-Liste für Download-Skript
├── database/                      # LanceDB-Vektordatenbank (generiert)
├── documentation/                 # Diese Dokumentation
├── input_files/                   # Quelldokumente (Markdown)
│   └── Topsim Handbuch Markdown.md
├── prompts/                       # Externe Prompt-Vorlagen
│   ├── system_prompt.txt          # System-Prompt für das LLM
│   ├── condenser_prompt.txt       # Prompt für den Context-Condenser
│   ├── embedding_prompt.txt       # Optionaler Dokument-Prefix
│   └── glossary.json              # Glossar für GraphRAG
├── saved_chats/                   # Gespeicherte Chat-Verläufe (JSON)
├── scripts/
│   └── download_models.py         # Modell-Download & Verifizierung
├── src/
│   ├── core/                      # Kernlogik des Chatbots
│   │   ├── controller.py          # 🎯 Zentrale Pipeline-Steuerung
│   │   ├── database_builder.py    # 🏗️ Datenbank-Aufbau-Pipeline
│   │   ├── database_manager.py    # LanceDB-Verwaltung
│   │   ├── model_manager.py       # Modell-Laden (Singleton)
│   │   └── chat_manager.py        # Chat-Verlauf speichern/laden
│   ├── generation/                # KI-Generierungsmodule
│   │   ├── retriever.py           # Vektorsuche & Hybrid-Retrieval
│   │   ├── reranker.py            # CrossEncoder-Reranking
│   │   ├── llm_answer_generator.py# LLM-Antwort (Streaming)
│   │   ├── graph_rag.py           # Glossar-Injection (GraphRAG Light)
│   │   ├── context_condenser.py   # Folge-Fragen-Kontextualisierung
│   │   └── load_gpu.py            # GPU-Erkennung
│   ├── text_processing/           # Dokumentenverarbeitung
│   │   ├── file_loader.py         # Markdown-Dateien laden
│   │   ├── text_cleanup.py        # Whitespace-Normalisierung
│   │   ├── text_chunking.py       # Text in Chunks zerteilen
│   │   ├── entity_extractor.py    # Entitäten-Extraktion (Regex)
│   │   └── embedding_generator.py # Embeddings berechnen
│   ├── user_interface/            # Streamlit-Oberfläche
│   │   ├── app.py                 # Haupteinstiegspunkt
│   │   ├── sidebar.py             # Sidebar (Toggles, Buttons, Info)
│   │   └── chat_interface.py      # Chat-Ansicht (Streaming)
│   └── utils/                     # Hilfsfunktionen
│       ├── settings.py            # Konfiguration laden & validieren
│       └── file_loader.py         # Prompt-Dateien laden
├── install.bat                    # Installationsskript
├── start_chatbot.bat              # Startskript
└── requirements.txt               # Python-Abhängigkeiten
```

---

## 3. Gesamter Programmfluss

Der Chatbot arbeitet in zwei getrennten Phasen:

### Phase A: Indexierung (einmalig)

Beim ersten Start oder bei einem Datenbank-Rebuild wird das Handbuch verarbeitet und in eine durchsuchbare Vektordatenbank überführt.

```mermaid
flowchart TD
    A["📄 Markdown-Dateien (input_files/)"] --> B["🧹 Text-Cleanup normalize_markdown_whitespace"]
    B --> C["✂️ Chunking split_markdown_by_headers"]
    C --> D["🏷️ Entity-Extraktion extract_entities"]
    D --> E["🔢 Embedding-Generierung embed_chunks"]
    E --> F["💾 LanceDB create_and_populate_lancedb_table"]
    F --> G["🔍 FTS-Index erstellen table.create_fts_index"]
```

### Phase B: Abfrage (bei jeder Benutzerfrage)

```mermaid
flowchart TD
    Q["❓ Benutzerfrage"] --> C0{"🧠 Gedächtnis aktiviert?"}
    C0 -->|ja| CD["Context-Condenser condense_query"]
    C0 -->|nein| E0
    CD --> E0{"🪄 Query Expansion aktiviert?"}
    E0 -->|ja| QE["HyDE-Halluzination generate_hypothetical_answer"]
    E0 -->|nein| E1
    QE --> E1["🔢 Query-Embedding embed_query"]
    E1 --> R["🔍 Hybrid-Retrieval query_vector_store"]
    R --> RR{"⚖️ Reranker aktiviert?"}
    RR -->|ja| RE["Gap-based Reranking gap_based_rerank_and_filter"]
    RR -->|nein| GR
    RE --> GR["📚 GraphRAG inject_graph_context"]
    GR --> LLM["🤖 LLM-Antwort generate_llm_answer"]
    LLM --> OUT["💬 Streaming-Antwort + Quellenangabe"]
```

### Startvorgang (`app.py`)

Beim Start der Anwendung werden folgende Schritte durchlaufen:

```mermaid
sequenceDiagram
    participant User as Benutzer
    participant App as app.py
    participant GPU as load_gpu
    participant MM as ModelManager
    participant DB as LanceDB
    participant UI as Streamlit UI

    User->>App: streamlit run app.py
    App->>GPU: GPU-Erkennung
    GPU-->>App: CUDA / ROCm / CPU

    alt Keine Datenbank vorhanden (Erster Start)
        App->>MM: load_embedding_model()
        App->>DB: rebuild_database_from_source_files()
        Note over DB,MM: Initialer Datenbank-Aufbau<br/>(Docs -> Chunks -> Embeddings -> LanceDB)
        DB-->>App: "initial_db" erstellt ✓
        App->>MM: unload_models() (VRAM Cleanup)
    end

    rect rgb(40, 40, 80)
        Note over MM: Alle Modelle laden (gecacht)
        App->>MM: load_embedding_model()
        MM-->>App: SentenceTransformer ✓
        App->>MM: load_llm()
        MM-->>App: Ollama Client ✓
        App->>MM: load_reranker() [optional]
        MM-->>App: CrossEncoder ✓
    end

    App->>DB: establish_connection()
    DB-->>App: Tabelle geöffnet ✓

    App->>UI: render_sidebar() + render_chat_interface()
    UI-->>User: Chatbot bereit 💬
```

Die Anwendung prüft beim Start **vor** dem Laden der speicherintensiven LLMs, ob bereits eine Vektordatenbank existiert. Ist der `database/` Ordner leer, wird temporär nur das kleine Embedding-Modell geladen, um automatisch eine initiale Datenbank ("initial_db") aus den Dateien im `input_files/` Ordner aufzubauen. Direkt im Anschluss wird der Grafikkartenspeicher (VRAM) wieder freigegeben. Erst danach erfolgt der reguläre und speicherintensive Modell-Lade-Prozess. Dies garantiert, dass die Anwendung auch auf Rechnern mit wenig VRAM den ersten Start übersteht, ohne in Speicherengpässe zu laufen.

Alle Modelle sind über Streamlit's `@st.cache_resource` gecacht — sie werden nur beim allerersten Start geladen und bleiben danach im Speicher.

---

## 4. Phase 1 — Textverarbeitung (Ingestion)

Die Textverarbeitung überführt rohe Markdown-Dateien in strukturierte, indizierbare Textabschnitte ("Chunks").

### 4.1 Datei laden (`file_loader.py`)

```
Funktion: load_markdown_directory(directory_path) → List[Dict]
```

Das Modul durchsucht das Verzeichnis `input_files/` rekursiv nach `.md`-Dateien und `yieldet` deren Inhalt dynamisch als Generator. Dies verhindert Out-of-Memory (OOM) Fehler bei extrem großen Dokumentensammlungen, da nicht alle Dateien gleichzeitig in den RAM geladen werden müssen:

```python
{"source": "Topsim Handbuch Markdown.md", "content": "# Kapitel 1\n..."}
```

### 4.2 Text-Cleanup (`text_cleanup.py`)

```
Funktion: normalize_markdown_whitespace(text) → str
```

Einfache, aber wichtige Bereinigung:
- Entfernt Leerzeilen am Anfang und Ende
- Reduziert mehrfache Zeilenumbrüche (`\n\n\n`) auf einfache (`\n`)

Dies verhindert, dass der Chunker leere Absätze als eigenständige Chunks erkennt.

### 4.3 Chunking (`text_chunking.py`)

```
Funktion: split_markdown_by_headers(markdown_text, source_filename, max_tokens, ...) → List[Dict]
```

Das Chunking ist der wichtigste Schritt der Textverarbeitung. Es zerteilt ein langes Dokument in kleine, sinnvolle Abschnitte, die einzeln durchsucht und dem LLM übergeben werden können.

#### Zweistufiges Verfahren

```mermaid
flowchart LR
    subgraph STUFE1["✂️ Stufe 1: Struktureller Split"]
        direction TB
        DOC["📄 Gesamtes Dokument"] --> HS["MarkdownHeaderTextSplitter H1 → H4 Erkennung"]
        HS --> S1["Split 1 # Kapitel 1 Inhalt..."]
        HS --> S2["Split 2 ## Abschnitt 1.1 Inhalt..."]
        HS --> S3["Split 3 ## Abschnitt 1.2 Inhalt..."]
        HS --> S4["Split 4 ### Detail 1.2.1 Inhalt..."]
    end

    subgraph STUFE2["🔪 Stufe 2: Rekursiver Split"]
        direction TB
        S2 -->|"Zu lang? > 500 Tokens"| RS["RecursiveCharacterTextSplitter"]
        RS --> C1["Child 1 ~300 Tokens"]
        RS --> OV["◀── Overlap 40 Tokens ──▶"]
        RS --> C2["Child 2 ~250 Tokens"]
    end

    subgraph PARENT["📎 Parent-Context"]
        direction TB
        PC["parent_context = Gesamter Abschnitt 1.1"] -.-> C1
        PC -.-> C2
    end

    style STUFE1 fill:#1a1a40,stroke:#4ecdc4,color:#fff
    style STUFE2 fill:#1a1a40,stroke:#ff6b6b,color:#fff
    style PARENT fill:#1a1a40,stroke:#ffd93d,color:#fff
```

**Stufe 1 — Struktureller Split nach Überschriften:**

Das Modul `LangChain MarkdownHeaderTextSplitter` erkennt Markdown-Überschriften (H1 bis H4) und trennt den Text an diesen Grenzen. Jeder Abschnitt behält seine Überschriften-Hierarchie als Metadaten.

> Wichtig: Die Option `strip_headers=False` bewahrt die Überschriften im Text selbst — so hat das LLM beim Lesen eines Chunks immer den Kontext, wo der Text im Dokument steht.

**Stufe 2 — Rekursiver Split für Textlänge:**

Falls ein struktureller Abschnitt zu lang ist (über `max_tokens_per_chunk`, Standard: 500 Tokens), wird er durch den `RecursiveCharacterTextSplitter` weiter zerteilt:

- Versucht zuerst an `\n\n` (Absatzgrenzen) zu trennen
- Dann an `\n` (Zeilenumbrüche)
- Dann an Leerzeichen (` `)
- Als letztes zeichenweise

**Exakte Token-Zählung:** Um sicherzustellen, dass die Modelle (Embedding/LLM) nicht überlastet werden, verwendet das System automatisch den `transformers.AutoTokenizer` des konfigurierten Embedding-Modells. Die berechnete Länge entspricht somit exakt der vom Modell verstandenen Token-Anzahl.

Dabei wird ein **Overlap** von 40 Tokens beibehalten — der Anfang des nächsten Chunks enthält also die letzten 40 Tokens des vorherigen. Das verhindert, dass Informationen an Chunk-Grenzen verloren gehen.

#### Parent-Context-Mechanismus

Ein besonders wichtiger Aspekt: Jeder Teil-Chunk speichert den **Inhalt seines Eltern-Abschnitts** als `parent_context` in den Metadaten. Um zu verhindern, dass sehr große Kapitel das Token-Limit des LLM sprengen ("Prompt Bloat"), wird die Länge des Parent-Contexts auf maximal 2.000 Zeichen begrenzt (mit `... [TRUNCATED]` markiert):

```mermaid
flowchart TD
    PARENT["📄 Eltern-Abschnitt ## Deckungsbeitragsrechnung 700 Tokens"]
    PARENT --> CHILD1["🧩 Child-Chunk 1 300 Tokens"]
    PARENT --> CHILD2["🧩 Child-Chunk 2 250 Tokens"]
    PARENT -.->|"metadata.parent_context"| CHILD1
    PARENT -.->|"metadata.parent_context"| CHILD2

    CHILD1 -->|"Gefunden bei Suche"| RETRIEVAL["🔍 Retrieval"]
    RETRIEVAL -->|"Parent-Kontext ans LLM"| LLM["🤖 LLM erhält den gesamten Eltern-Abschnitt"]

    style PARENT fill:#2d3436,stroke:#00b894,color:#fff
    style CHILD1 fill:#2d3436,stroke:#74b9ff,color:#fff
    style CHILD2 fill:#2d3436,stroke:#74b9ff,color:#fff
    style LLM fill:#2d3436,stroke:#fd79a8,color:#fff
```

**Warum?** Beim Retrieval wird der kleine Child-Chunk gefunden (präziseres Matching), aber dem LLM wird der vollständige Parent-Kontext übergeben (mehr Information für die Antwort).

#### Ausgabe-Format eines Chunks

```python
{
    "header_text": "Kapitel 3 > Deckungsbeitragsrechnung",  # Überschriften-Pfad
    "header_level": 2,                                       # Tiefe (0-4)
    "content": "Der Text des Chunks...",                     # Eigentlicher Inhalt
    "source_filename": "Topsim Handbuch Markdown.md",       # Quelldatei
    "original_base_header": "Kapitel 3",                     # H1-Überschrift
    "metadata": {
        "parent_context": "Gesamter Abschnitt..."            # Eltern-Kontext
    }
}
```

### 4.4 Entity-Extraktion (`entity_extractor.py`)

```
Funktion: extract_entities(text) → List[str]
```

Dieses Modul extrahiert automatisch **Schlüsselbegriffe** (Entitäten) aus jedem Chunk. Es nutzt dafür Regex statt eines LLM-basierten Ansatzes — das ist deutlich schneller.

**Funktionsweise:**
1. Regex sucht nach Wörtern/Phrasen, die mit einem Großbuchstaben beginnen (inkl. Umlaute: Ä, Ö, Ü)
2. Zusammengesetzte Begriffe wie "Corporate Identity" werden als eine Entität erkannt
3. Deutsche Stoppwörter ("Der", "Die", "Und", "Wenn" etc.) werden gefiltert
4. Wörter mit weniger als 3 Zeichen werden ignoriert
5. Duplikate werden via `set()` entfernt

**Beispiel:**
```
Input:  "Die Deckungsbeitragsrechnung zeigt den Gewinn..."
Output: ["Deckungsbeitragsrechnung", "Gewinn"]
```

Die extrahierten Entitäten werden in den Chunk-Metadaten gespeichert und können beim Retrieval für **Entity-Boosting** in der Volltext-Suche verwendet werden.

---

## 5. Phase 2 — Embedding-Generierung

### Was sind Embeddings?

Ein **Embedding** ist ein numerischer Vektor (z.B. eine Liste von 1024 Zahlen), der die semantische Bedeutung eines Textes repräsentiert. Texte mit ähnlicher Bedeutung haben ähnliche Vektoren — auch wenn sie unterschiedlich formuliert sind:

```mermaid
flowchart LR
    subgraph INPUT["Eingabetexte"]
        T1["Wie berechnet man den Gewinn?"]
        T2["Gewinnberechnung Formel"]
        T3["Was gibt es zum Abendessen?"]
    end

    subgraph MODEL["🧠 Embedding-Modell"]
        EM["SentenceTransformer Qwen3-Embedding-0.6B"]
    end

    subgraph VECTORS["Vektoren im Raum"]
        V1["[0.23, -0.14, 0.87, ...]"]
        V2["[0.25, -0.12, 0.85, ...]"]
        V3["[-0.55, 0.77, -0.23, ...]"]
        V1 <-.->|"✅ Cosine: 0.98 Hohe Ähnlichkeit!"| V2
        V1 <-.->|"❌ Cosine: 0.12 Keine Ähnlichkeit"| V3
    end

    T1 --> EM
    T2 --> EM
    T3 --> EM
    EM --> V1
    EM --> V2
    EM --> V3

    style V1 fill:#2d3436,stroke:#00b894,color:#dfe6e9
    style V2 fill:#2d3436,stroke:#00b894,color:#dfe6e9
    style V3 fill:#2d3436,stroke:#d63031,color:#dfe6e9
```

### Dokument-Embeddings (`embedding_generator.py`)

```
Funktion: generate_embeddings_for_corpus(model, text_corpus, ...) → np.ndarray
```

Dieses Modul erzeugt Embeddings für alle Chunks des Handbuchs. Es unterstützt nun drei Betriebsmodi:

**Modus 1 — Modelle mit eingebauten Prompts (z.B. Qwen3-Embedding):**

Moderne Embedding-Modelle wie `Qwen3-Embedding-0.6B` haben **integrierte Prompt-Vorlagen**. Die Erkennung erfolgt automatisch:

```python
if hasattr(model, 'prompts') and model.prompts:
    # Kein manuelles Prefix nötig — Modell weiß, wie Dokumente zu kodieren sind
```

Diese Modelle unterscheiden intern zwischen "So kodiere ich eine Suchanfrage" und "So kodiere ich ein Dokument" — ohne dass der Entwickler manuell Prefixe setzen muss.

**Modus 2 — Legacy-Modelle (z.B. E5, EmbeddingGemma):**

Ältere Modelle benötigen ein manuelles Text-Prefix. Dieses wird aus `prompts/embedding_prompt.txt` geladen und jedem Dokument vorangestellt. Falls die Datei leer ist (wie aktuell), wird kein Prefix verwendet.

**Modus 3 — Ollama API Backend (GGUF-Format):**

Benutzer können Embedding-Modelle über den Ollama-Server ansteuern, indem sie in der `models_config.yaml` das Präfix `ollama:` hinzufügen (z.B. `ollama:qwen:0.5b`). Dies ermöglicht es, stark komprimierte GGUF-Modelle parallel zum LLM zu betreiben, wodurch enorme VRAM-Einsparungen im Vergleich zu nativen SentenceTransformers-Modellen erzielt werden. Die Generierung läuft dann nicht über die lokale GPU direkt in Python, sondern wird über HTTP (`/api/embed`) an den Ollama-Dienst delegiert.

### Query-Embeddings (`retriever.py` → `embed_query`)

```
Funktion: embed_query(model, query_text, query_prefix, ...) → np.ndarray
```

Beim Einbetten einer Benutzer-Anfrage gelten andere Regeln als bei Dokumenten:

- **Qwen3/Moderne Modelle:** `model.encode(query, prompt_name="query")` — das Modell verwendet seinen internen "Query"-Prompt
- **Legacy-Modelle:** `model.encode("query: " + query)` — manueller Prefix aus `query_prefix`-Einstellung

Die automatische Erkennung stellt sicher, dass beim Modellwechsel kein Code angepasst werden muss.

---

## 6. Phase 3 — Datenbank & Speicherung

### LanceDB als Vektordatenbank

Das Projekt verwendet **LanceDB** — eine schlanke, dateibasierte Vektordatenbank. Anders als z.B. Pinecone oder Weaviate läuft LanceDB komplett lokal ohne Server. Die Daten werden im `database/`-Ordner als `.lance`-Dateien gespeichert.

### Tabellen-Erstellung (`database_manager.py`)

```
Funktion: create_and_populate_lancedb_table(chunks_with_embeddings, db_path, table_name, ...) → Table
```

Der gesamte Datenbank-Aufbau läuft in einer klar definierten Pipeline ab:

```mermaid
flowchart TD
    subgraph PREP["📦 Schritt 1: Daten vorbereiten"]
        CH["Chunks mit Embeddings"] --> FLAT["Flache Dictionaries vector, text, source_filename, header_text, parent_context"]
    end

    subgraph CREATE["💾 Schritt 2: Tabelle erstellen"]
        FLAT --> LANCE["db.create_table() mode=overwrite"]
        LANCE --> VIDX["🎯 Vektor-Index automatisch erstellt"]
    end

    subgraph FTS["🔤 Schritt 3: FTS-Index"]
        VIDX --> FTSI["table.create_fts_index Tantivy Engine"]
    end

    subgraph MANIFEST["📋 Schritt 4: Manifest"]
        FTSI --> JSON["{tabelle}_sources.json Quelldateien dokumentieren"]
    end

    JSON --> DONE["✅ Datenbank bereit Hybrid-Suche möglich"]

    style PREP fill:#1e3a5f,stroke:#4ecdc4,color:#fff
    style CREATE fill:#1e3a5f,stroke:#a29bfe,color:#fff
    style FTS fill:#1e3a5f,stroke:#fd79a8,color:#fff
    style MANIFEST fill:#1e3a5f,stroke:#ffeaa7,color:#fff
```

**Schritt 1 — Daten vorbereiten:** Jeder Chunk wird in ein flaches Dictionary transformiert.  
*Performance-Boost:* Dank **Global GPU Batching** werden vorher alle Chunks aller Dateien gesammelt und in einem riesigen Array an das Embedding-Modell übergeben, um die GPU-Auslastung zu maximieren.

```python
{
    "vector":              [0.23, -0.14, ...],  # Embedding-Vektor
    "text":                "Inhalt des Chunks",  # Suchbarer Text
    "source_filename":     "Handbuch.md",
    "header_text":         "Kapitel 3 > Abschnitt",
    "original_base_header":"Kapitel 3",
    "header_level":        2,
    "parent_context":      "Vollständiger Abschnitt..."
}
```

**Schritt 2 — Tabelle erstellen:** LanceDB erzeugt automatisch einen **Vektor-Index** (IVF-PQ oder Flat, je nach Datenmenge).

**Schritt 3 — FTS-Index:** Zusätzlich wird ein **Tantivy-basierter Volltext-Index** auf der `text`-Spalte erstellt — Kernbestandteil der Hybrid-Suche.

**Schritt 4 — Quellen-Manifest:** Eine `{table_name}_sources.json` dokumentiert, welche Dateien eingeflossen sind.

### Tabellenbenennungskonvention

Tabellennamen werden automatisch aus dem Embedding-Modellnamen abgeleitet:
```
Modell: Qwen/Qwen3-Embedding-0.6B  →  Tabelle: Qwen_Qwen3-Embedding-0_6B
```

Falls eine Tabelle mit diesem Namen existiert, wird ein Zähler angehängt (`_1`, `_2`, ...) — es sei denn, `force_rebuild` ist aktiv.

### Datenbankverbindung

```
Funktion: establish_connection(db_path, table_name) → Table | None
```

Beim normalen Start (ohne Rebuild) wird einfach die bestehende Tabelle geöffnet. Die Verbindung wird über Streamlit's `@st.cache_resource` gecacht.

---

## 7. Phase 4 — Abfrage & Retrieval

Wenn ein Benutzer eine Frage stellt, beginnt die Retrieval-Phase. Sie wird von `controller.py` → `get_bot_response()` orchestriert.

### 7.1 Context-Condenser (optional)

```
Funktion: condense_query(user_query, chat_history) → str
```

**Problem:** Ohne Gesprächsgedächtnis versteht der Chatbot keine Folge-Fragen.

```mermaid
flowchart LR
    subgraph OHNE["❌ Ohne Condenser"]
        direction TB
        Q1["Was ist der Deckungsbeitrag?"] -->|"✅"| A1["Antwort..."]
        Q2["Und wie berechnet man ihn?"] -->|"❓ ihn = ?"| FAIL["🚫 Kontext fehlt"]
    end

    subgraph MIT["✅ Mit Condenser"]
        direction TB
        Q3["Und wie berechnet man ihn?"] --> COND["🧠 Context-Condenser"]
        COND -->|"Umformuliert"| Q4["Wie berechnet man den Deckungsbeitrag?"]
        Q4 -->|"✅"| A2["Präzise Antwort"]
    end

    style OHNE fill:#2d1b1b,stroke:#e74c3c,color:#fff
    style MIT fill:#1b2d1b,stroke:#2ecc71,color:#fff
```

**Funktionsweise:**
1. Die letzten 6 Nachrichten (3 Gesprächsrunden) werden als Chat-Verlauf formatiert
2. Assistenten-Antworten werden auf 200 Zeichen gekürzt (Quellen-Footer werden entfernt)
3. Der `condenser_prompt.txt` wird mit Verlauf und aktueller Frage befüllt
4. Das LLM wird im Nicht-Streaming-Modus mit `temperature=0` aufgerufen (deterministisch)
5. Falls das LLM einen Fehler wirft oder eine leere Antwort liefert → Original-Frage wird verwendet

**Wichtig:** Die umformulierte Frage (`search_query`) wird für die Suche verwendet, aber die **Original-Frage** wird dem LLM für die Antwort übergeben. So kann das LLM die natürliche Formulierung beibehalten.

### 7.2 Query Expansion (HyDE) — Optional

```
Funktion: generate_hypothetical_answer(user_query) → str
```

**Advanced Query Expansion (HyDE)** (Hypothetical Document Embeddings) ist ein Konzept zur drastischen Verbesserung der Suchgenauigkeit (Recall). Anstatt eine oft sehr kurze, vokabulararme Benutzerfrage (`"Was ist der ROI?"`) direkt einzubetten, wird das LLM angewiesen, eine **theoretische, fundierte Handbuch-Antwort** auf diese Frage zu halluzinieren (auch wenn die Fakten leicht abweichen können). 

Diese Halluzination steckt voller relevanter Fachbegriffe, Satzstrukturen und Terminologien, nach denen in der Datenbank gesucht werden kann. Vektordatenbanken sind mathematisch darauf optimiert, Dokumente an andere inhaltlich dichte Dokumente anzugleichen.

**Dediziertes HyDE-Modell (`hyde_model_name`):**
Da die HyDE-Halluzination nicht perfekt faktisch sein muss, kann über die Konfiguration ein dediziertes, viel **kleineres und schnelleres** Modell (wie `gemma:2b` statt `gemma3:4b`) exklusiv für diesen Schritt definiert werden. 
*Hinweis:* Wenn ausreichend VRAM (RAM der Grafikkarte) vorhanden ist, können beide Modelle gleichzeitig im Speicher verbleiben, was die Suchgeschwindigkeit drastisch erhöht. Reicht der VRAM nicht aus, kommt es zu einem kontinuierlichen *Model Swapping* (Modelle werden per Festplatte ausgetauscht), was die Ausführung massiv verlangsamt. In diesem Fall sollte einfach das Haupt-LLM wiederverwendet werden (Wert leer lassen).

Die halluzinierte Antwort wird an die modifizierte Originalfrage (*search_query*) als Pipeline-Anhang übergeben: `expanded_search_text = search_query + \n\n + hypothetical_answer`. 

> **Wichtig für Hybrid-Suche:** Die Entity-Extraktion für den Volltext-Index läuft **NUR** über die Original-Frage. Dadurch wird verhindert, dass halluzinierte Wörter die exakte Schlagwortsuche überwuchern, während die dichte Semantik der Halluzination exklusiv von der Vektorsuche genutzt werden kann.

### 7.3 Query-Embedding

Die (ggf. umformulierte Frage UND halluzinierte Antwort) wird in einen Vektor umgewandelt:

```python
query_embedding = embed_query(model=embedding_model, query_text=expanded_search_text)
```

Dieser Vektor repräsentiert die semantische Bedeutung der Frage und wird für den Vergleich mit den gespeicherten Dokumenten-Vektoren verwendet.

### 7.3 Hybrid-Retrieval (`retriever.py`)

```
Funktion: query_vector_store(table, query_text, query_embedding, top_k, ...) → List[Dict]
```

Das Retrieval kombiniert zwei Suchmethoden zu einer **Hybrid-Suche**:

```mermaid
flowchart TD
    QUERY["❓ Suchanfrage"] --> ENT["🏷️ Entity-Extraktion"]
    ENT --> BOOST["Boosted Query: Original + Entitäten"]

    BOOST --> VS["🔮 Vektorsuche Semantische Ähnlichkeit"]
    BOOST --> FTS["🔤 Volltext-Suche Exakte Keywords"]

    VS --> |"Rang-Liste A"| RRF
    FTS --> |"Rang-Liste B"| RRF

    RRF["⚡ RRF Reciprocal Rank Fusion"] --> MERGED["📊 Fusionierte Ergebnisliste Top 15 Chunks"]

    MERGED --> DEDUP["🔄 Deduplizierung Parent-Context Hash"]
    DEDUP --> FINAL["✅ Finale Kandidaten"]

    style VS fill:#1e3a5f,stroke:#00b894,color:#fff
    style FTS fill:#1e3a5f,stroke:#e17055,color:#fff
    style RRF fill:#2d3436,stroke:#ffeaa7,color:#fff
```

#### Vektorsuche (semantisch)

Findet Chunks, deren Embedding-Vektor dem Query-Vektor am ähnlichsten ist. Funktioniert auch bei Umformulierungen:
```
"Wie erhöht man den Umsatz?" → findet auch "Umsatzsteigerung durch Marketingmaßnahmen"
```

#### Volltext-Suche (FTS / Keyword)

Findet Chunks, die die exakten Wörter der Anfrage enthalten. Die Volltextsuche wird programmatisch so konstruiert, dass Entitäten massiv bevorzugt werden.

#### Reciprocal Rank Fusion (RRF)

LanceDB's `query_type="hybrid"` kombiniert beide Suchergebnisse mittels **RRF** — einem Algorithmus, der die Ränge beider Listen verschmilzt. Ein Dokument, das in beiden Suchen weit oben steht, erhält den höchsten kombinierten Score.

#### Entity-Boosting (Tantivy Syntax)

Falls die Hybrid-Suche aktiviert ist, generiert das System eine spezielle **Tantivy FTS Query**, in der extrahierte Fachbegriffe mathematisch gewichtet ('geboostet') werden:
```
Original-Query: "Was ist der Deckungsbeitrag?"
Entitäten:      ["Deckungsbeitrag"]
Tantivy Query:  "Was ist der Deckungsbeitrag? "Deckungsbeitrag"^2.0"
```

Dies zwingt die Volltextsuche dazu, Dokumente extrem abzuwerten, denen dieses spezifische Keyword fehlt.

> **Wichtig:** Vector Search und FTS Search erhalten **getrennte Strings**. Die Vektorsuche erhält nur den sauberen Satz (für pure Semantik), während die FTS-Maschine die Boost-Syntax verarbeitet.

#### Ergebnis-Verarbeitung

Für jedes Ergebnis wird:
1. Der `parent_context` bevorzugt (vollständiger Abschnitt, mehr Kontext fürs LLM)
2. Falls kein `parent_context` existiert → der `text` (Child-Chunk) wird verwendet
3. **Duplikat-Erkennung**: Chunks mit identischem Parent-Kontext werden dedupliziert. Um CPU-Zyklen und RAM beim Hashen von potenziell 2.000 langen Strings zu sparen, wird eine kompakte Signatur (`parent_ctx[:100] + len(parent_ctx)`) für das Hashing generiert.

#### Fallback-Logik & Trennung der Suchstrategien

Vector Search und FTS Search erhalten beim Aufruf **strikt getrennte Strings**: Die Vektorsuche erhält den erweiterten Text (inkl. HyDE-Erweiterungen), während die FTS-Maschine ausschließlich die originäre Benutzeranfrage erhält, um Keyword-Präzision zu gewährleisten.

Falls die Hybrid-Suche fehlschlägt (z.B. FTS-Index beschädigt oder Syntax-Fehler), wird **kein** stiller Fallback mehr auf eine reine Vektorsuche durchgeführt. Stattdessen wird ein expliziter `[FEHLER]` im Log protokolliert. So werden Konfigurationsfehler oder defekte Tantivy-Indices nicht verschleiert.

---

## 8. Phase 5 — Reranking & Filterung

### Was ist Reranking?

Die initiale Retrieval-Phase liefert z.B. 15 potentiell relevante Chunks. Aber nicht alle sind wirklich relevant — und die Reihenfolge ist nicht unbedingt optimal.

Ein **Reranker** ist ein separates KI-Modell (CrossEncoder), das jedes Ergebnis **im Kontext der Original-Frage** bewertet. Es versteht den semantischen Zusammenhang zwischen Frage und Antwort besser als die reine Vektor-Ähnlichkeit.

### CrossEncoder vs. Bi-Encoder

| Eigenschaft | Bi-Encoder (Embedding) | CrossEncoder (Reranker) |
|-------------|----------------------|------------------------|
| Arbeitsweise | Frage und Dokument getrennt kodieren, dann vergleichen | Frage und Dokument gemeinsam analysieren |
| Geschwindigkeit | Sehr schnell (Vektormultiplikation) | Langsam (vollständige Attention) |
| Genauigkeit | Gut | Sehr gut |
| Einsatz | Abruf von 1000en Dokumenten | Neubewertung von 10-20 Kandidaten |

### Reranking-Pipeline (`reranker.py`)

```
Funktion: gap_based_rerank_and_filter(query, docs, model, ...) → List[Dict]
```

```mermaid
flowchart TD
    INPUT["📥 15 Kandidaten aus Hybrid-Retrieval"] --> SCORE

    subgraph SCORE["Schritt 1: CrossEncoder Scoring"]
        PAIRS["Paare bilden: Query × Dokument"] --> CE["🧠 CrossEncoder reranker_model.predict()"]
        CE --> RAW["Rohe Logits: 3.2, 2.9, 2.1, 1.8, -1.5, -2.0, -3.1"]
    end

    RAW --> ACT

    subgraph ACT["Schritt 2: Sigmoid-Aktivierung"]
        SIGMOID["0.0 – 1.0 Skalierung Absolute Wahrscheinlichkeit"]
    end

    ACT --> THRESH

    subgraph THRESH["Schritt 3: Score-Threshold"]
        CUT1["Score >= 0.003? Sonst: Verworfen"]
    end

    THRESH --> GAP

    subgraph GAP["Schritt 4: Gap-Detection"]
        direction LR
        S1["0.95"] ~~~ S2["0.92"] ~~~ S3["0.88"] ~~~ S4["0.85"]
        S4 -.-|"✂️ GAP: Δ = 0.54"| S5["0.31"]
        S5 ~~~ S6["0.28"] ~~~ S7["0.15"]
    end

    GAP --> OUT["✅ Top 4 Dokumente an LLM übergeben"]

    style SCORE fill:#1e3a5f,stroke:#74b9ff,color:#fff
    style ACT fill:#1e3a5f,stroke:#a29bfe,color:#fff
    style THRESH fill:#1e3a5f,stroke:#ffeaa7,color:#fff
    style GAP fill:#2d1b1b,stroke:#e74c3c,color:#fff
```

#### Schritt 1 — Scoring

Der CrossEncoder bewertet jedes Dokument-Anfrage-Paar:
```python
sentence_pairs = [["Was ist Deckungsbeitrag?", "Der Deckungsbeitrag ist..."],
                  ["Was ist Deckungsbeitrag?", "Marketingstrategien im..."]]
scores = reranker_model.predict(sentence_pairs)
```

**Wichtig:** Für das Scoring wird der **Child-Text** (der kleine, präzise Chunk) verwendet — nicht der Parent-Kontext. Der Parent-Kontext kann zu breit sein (z.B. ein ganzes Inhaltsverzeichnis) und würde das Scoring verfälschen.

#### Schritt 2 — Sigmoid-Aktivierung

Die rohen CrossEncoder-Scores (Logits) werden mittels einer Sigmoid-Funktion auf den Bereich 0.0–1.0 skaliert:

```python
scores = 1.0 / (1.0 + np.exp(-raw_scores))
```

Dadurch werden die Logits in absolute Wahrscheinlichkeiten umgewandelt. Dies ist entscheidend, um den anschließenden **absoluten Threshold** objektiv anzuwenden, da die Scores nicht mehr davon abhängen, was der maximale/minimale Score der Ergebnisse im aktuellen Batch war (wie es bei einer schlichten Min-Max-Normalisierung der Fall wäre).

#### Schritt 3 — Absoluter Score-Threshold

Alle Dokumente unterhalb eines Mindest-Scores (Standard: `0.3%`) werden aussortiert. Falls dadurch gar kein Dokument übrig bleibt, wird als Fallback das beste Ergebnis behalten.

#### Schritt 4 — Gap-Detection

Der intelligenteste Teil des Filters: Er erkennt **signifikante Relevanzstufen** in den Scores.

**Algorithmus:**
1. Berechne **Deltas** (Differenz zwischen aufeinanderfolgenden Scores)
2. Berechne den **Median** aller Deltas (= "normaler" Abfall)
3. **Gap-Threshold** = das Maximum aus `gap_detection_factor` (Konfiguration) und `3× Median`
  - *Hinweis: Selbst bei Batches mit sehr geringer Varianz, bei denen `median` extrem nah an 0 ist, schützt der absolute Threshold vor dem Abschneiden an zufälligem Rauschen.*
4. Die erste Stelle, an der ein Delta den Threshold überschreitet, markiert den Cutoff
5. Ergebnisse werden auf `[min_chunks, max_chunks]` begrenzt

---

## 9. Phase 6 — Antwortgenerierung (LLM)

### 9.1 GraphRAG Light — Glossar-Injection (`graph_rag.py`)

**Vor** der LLM-Generierung wird geprüft, ob in der Frage oder den gefundenen Texten **Glossar-Begriffe** vorkommen.

```
Funktion: inject_graph_context(query, retrieved_text) → str
```

```mermaid
flowchart LR
    subgraph INPUT["Eingabe"]
        Q["❓ Benutzerfrage"]
        RT["📄 Gefundene Texte"]
    end

    subgraph GLOSSAR["📚 Glossar-Abgleich"]
        direction TB
        JSON[("glossary.json • Aliase • Definitionen")]
        JSON --> REGEX["Flex-Regex: Deckungsbeitragsrechn\\w*"]
        REGEX --> MATCH{"Match gefunden?"}
    end

    subgraph ERGEBNIS["Injection"]
        DEF["GLOSSARY CONTEXT **Deckungsbeitrag**: Differenz zwischen..."]
    end

    Q --> GLOSSAR
    RT --> GLOSSAR
    MATCH -->|"✅ Ja"| DEF
    MATCH -->|"❌ Nein"| SKIP["Kein Glossar- Kontext"]
    DEF --> LLM["🤖 LLM erhält Glossar + Frage"]

    style GLOSSAR fill:#1e3a5f,stroke:#ffeaa7,color:#fff
    style ERGEBNIS fill:#1b2d1b,stroke:#00b894,color:#fff
```

Das Glossar (`prompts/glossary.json`) enthält Fachbegriffe mit Definitionen und Alias-Namen:
```json
{
    "alias": ["Deckungsbeitragsrechnung", "Deckungsbeitrag", "DB"],
    "definition": "Differenz zwischen Umsatz und variablen Kosten..."
}
```

#### Fuzzy-Matching für deutsche Grammatik

Da deutsche Wörter dekliniert/flektiert werden, sucht das System nicht exakt nach dem Glossar-Eintrag, sondern baut einen **flexiblen Regex**:

```
"Deckungsbeitragsrechnung" → regex: \bdeckungsbeitragsrechn\w*
```

Dieser Pattern matcht "Deckungsbeitragsrechnung", "Deckungsbeitragsrechnungen", etc.

Bei kurzen Wörtern (≤ 4 Zeichen) wird weniger gekürzt, um Falsch-Positive zu vermeiden.

#### Injection-Ergebnis

Gefundene Begriffe werden als spezieller Kontext-Block vor die Benutzerfrage gesetzt:

```
[GLOSSARY / KNOWLEDGE GRAPH CONTEXT]
**Deckungsbeitragsrechnung**: Differenz zwischen Umsatz und variablen Kosten...

Wie berechnet man den Deckungsbeitrag?
```

### 9.2 LLM-Antwortgenerierung (`llm_answer_generator.py`)

```
Funktion: generate_llm_answer(user_query, retrieved_chunks) → (Generator, CitationMap)
```

#### Kontext-Formatierung

Alle finalen Chunks werden in einen strukturierten Text formatiert:

```
[Source ID: 1]
  Quelldatei: Topsim Handbuch Markdown.md
  Spezifische Überschrift: Kapitel 3 > Deckungsbeitragsrechnung
  Inhalt: Die Deckungsbeitragsrechnung zeigt...

  [...] Weitere Inhalte aus dem gleichen Kapitel...
---
[Source ID: 2]
  Quelldatei: Topsim Handbuch Markdown.md
  ...
```

**Chunk Concatenation (Header-Gruppierung):** Chunks, die exakt dieselbe `Source ID` (Dateiname + Unterüberschrift) teilen, werden vor der Übergabe an das LLM physisch zu einem Block mit `[...]` Trennern aggregiert. Dies spart Overhead-Tokens und bündelt den Fokus des Sprachmodells.

#### Token-Aware Context Window Trimming

Bevor die Nachrichten an das LLM gesendet werden, läuft eine exakte **Token-Zählung** mittels `AutoTokenizer`, um *Out-Of-Memory* Crashes oder Kontext-Verlust bei langen Konversationen zu verhindern.

Das System limitiert die Eingabe dynamisch über den konfigurierbaren Parameter `max_context_window` (z.B. 8192 Tokens in `config.yaml`), um *Out-Of-Memory* Crashes oder Kontext-Verlust bei langen Konversationen zu verhindern. Davon zieht es zunächst die Tokens für den essenziellen System-Prompt, die neu extrahierten Handbuch-Chunks und die User-Frage ab. 
Anschließend loopt der Generator **rückwärts** durch die Chat-Historie und hängt an die Pipeline nur so viele alte Nachrichten an, wie in das verbleibende Token-Budget passen. Überschreitet eine alte Nachricht das Limit, wird das Einfügen asymmetrisch hart abgebrochen.

#### LLM-Aufruf (Streaming)

Der Ollama-Client wird über den `ModelManager` abgerufen. Die dynamisch (Token-Aware) zusammengebaute Nachrichten-Kette sieht dann so aus:

```python
messages = [
    {"role": "system",    "content": system_prompt},           # (Fixes Budget)
    {"role": "user",      "content": aeltere_frage},           # (Dynamisch nach Token-Limit)
    {"role": "assistant", "content": aeltere_antwort},         # (Dynamisch nach Token-Limit)
    # ...weitere alte Nachrichten, wenn das Limit es zulässt
    {"role": "user",      "content": neuer_kontext + frage}    # (Fixes Budget)
]
```

**Streaming:** Die Antwort wird Token für Token generiert und zurückgegeben — sichtbar im UI als "tippender" Text mit blinkendem Cursor (`▌`).

#### System-Prompt

Der System-Prompt (`prompts/system_prompt.txt`) instruiert das LLM:
- Nur auf Basis der bereitgestellten Kontext-Schnipsel zu antworten
- Quellen mit `[Source ID: X]` zu zitieren
- Glossar-Definitionen aktiv zu nutzen
- Bei fehlender Information ehrlich "Ich weiß nicht" zu sagen
- Aber auch Teilantworten zu liefern, wenn der Kontext indirekt relevant ist

### 9.3 Quellenformatierung

Die `CitationMap` (Zuordnung `Source-ID → Dateiname + Überschrift`) wird in eine lesbare Quellenliste formatiert:

```markdown
- [1] **Handbuch.md** (*Deckungsbeitragsrechnung*)
- [2] **Handbuch.md** (*Marketingstrategien*)
```

Diese wird unterhalb der Antwort angezeigt (sofern "Quellen anzeigen" aktiviert ist).


---

## 10. Zusatzmodule

### 10.1 Model-Manager (`model_manager.py`)

Der `ModelManager` ist ein **Singleton** — es existiert genau eine Instanz, die alle Modelle verwaltet. Er stellt sicher, dass:
- Modelle nur einmal geladen werden
- Alle Module auf dieselbe Modell-Instanz zugreifen
- Ressourcen (VRAM) korrekt freigegeben werden können

**RAM-Cache-Funktion:** Bei aktiviertem RAM-Cache wird die Umgebungsvariable `OLLAMA_KEEP_ALIVE=-1` gesetzt. Dies weist Ollama an, das LLM dauerhaft im VRAM zu behalten.
**Robust VRAM Cleanup:** Beim "Purge" (z.B. während des Datenbank-Rebuilds) sorgt ein dedizierter Bereinigungsmechanismus für echte GPU-Freigabe. Das Ausladen von Ollama erfolgt asynchron in einem Background-Thread (mit 2s Timeout), damit die Benutzeroberfläche nicht blockiert. Alle Torch-Tensoren der Embedding/Reranker-Modelle werden explizit auf die `.cpu()` verschoben, bevor die Variablen gelöscht werden, gefolgt von rigorosen `gc.collect()`, `torch.cuda.empty_cache()` und `torch.cuda.ipc_collect()` Aufrufen.

### 10.2 Chat-Manager (`chat_manager.py`)

Verwaltet das Speichern und Laden von Chat-Verläufen:
- Chats werden als JSON-Dateien in `saved_chats/` gespeichert
- Format: `{Timestamp}_{Name}.json`
- Enthält: Name, Erstellungsdatum, Nachrichtenliste
- Automatische Bereinigung ungültiger Dateinamen

### 10.3 GPU-Erkennung (`load_gpu.py`)

Erkennt die verfügbare GPU:
- **NVIDIA:** `torch.cuda.is_available()` → `device = "cuda"`
- **AMD (ROCm):** Ebenfalls via `torch.cuda.is_available()` bei installiertem ROCm-PyTorch. Erkennung über Gerätenamen ("AMD" oder "Radeon")
- **CPU:** Fallback wenn keine GPU erkannt

### 10.4 Sidebar (`sidebar.py`)

Die Sidebar enthält:
- **Toggles:** Hybrid-Suche, Reranker, Gedächtnis, RAM-Cache (mit sofortiger Konfigurationsspeicherung)
- **Slider:** Retrieval Top-K, Temperatur, Max-Tokens
- **Buttons:** Neuer Chat, Restart, Zustand ausgeben, Beenden
- **Datenbank-Tab:** Anzeige aller Tabellen, Rebuild-Funktion, Löschen einzelner Tabellen
- **Modell-Übersicht:** Zeigt aktive Modelle, GPU-Status, Datenbank-Informationen

---

## 11. Konfiguration

### `config/config.yaml` — Hauptkonfiguration

```yaml
prompts:
  glossary_path: prompts/glossary.json            # Pfad zum Glossar
  system_prompt_path: prompts/system_prompt.txt    # LLM System-Prompt
  embedding_prompt_path: prompts/embedding_prompt.txt  # Optionaler Dokument-Prefix
  condenser_prompt_path: prompts/condenser_prompt.txt  # Condenser-Prompt
  hyde_prompt_path: prompts/hyde_prompt.txt            # Query-Expansion-Prompt

database:
  persist_path: database                           # LanceDB-Verzeichnis
  collection_name: Qwen_Qwen3-Embedding-0_6B      # Aktive Tabelle
  force_rebuild: false                             # true = Tabelle beim Start neu aufbauen

processing:
  max_tokens_per_chunk: 500     # Maximale Chunk-Größe (Token)
  min_tokens_per_chunk: 20      # Minimale Chunk-Größe
  enable_entity_extraction: true # Entitäten aus Chunks extrahieren

pipeline:
  show_sources: true             # Quellenangabe unter Antworten anzeigen
  use_reranker: true             # CrossEncoder-Reranking aktivieren
  retrieval_top_k: 15            # Anzahl der initial abgerufenen Chunks
  min_chunks_to_llm: 1           # Mindestens X Chunks ans LLM
  max_chunks_to_llm: 5           # Höchstens X Chunks ans LLM
  min_absolute_score_threshold: 0.003  # Absoluter Mindest-Reranking-Score
  min_chunks_for_gap_detection: 4      # Ab wann Gap-Detection greift
  gap_detection_factor: 0.1            # Schwelle für signifikante Lücke
  small_epsilon: 1.0e-05              # Numerische Toleranz
  enable_hybrid_retrieval: true        # FTS + Vektor kombinieren
  enable_query_expansion: false        # HyDE-Halluzination vor Retrieval anwenden
  hyde_model_name: ""                  # Optional: Spezielles (kleines) Modell nur für HyDE
  temperature: 0.2                     # LLM-Kreativität (0 = strikt, 1 = kreativ)
  max_tokens: 2048                     # Maximale Antwortlänge
  enable_conversation_memory: false    # Folge-Fragen-Kontextualisierung
  enable_ram_cache: false              # LLM im VRAM am Leben halten
  enable_ram_cache: false              # LLM dauerhaft im VRAM halten
```

### `config/models_config.yaml` — Modell-Definitionen

```yaml
utility_models:
  - "BAAI/bge-reranker-v2-m3"           # Reranker (CrossEncoder)
  - "Qwen/Qwen3-Embedding-0.6B"        # Embedding-Modell

llm_models:
  - "gemma3:4b"                          # Standard-LLM (Ollama)
```

### Einstellungsvalidierung (`settings.py`)

Alle Konfigurationswerte werden beim Laden durch **Pydantic-Modelle** validiert. Ungültige Werte (z.B. negative Zahlen für `max_tokens_per_chunk`) werden sofort zurückgewiesen. Die `AppSettings`-Klasse gruppiert alle Teilkonfigurationen:

```
AppSettings
├── PromptsConfig     (Pfade zu Prompt-Dateien)
├── DatabaseConfig    (Datenbank-Einstellungen)
├── ProcessingConfig  (Chunking-Parameter)
├── PipelineConfig    (Retrieval- & LLM-Parameter)
└── ModelSelection    (Modell-Namen & URLs)
```

---

## 12. Modelle & Hardware

### Verwendete KI-Modelle

| Modell | Typ | Aufgabe | VRAM | Anbieter |
|--------|-----|---------|------|----------|
| `gemma3:4b` | Sprachmodell (LLM) | Antworten generieren | ~3.5 GB | Google (via Ollama) |
| `Qwen/Qwen3-Embedding-0.6B` | Embedding-Modell | Texte in Vektoren umwandeln | ~1.2 GB | Alibaba (via SentenceTransformers) |
| `BAAI/bge-reranker-v2-m3` | CrossEncoder (Reranker) | Ergebnisse neu bewerten | ~2.3 GB | BAAI (via SentenceTransformers) |

### Hardware-Unterstützung

| GPU-Typ | Framework | Installationsbefehl |
|---------|-----------|-------------------|
| NVIDIA (CUDA) | PyTorch + CUDA 12.4 | `pip install torch --index-url .../cu124` |
| AMD (ROCm) | PyTorch + ROCm 6.2.4 | `pip install torch --index-url .../rocm6.2.4` |
| Keine GPU (CPU) | PyTorch CPU | `pip install torch --index-url .../cpu` |

**Ollama** unterstützt sowohl NVIDIA als auch AMD GPUs nativ — die GPU-Erkennung erfolgt automatisch.

### Installationsvorgang (`install.bat`)

1. Prüft ob Ollama und Python installiert sind
2. Erstellt eine virtuelle Python-Umgebung (`venv/`)
3. Fragt die GPU-Art ab (NVIDIA / AMD / CPU)
4. Installiert das passende PyTorch
5. Installiert alle weiteren Abhängigkeiten aus `requirements.txt`
6. Optional: Lädt alle KI-Modelle herunter (`download_models.py`)
7. Markiert Setup als abgeschlossen (`.setup_done`)

---

> **Autor:** Pero Juric | **Letzte Aktualisierung:** Februar 2026
