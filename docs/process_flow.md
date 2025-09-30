# MusicGN — Mermaid Diagrams

GitHub renders Mermaid diagrams directly in Markdown. Just open this file on GitHub to see the diagrams.

Local preview options (VS Code):
- Install the "Markdown Preview Mermaid Support" extension (bierner.markdown-mermaid), then open the Markdown preview.
- Or use "Markdown Preview Enhanced" (shd101wyy.markdown-preview-enhanced) which also supports Mermaid.

## System overview

```mermaid
flowchart TD
  A[User (UI/CLI)] --> B[Flask API: src/web/app.py]
  B <--> C[DualMusicGenerator: src/models]
  C --> D[Saved Models: models/saved_models]
  B --> E[Audio/MIDI utils: src/utils]

  subgraph Training
    T1[Raw MIDI: data/midi_files] --> T2[MidiProcessor]
    T2 --> T3[MusicDataLoader]
    T3 --> T4[LSTM/GRU train: src/models/lstm_model.py]
    T3 --> T5[Transformer train: train_new_transformer.py]
    T4 --> T6[Save .h5 + mappings]
    T5 --> T7[Save .keras + mappings]
  end

  subgraph Inference
    B --> I1[/api/generate]
    I1 --> C
    C --> I2[generate_sequence]
    I2 --> I3[write MIDI]
    I3 --> I4[outputs/generated_*]
  end
```

## Web UI flow

```mermaid
sequenceDiagram
  autonumber
  participant U as User (Browser)
  participant W as Flask Web (app.py)
  participant G as DualMusicGenerator
  participant F as File System

  U->>W: GET /
  W-->>U: Render index.html
  U->>W: GET /api/models/status
  W-->>U: { currentModel: LSTM|Transformer }
  U->>W: POST /api/models/switch { model }
  W->>G: switch_model(model)
  W-->>U: { ok }
  U->>W: POST /api/generate { params }
  W->>G: generate_sequence(...)
  G->>F: write MIDI file
  W-->>U: { path: outputs/generated_midi/... }
```

## Notes
- Mermaid works in GitHub Markdown: README.md, docs/*.md, issues, and PRs.
- If you need SVG/PNG assets, you can use the Mermaid CLI (e.g., "@mermaid-js/mermaid-cli") to render images from these blocks.
