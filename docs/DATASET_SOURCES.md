# MiniJarvis Dataset Sources & Licensing

MiniJarvis never downloads large external datasets automatically. All corpora placed in `datasets/` must be legally accessible, UTF-8 encoded (`.txt` or `.jsonl`), and documented with source and license information.

---

## 1. Included Starter Corpus

- **File:** `datasets/starter_ta_en.jsonl`
- **License:** MIT / Apache-2.0 (same as the MiniJarvis repository; authored original sample sentences for offline pipeline verification).
- **Contents:** Balanced Tamil Unicode, English, and Tamil-English code-switched sentences covering greetings, daily assistant tasks, numbers, and punctuation.
- **Purpose:** Enables immediate offline end-to-end verification of corpus preparation, BPE training, baseline Transformer training, checkpoint resume, and Part 8 evaluation on an 8 GB RAM / 20 GB SSD VPS.

---

## 2. Recommended Legally Accessible External Corpora (Manual Download)

For scaling beyond the starter corpus, the following open-licensed Tamil and English sources are compatible with offline local training:

| Dataset / Source | Languages | License | Notes |
| :--- | :--- | :--- | :--- |
| **Project Madurai** | Tamil | Public Domain / Free Cultural Works | Classical and modern Tamil literature in UTF-8 `.txt` |
| **Tamil Wikipedia Dumps** | Tamil | CC BY-SA 4.0 / GFDL | Encyclopedic Tamil prose; requires markup stripping |
| **English Wikipedia (Simple / Subset)** | English | CC BY-SA 4.0 / GFDL | Clean encyclopedic English prose |
| **Tatoeba Sentence Pairs** | Tamil, English | CC BY 2.0 FR | Short conversational and bilingual sentences |
| **OPUS / IndicCorp (Permissive subsets)** | Tamil, English | CC0 / CC BY (verify per sub-corpus) | Large-scale Tamil & English web/news text; filter by license |

> **Note:** Always verify per-dataset license terms and keep raw/processed corpus sizes within the VPS `/data` free-space budget (`5.9 GB` free at Part 9 baseline).
