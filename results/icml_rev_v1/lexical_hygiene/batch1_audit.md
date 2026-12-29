# Batch 1 Lexical-Hygiene & Step-0 Sanity Audit (V3.1 & V4.1)

| Corpus | Subword Collisions (Cross/Within) | Lev < 0.50 Violations | >=3-char Stem Violations | Step-0 Q1 Ep Prior | Step-0 Cos vs Q1 FC-MK (`r`, `p`) | Edit Sim vs Q1 FC-MK (`r`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pythia_160m_v3_1` | `0/6` | `3` | `15` | `+0.039 ± 1.658` | `+0.051` (`p=0.844`) | `+0.057` (`p=0.823`) |
| `smollm2_360m_v4_1` | `0/6` | `3` | `15` | `+0.060 ± 0.954` | `+0.120` (`p=0.626`) | `-0.084` (`p=0.739`) |
