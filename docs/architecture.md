# Architecture

```mermaid
flowchart TD
    A["Synthetic IAM event CSV"] --> B["Data audit<br/>schema, coverage, missingness"]
    A --> C["Rule engine<br/>9 event-level signals"]
    C --> D["Journey aggregation<br/>weighted rule score and bands"]
    A --> E["Journey feature builder<br/>past-ordered event aggregation"]
    E --> F["Chronological split<br/>70% train / 15% validation / 15% test"]
    F --> G["Isolation Forest<br/>unsupervised"]
    F --> H["MLP reconstruction baseline"]
    F --> I["XGBoost<br/>synthetic labels as target"]
    D --> J["Hybrid scoring<br/>rule + three model signals"]
    G --> J
    H --> J
    I --> J
    J --> K["Operational test predictions<br/>labels excluded"]
    J --> L["Evaluation-only predictions"]
    L --> M["Metrics and error counts<br/>synthetic labels"]
    B --> N["Audit JSON"]
    C --> O["Rule alerts and signal counts"]
    G --> P["ML predictions and metrics"]
    H --> P
    I --> P
```

## Data flow notes

- Rule and model pipelines consume the same synthetic event CSV but calculate different signals/features.
- Rules aggregate Boolean evidence to journey-level weighted scores. The sum is capped at 100; the provisional bands are LOW below 25, MEDIUM below 50, and HIGH from 50.
- The ML pipeline sorts journeys by start time, fits preprocessing and models on the earliest 70%, reserves the next 15% as validation, and reports the latest 15% as test. The validation partition is currently not used for tuning.
- `scenario_label` is a target for XGBoost and is written only to evaluation artifacts in the other paths. It is not an input to rule or hybrid score calculations.
- The hybrid pipeline evaluates only journeys present in the ML test predictions. Current hybrid results therefore cover 150 test journeys, not all 1,000 journeys.
- Scripts write audit, prediction, and metric artifacts under `results\`. The optional workbook generator includes the synthetic source event table and its output is ignored by Git.
