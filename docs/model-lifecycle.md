# Model lifecycle

```mermaid
stateDiagram-v2
  [*] --> Training
  Training --> Registered
  Registered --> Evaluated
  Evaluated --> Approved
  Approved --> Staging
  Staging --> Production
  Staging --> RolledBack
  Production --> RolledBack
```

Unapproved models cannot be promoted. Evaluation must meet configurable accuracy/F1 gates. Every promotion writes an audit record. Drift alerts never auto-promote.
