# Component provenance

PaperMind retains its original multilingual search, HTTP library and SQLite ingestion code. The orchestration, browser workflow, integration tests and demo are maintained here. The following modules are source snapshots to keep the offline demo reproducible.

| Module | Source | Use |
| --- | --- | --- |
| integrations/provenance.py | [Paper Search MCP fork](https://github.com/xez15727584645-creator/paper-search-mcp/blob/5e8b76a8883c1e413a4fb84ddc693bf6ffa8f392/paper_search_mcp/provenance.py) | DOI grouping, title and year review |
| integrations/runledger.py | [RunLedger MCP](https://github.com/xez15727584645-creator/RunLedger-MCP/blob/4a47d1f15eeb0536ef88eb61d528761a5a172dbc/server.py) | stdio experiment tools |
| integrations/tracecheck.py | [AgentTraceCheck](https://github.com/xez15727584645-creator/AgentTraceCheck/blob/267e001dfa6849e28cef44090e45c54eb850804b/check.py) | offline trace contracts |
| integrations/weightlens.py | [WeightLens](https://github.com/xez15727584645-creator/weightlens-cli/blob/fc589231a928016a69c92be122e8a45e80a034a8/weightlens.py) | tensor signature checks |

The provenance extension originated in a fork of [OPENAGS Paper Search MCP](https://github.com/openags/paper-search-mcp). Its [MIT notice](integrations/OPENAGS-LICENSE) is preserved. PaperMind uses the audit module and a direct Crossref metadata client. It does not bundle the upstream search server. Demo data is synthetic.
