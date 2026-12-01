# Eight-RTX NRL benchmark on blind DC10K

**Start with [RUNBOOK.md](RUNBOOK.md).** It defines A (native Parse 3.5 on frozen NRL main), the three single-change experiments, B (combined Parse changes), and C (stock layout/OCR). Every full extraction gets a separate eight-GPU NRL retrieval evaluation.

**Status, December 1, 2026:** documentation and CPU planner audit. The existing launcher needs two stock-SDK corrections before timing A/B at 112 Ray CPU slots. C needs its own output adapter and reporting path. The runbook identifies each acceptance check. Eight-GPU PPS and quality are pending.

- [Settings audit and model pins](SETTINGS_AUDIT.md)
- [Stock default NRL graph, page projection and acceptance checks](DEFAULT_NRL.md)
- [Jacob Ioffe’s eight-RTX results and their timing boundaries](PRIOR_ART.md)

The GitHub branch contains the existing benchmark code and candidate bundle. The shared NFS copy contains the documentation. The frozen input inventory and labels still come from the approved data handoff; verify them against INPUTS.sha256 in the checkout.
