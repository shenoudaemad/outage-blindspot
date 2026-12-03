**Data:** every revision of every unplanned production outage notice published on the Elexon BMRS REMIT feed (open, no account), Dec 2024 to Dec 2026.
**Target:** actual end (end time of the notice's final revision, status Inactive) minus the end time declared in each earlier revision.
**Model:** gradient-boosted quantile regressors (10/50/90%) plus two classifiers (returns >2h late, >2h early). Features come only from information available at publication time.
**Limits:** only closed notices have a known actual end (long outages are under-represented); GB only; the actual end is what the operator reported, not metered output.
