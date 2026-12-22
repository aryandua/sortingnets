# n=64 Q/SAT CEGIS campaign

Recovered from Vast.ai instance `45598545` on 2026-07-28 after the
instance was stopped. This directory preserves the complete campaign
checkpoint, adversarial pool, SAT-best archive, frontiers, exact-repair
reports, templates, and logs.

## Outcome

No 520-comparator sorting network was verified.

- Phase 1 searched generations 1-10,000 with a rolling 65,536-input
  counterexample pool. Its lowest transient score was 7 failures at
  generation 8,464, but exact SAT rejected the candidate.
- Phase 2 searched generations 10,001-20,000 with 131,072 active
  inputs, including 65,536 permanently pinned historical SAT attacks.
  The strongest anchored candidate scored 64 failures against 734 for
  the deletion baseline. It appears in the SAT archive at generation
  11,725 with SHA-256
  `526b7783bdbd95ef0e279941e73af7ace68a412e72177a01d25411dba2e0140b`.
  Exact SAT rejected it and returned 32 more counterexamples.
- The final checkpoint had accumulated 935,385 distinct SAT
  counterexamples over the campaign.
- `sat_best_archive.jsonl` contains 2,000 SAT sweeps and 893 unique
  networks. None verified as a sorting network.

## Targeted repair

The archived 64-failure candidate was subjected to ten Q-selected
pooled symbolic repair searches. All ten neighborhoods were proven
unsatisfiable:

- Early-network pool, at most 4 changes: UNSAT after 4 CEGIS
  iterations and 213 constrained inputs.
- Early-network pool, at most 8 changes: UNSAT after 5 CEGIS
  iterations and 245 constrained inputs.
- Four later-network pools, each tested with at most 4 and at most 8
  changes: UNSAT on the initial 85 constrained inputs.

These UNSAT results apply only to the comparator action pools encoded
in the corresponding `repair_*_templates.json` files.

## Principal artifacts

- `latest.pt`: generation-20,000 model, population, optimizer, RNG
  state, and counterexample state.
- `latest_gen10000.pt`: checkpoint before anchored continuation.
- `sat_best_archive.jsonl`: exact-SAT-tested best candidate from every
  SAT sweep, including actions and returned counterexamples.
- `counterexamples.json`: final active 131,072-input pool.
- `frontier.json`: final 256-network frontier.
- `frontier_gen10000.json`: frontier before anchored continuation.
- `repair_*`: exact targeted-repair templates and reports.
- `logs/`: complete n=64 campaign and repair logs.

## Checksums

```text
2ddc3674b33422264ac9ac763a02ef9f12e60e3c4766e880362179679d4161f8  latest.pt
fae1e87cd58fa93cfd0530e2321bfa84f43a5150c19c135224156eef0ce1a4e0  latest_gen10000.pt
f63662290901cc3f8b7da24a510da1114bf551370cd7c3fb470ab2dcda6273be  sat_best_archive.jsonl
dee56c51cb9d1db66d190f8d132f596b021b4af6a92bd9bb4306efc3773bdcf1  counterexamples.json
dcc9576bcbfcd255dc87326d59ec33743c4a4615f3f9ae02d03336c4ff1e795c  frontier.json
9d4f31d5de815525900ccf014772c881e2a75fbd98910e1ede6e81257c338c88  logs/sortingnets_n64_q_cegis_v1.log
```
