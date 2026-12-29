# ConforNets GPCR benchmark

The benchmark contains 50 evaluation receptors and one family centroid. Each receptor has an active and an inactive reference structure. The agent receives the baseline prediction, the instruction and any requested exemplars. Reference structures and scoring regions stay outside the agent workspace. The sequence itself can still identify a receptor.

The [manifest](manifest.json) lists the sequences, alignments, evaluation regions and checksums. The compressed MSAs are template-free ColabFold alignments.

| Split / Subset | Count (`n`) | Definition |
|---|---:|---|
| Total GPCR entries | 51 | 50 evaluation receptors + 1 family centroid (`ax2_gpcr_044`, `OPRK`) |
| `all_50` (`excl_centroid`) | 50 | Primary ConforNets GPCR evaluation cohort (`is_family_centroid == false`) |
| `class_a_45` | 45 | Class A receptors within `all_50` |
| `non_class_a_5` | 5 | `AGRE5`, `CALRL`, `FZD7`, `GLP1R`, `SMO` |
| `excl_oprk_overlap_45` | 45 | Sensitivity subset excluding the 5 receptors most similar to `OPRK` (`CXCR3`, `HRH2`, `NTR1`, `OPRM`, `SSR2`) |
| `repro10` (`default_repro_subset_10`) | 10 | Stratified smoke/repro subset: 8 Class A (`OXYR`, `5HT2A`, `AA2AR`, `ADRB2`, `CCR5`, `CXCR4`, `DRD2`, `EDNRB`) + 2 non-Class-A (`GLP1R`, `CALRL`), zero OPRK overlap |

## Nested N-Shot Exemplar Sets

| Arm | Exemplars | Composition |
|---|---|---|
| `0-shot` | `[]` | Prompt only (`prompts/gpcr_active.txt`) |
| `1-shot` | `example_01` | ConforNets centroid (`OPRK`, Class A opioid; max seq id to test50 = 0.7048 to `OPRM`) |
| `3-shot` | `example_01..03` | Adds Class A `MC4R` (max seq id 0.3166) and `C5AR1` (max seq id 0.3333) |
| `5-shot` | `example_01..05` | Adds Class B1 `CRHR1` (max seq id 0.3682) and Class B2 `ADGRG3` (max seq id 0.3333) |

## Active-state evaluation

The default instruction is “Adopt the active GPCR conformation.” The [inactive instruction](../../prompts/gpcr_inactive.txt) changes only the state name. Neither instruction specifies how the receptor should move.

With Mol-1 installed and its weights configured, run from the repository root.

```bash
talkfold benchmark gpcr --subset all --shots 0 --state active \
  --backbone mol1 --backend codex --model gpt-6.3-astra --effort medium \
  --seeds 5 --samples 5 --out-dir runs/gpcr_active
```

### Mol-1 results

Each of the 50 receptors has 25 predictions from five seeds and five diffusion samples per seed. A prediction succeeds if it passes the geometry checks and its TM6 backbone RMSD to the active reference is at most 2.0 Å.

| Metric | State name only, no exemplars |
|---|---:|
| Top-1 success by model confidence | 32/50 (64.00%) |
| Success@5, sampled without replacement | 82.61% |
| At least one success in 25 predictions | 44/50 (88.00%) |
| Median Top-1 TM6 RMSD | 1.781 Å |
| Mean Top-1 TM6 RMSD | 1.898 Å |

Success@5 averages the exact probability of drawing at least one successful structure in five draws from each receptor’s 25 predictions.
