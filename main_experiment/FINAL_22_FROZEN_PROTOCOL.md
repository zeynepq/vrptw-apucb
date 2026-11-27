# VRPTW/ALNS — frozen final Solomon-100 evaluation protocol

**Frozen before results:** 22 November 2026, local Türkiye date. **Status:** Do not revise the method, example roster, seed range, or endpoints after observing results. The author's earlier 18-example development tests and 12-example held-out tests are *not* independent evidence for this final chosen method because they informed selection. This protocol defines a new final cohort.

## 1. Frozen 22-instance registry

In original order: **C101, C108, C109, C206, C207, C208, R101, R108, R109, R110, R111, R112, R206, R207, R208, R209, R210, R211, RC102, RC206, RC207, RC208**.

The complete Solomon-100 collection has 56 benchmark instances. Earlier studies touched 34 distinct names in the user's 100-customer bookkeeping, leaving this 22-name cohort. **Important exposure correction:** `C101` and `R101` had earlier 25- and 50-customer runs; `RC102` had earlier 50-customer runs. No evidence was found in the available prior local artifacts of earlier use of the other 19 IDs at any customer count. Because of that, **primary inference uses the remaining 19 IDs**, while **the full prespecified 22 IDs is a secondary sensitivity analysis**. Do not discard C101, R101, or RC102 from collection after seeing outcomes; the distinction is fixed *now*. This does not claim that unobserved copies of old experiments cannot exist.

- **Primary 19:** C108, C109, C206, C207, C208; R108, R109, R110, R111, R112, R206, R207, R208, R209, R210, R211; RC206, RC207, RC208.
- **Secondary additional 3:** C101, R101, RC102 (earlier smaller-customer exposure).

## 2. Experimental factors (frozen)

| Field | Frozen value |
|---|---|
| Problem | Solomon VRPTW, 100 customers per instance, original ZIP `data/solomon-100.zip` |
| Initializer | `best_of_two`: lexicographically better feasible Greedy vs distance-only I1-variant, ties to Greedy |
| Selection policies | `ucb`, `random`, `always_protected_ucb` |
| Paired seeds | 341126–341135 inclusive (10 per instance, 3 policies) |
| ALNS budget | 20 seconds per run, separately from constructor time |
| Acceptance | Original RRT; `--iterations 1000` is decay **horizon** in time mode, *not* the iteration limit |
| Operands | Original 3 destroy × 2 repair, original reward and feasibility, no changes |
| Total | 22 × 3 × 10 = **660** runs; 19 strict-primary IDs × 3 × 10 = **570** runs |
| Order | Rotate policy execution order across instance and seed |
| Analysis | Instance-level paired outcomes; seed pairs are repeated stochastic trials, not 190 independent benchmark tasks |

Only the existing code and current `alns` dependency are used. Save hashes for source, algorithms, audit, runner and protocol. Record three constructor outcomes for each of 22 examples *before running* and independently audit every final route with the original Solomon archive. Retain both source ZIP hash and software environment manifest. Runs are resumable only under identical hashes and registry.

## 3. Analysis, fixed before opening the results

**Primary endpoint:** per-instance mean **final number of vehicles** over ten paired seeds. For every primary instance `i`, compute `d_i = mean(K_Always,i) - mean(K_UCB,i)`. Lower (negative) is better for Always. Publish all 19 differences, win/loss/tie counts, equal-weight mean and 95% instance-bootstrap confidence interval, and two-sided paired **Wilcoxon signed-rank** with tie/zero handling stated. Repeat for `Always - Random`; apply Holm adjustment across these **two comparisons**. Important: the *decision* whether Always improves the primary objective must account for BOTH standard UCB and Random, not merely UCB.

**Secondary:** Repeat these analyses on all 22; report Solomon R/C/RC classes without data-dependent exclusion. Within each paired run, compare objective lexicographically: first vehicle count, then distance **only when vehicle count is equal**. Report `Always/Random/UCB` matched-run wins/losses/ties and distance among equal-vehicle pairs. Report initial vehicles, best-of-two vs greedy changes, `init_wall_seconds`, realized `iterations`, `wall_seconds`, `re_calls`, `re_candidate_fleet_reductions`, and `fleet_5s/10s/20s`. `first_reduction_seconds` is *right-censored* at the 20s limit when no event occurs. If a method is faster in wall time, this is an operational advantage at equal budget, not proof of better decisions per operator application.

**Interpretation:** A nonsignificant result is *inconclusive*, not proof of equivalence. A significant favorable result on primary 19 with practical effect and meaningful competitor comparison supports a focused empirical contribution (not automatic Q1 quality). If the advantage is absent or conflicts between UCB and Random, do not tune the method using these 22 results and relabel this set as development. Report the negative/generalization result and separately decide if the research question should be reframed. Earlier tests were method development, not unbiased validation. All 22 data rows remain visible regardless of outcome; no switch from 19 to 22 after seeing p-values.

## 4. Known limitations

- `best_of_two` uses a distance-only Solomon I1 **variant**, not Solomon's complete original I1 implementation or a state-of-the-art external constructor. Best-of-two ensures *nonworse than Greedy* on each instance, not closeness to best known solutions.
- The 20s clock starts after construction; include constructor wall time separately, do not call these equal *end-to-end* budgets.
- `always_protected_ucb` applies the existing one-in-three quota and otherwise the same AlphaUCB history. This is a modest modification of known protected exploration ideas, not an entirely new learning algorithm.
- A simple `two_stage_25` pilot is not the Bent–Van Hentenryck algorithm, and the earlier pilot did not validate a strong published two-stage solver comparison.
- The last 19 are not truly untouched if independent, unrecorded work exists; check the team's local records before asserting strict novelty.
