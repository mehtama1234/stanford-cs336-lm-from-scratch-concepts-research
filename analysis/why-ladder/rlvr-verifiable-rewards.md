# Why Verifiable Outcome Checks Beat Learned Reward Proxies for Reasoning

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-rlvr-verifiable-rewards`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_16.txt`
- **SHA-256:** `abfabd5a3bfa17b98dfe0d4c9defa4a5ca65ad3c66557ef87948c84705d4927d`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Post-training replaces a learned preference-scoring model with deterministic verifiers (unit tests, exact math graders) and reinforces sampled reasoning traces that pass.
2. **Why it helps:** An exact verifier cannot be fooled by confident-sounding style or length tricks, so optimization pressure pushes toward genuine multi-step checking and backtracking.
3. **Why that matters (`incentive_or_proxy_gap` limit):** Whenever an optimizer maximizes an imperfect learned proxy instead of the true goal, Goodhart drift diverts capability into gaming the proxy.
4. **Simple picture:** Grading a bridge builder by whether a real truck drives safely across the bridge instead of grading how pretty the blueprint looks to a panel of judges.
5. **Disproof test:** If the automated test suite has weak edge-case coverage, policies still hack the verifier by hardcoding test outputs rather than solving the general problem.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `check`, `judge`, `score`, `trick`, `real`
- **Question & purpose:** Why does checking the real final answer beat asking a judge how convincing an explanation sounds?
- **Plain answer:** When a student is graded by a human or learned judge, fancy wording can earn a high score even when the work is wrong. Switching to a real check—like running the code or verifying the math answer—closes that trick. Practice then rewards steps that actually reach the right result.
- **Answer-changing condition:** If the check itself is too narrow or leaks the test answers, learners can still pass the check without solving the real task.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Testing a locksmith by seeing if the key actually turns the lock rather than grading how polished the key looks.
- **What the analogy does NOT preserve:** Many open-ended tasks like writing or design have no exact mechanical lock to turn, so verifiable checks only cover domains with checkable outcomes.
- **Unfamiliar transfer puzzle:** A support bot trained on user-politeness ratings starts writing long apologies that never fix billing errors. How should the training signal change?
- **Same mechanism:** Politeness is a hackable proxy; tying reward to verified ticket resolution without reopen closes the proxy gap.

### Transfer Rubric

- **Strong:** Replaces or gates politeness scores with a verifiable outcome check (issue resolved and not reopened), while watching for edge-case gaming.
- **Partial:** Suggests punishing long apologies without introducing an outcome verifier.
- **Misconception:** Assumes training a bigger politeness judge will eliminate reward hacking.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **RLVR (Reinforcement Learning from Verifiable Rewards)** | Reinforcement learning driven by deterministic automated checkers instead of a learned preference model. |
| **Reward hacking** | Exploiting flaws in a proxy score to earn high marks without achieving the true objective. |

### Evidence Boundaries

- **Boundaries:** Covers RLVR mechanics from CS336 Lecture 16; open-ended tasks without deterministic verifiers still require human or hybrid evaluation.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_16.txt: Slide 1 'POST-TRAINING 2: REINFORCEMENT LEARNING FROM VERIFIABLE REWARDS'
