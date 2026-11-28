# Paid runs: budget, order and rules

Approved cap: **$50–100 in total** (2026-11-28). Prices are from the official pages, retrieved
2026-11-28:
- Anthropic: platform.claude.com/docs/en/about-claude/pricing
- Google: aistudio.google.com/docs/pricing

Token counts come from our rooms and saved runs. The arithmetic is in
`scripts/paid_budget.py` (run it with `python3 scripts/paid_budget.py`). Claude Opus 5.5 and Sonnet 5.5 use a
newer tokenizer that counts about 30% more tokens, so every Claude line is scaled by 1.3.

## Why caching decides the budget

The frontier baseline sends the whole room with every question. On traps2 M with Claude
Opus 5.5 (all 361 questions):

| | Cost |
|---|---|
| No caching | about $1,199 |
| 1-hour prompt cache (one write, then cache reads at 0.05x) | about $67 |

`_full_answer` now sends the document first, marked for a 1-hour cache, then the question.
`ClaudeProvider` logs cache writes and reads and prices them, so `cost_usd` is the real cost.

## Recommended plan (about $95)

| Run | Questions | Estimate |
|---|---|---|
| B1 Opus 5.5, whole document, contracts S | all 42 | $1.91 |
| B1 Opus 5.5, whole document, traps2 S | all 62 | $2.61 |
| B1 Opus 5.5, whole document, contracts M | all 109 | $22.81 |
| B1 Opus 5.5, whole document, traps2 M | 100, balanced over trap kinds (`--limit 100`) | $23.21 |
| B6 Sonnet 5.5 as second answer model, CoS + plain, traps2 S and S3 | 112 | $10.61 |
| Gemini paid tier, both flash-lite models, CoS + plain, S rooms and traps2 M (final runs on one code version) | 781 | $18.13 |
| **Subtotal** | | **$79.28** |
| Contingency 20% | | $15.86 |
| **Total** | | **$95.14** |

If the contingency is unused at the end, it can pay for Chain-of-Agents on a 60-question
traps2 M sample (about $15). On the free tier that run would take about ten days.

## Minimum plan (about $47)

| Run | Estimate |
|---|---|
| B1 Opus 5.5, contracts S and traps2 S (all) | $4.52 |
| B1 Sonnet 5.5, contracts M (all) and traps2 M (100) | $23.00 |
| B6 Haiku 5.5, CoS + plain, traps2 S..S6 (420) | $1.99 |
| Gemini paid tier, both flash-lite, S rooms only (420) | $9.75 |
| Contingency 20% | $7.85 |
| **Total** | **$47.11** |

What the minimum plan costs the paper:
- **Sonnet instead of Opus on M.** A reviewer may say the long-context baseline was not the strongest model.
- **Haiku as the second model.** It shows less about model independence than a strong model would.
- **No paid M runs of our system.** M results stay on the free tier.

What both plans cost the paper:
- **traps2 M sample.** Only 100 of 361 questions run on B1, so its confidence intervals are about twice as wide as with all questions.
- **Fable 5.1 not used.** Its lowest-tier input limit (500K tokens per minute) is below one medium-room prompt, and it costs 2.5x Opus.

## Run order

Run everything one run at a time. Use caffeinate, start with the smallest rooms, and set
`GEMINI_PAID=1` for Gemini runs.

1. **Set spend limits first.** Each limit is the plan's line for that provider plus about 10%.
   - **Anthropic:** Console, then Spend limits, then a monthly limit of $75.
   - **Google:** Cloud Billing, then Budgets and alerts. Set a $25 budget with alerts at 50, 90 and 100%.
2. **Dry run of 5 questions:**
   ```
   python -m gnn_pruner.longbench_eval --family traps2 --tier S --system full --llm claude:claude-opus-5-5 --limit 5
   ```
   Check `cost_usd` and `cache_read_tokens` in the rows. Every question after the first must show cache reads.
3. Full B1 on contracts S, then traps2 S.
4. Dry run of 5 questions on traps2 M, then the full traps2 M run with `--limit 100`. It must finish within one hour so the cache stays warm. Then contracts M.
5. B6 Sonnet on traps2 S and S3, with `--system workers_certify` and `--system workers`.
6. Gemini paid final runs. First make the deployed settings the default (see the requirements file), so every reported run uses one code version.

## Stop rule

After each run, add up `cost_usd` over its rows. Stop and review if a run passes its estimate
by more than 25%, or if total spend passes $80 before the last step. Runs resume where they
stopped: never delete a partial run file to restart.

## Rules

- **Keys:** only in `~/.zshrc`. Never in code, chat, docs or git. Use one key per person, and a separate key for paid runs so its spend is visible.
- **Documents:** only public benchmark documents (CUAD contracts, our planted traps) go to paid APIs. No private or client documents. On the paid tiers neither provider trains on inputs by default.
- **Logging:** every paid row records `cost_usd`, tokens and cache tokens. The paper reports dollars from these rows, not from estimates.
- **Waste:** a failed run is not restarted from zero, and an unchanged run is never repeated "to see".
- **Not used:** Batch is not used for B1. Its cache hits are best-effort (30–98%). On the medium room a batch miss costs about $1.66 on Opus, against about $0.17 per question for a cache read run in order. Ordered runs with a 1-hour cache are cheaper unless batch hits stay near 100%.
