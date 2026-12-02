# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: none
- Team lead: @Toasterson
- Planned branch for the final code: `high-grug`

## What changed and why

When agents invent their own shorthand, people may no longer be able to tell what the agents agreed to. High Grug tests a different approach: give agents a compact, documented language that humans can help design and audit. We plan to post-train GPT-OSS with Halo on High Grug handoffs and compare it with the base given the same protocol, ordinary-language handoffs, and handoffs where agents can develop conventions of their own. On held-out tasks we will measure successful coordination, tokens per successful task, and how accurately human readers can reconstruct what was agreed.

## Result

Pending training and held-out evaluation.

## How to reproduce

Pending a verified rerun command.

## What it builds on

[OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b) and the author's prior High Grug work.

## Limits

This pilot tests task success and human auditability in specific coordination tasks. Its results would not establish alignment outside those tasks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Toasterson, 2026-12-02
