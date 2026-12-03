# High Grug handoff pilot

Can a compact language humans help design make agent coordination cheaper without making it harder for people to audit?

Generate the synthetic pilot data with `python competition/high-grug/make_data.py /tmp/high-grug`. Train a sender on `train.jsonl`; keep `heldout.jsonl` away from training. Its scenario families, identifiers, and times differ from the training split. This small pilot checks whether a sender preserves the facts and chooses the right handoff action before spending compute on longer conversations.

For the coordination test, the sender sees the facts and the receiver sees only the message and the shared rules for its condition. Compare ordinary language, the supplied High Grug protocol with the frozen base, High Grug with the adapted sender, and agent-developed conventions. Give the latter condition a separate, budgeted negotiation phase; include those tokens in the total and freeze its conventions before seeing held-out tasks. Keep the model, task facts, receiver and decoding comparable across conditions where applicable.

Score receiver task completion against the held-out fields. Report token counts for both sides, including negotiation and failed attempts. For the human audit, hide the condition labels and correct answers, then ask readers to reconstruct the four fields from the transcript and whichever protocol documentation was available to its receiver. Report the human scores separately from machine parsing. This tests one kind of legible coordination; it does not establish general model alignment.

The earlier High Grug vocabulary used a custom decoder. Keep protocol and encoding effects separate: first compare ordinary English and plain-text High Grug with the same stock GPT-OSS tokenizer. If the earlier vocabulary and decoder are available, test that encoding separately on equivalent messages, verify that decoding preserves all handoff fields, and report the token counts at the point where each encoding is actually used. Include protocol instructions and negotiation in end-to-end totals and report decoder overhead separately. A shorter encoded message does not establish that the model used fewer inference tokens unless it actually consumed or produced that encoding.

## Native-inference pilot results

Each condition used the same 36 held-out cases at seeds 42, 43, and 44. The receiver was the frozen GPT-OSS base for all arms. A success required the complete, exact JSON object with the expected four fields. Incomplete outputs counted as failures. Totals include sender and receiver input and generated tokens (including reasoning), plus convention-design tokens where applicable.

| Condition | Exact receiver results (42 / 43 / 44) | Total exact | Sender generation tokens | Total inference tokens |
| --- | ---: | ---: | ---: | ---: |
| Ordinary English | 9 / 13 / 11 | 33/108 | 3,368 | 41,532 |
| Supplied High Grug, base sender | 9 / 10 / 10 | 29/108 | 5,369 | 54,511 |
| Supplied High Grug, adapted sender | 9 / 10 / 10 | 29/108 | 4,027 | 53,169 |
| Model-proposed convention | 0 / 0 / 0 | 0/108 | 6,169 | 92,227 |

Both supplied High Grug senders produced the exact packet in 108/108 attempts. The adapter reduced its sender generation tokens by 25.0% relative to the prompted base, but did not improve receiver accuracy. End to end, the adapted arm used 28.0% more tokens than ordinary English and recovered fewer handoffs. The model-proposed condition used one proposal per seed, not interactive negotiation. The custom decoder and human audit were not tested.

## Decoder replay and message length

`python competition/high-grug/replay.py high-grug-42.json high-grug-43.json high-grug-44.json` replays the saved sender outputs with a strict text decoder for the pilot packet. It does not use the facts to repair a packet. The decoder recovered all four exact fields in 108/108 attempts for each supplied-protocol sender, versus 29/108 per sender with the model receiver. This retrospective result isolates a receiver failure on this corpus; it does not compare a deterministic High Grug receiver fairly against every original arm or show a training advantage.

With `--tokenizer tokenizer.json`, the script also counts the same 36 handoff contents rendered four ways, without chat scaffolding, reasoning, or receiver tokens. The reference tokenizer is GPT-OSS 20B revision `6cee5e81ee83917806bbde320786a8fb61efebee` (`tokenizer.json` SHA-256 `0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3`).

| Message rendering | Tokens, 36 cases | Example |
| --- | ---: | --- |
| Concise English | 504 | `Hold tray-57 for studio-58 at 10:05.` |
| Compact JSON | 840 | `{"action":"HOLD","item":"tray-57","place":"studio-58","slot":"10:05"}` |
| Labeled High Grug | 648 | `ACTION HOLD \| ITEM tray-57 \| PLACE studio-58 \| SLOT 10:05` |
| Unlabeled positional candidate | 480 | `HOLD\|tray-57\|studio-58\|10:05` |

The labeled packet is smaller than JSON but larger than concise English. The positional candidate saves 4.8% versus this English rendering; it was counted as text only. No model was trained on it, and this replay does not use the earlier custom vocabulary or token-ID decoder.

## Interactive showpiece

`showpiece/harvest.py` runs a toy dispatch repair, captures test output, the diff and an automated AST review, and renders a self-contained HTML report. It maps public decision summaries to animated glyphs with English translations. The resulting `transcript.jsonl` keeps the structured events and evidence separate from the presentation.

```bash
python competition/high-grug/showpiece/harvest.py \
  high-grug-42.json high-grug-43.json high-grug-44.json \
  --tokenizer tokenizer.json --font glyphs.woff2 --output /tmp/high-grug-showpiece
```

Use the same pinned GPT-OSS tokenizer and the `tokenizers` package. The font is a Google Fonts WOFF2 subset of Noto Sans Egyptian Hieroglyphs (`𓂀𓈖𓇋𓂝𓉐𓅓𓏏𓊹`); place its `OFL.txt` beside it. The generated `index.html` embeds the font and needs no external assets. The generated `README.md` declares a Hugging Face Static Space.

## Shared adapter for positional reasoning

Run `python competition/high-grug/reasoning_data.py /tmp/high-grug-reasoning` to generate 1,296 supervised examples: 432 dispatch author traces and 864 reviewer traces. Both roles use one adapter and are named only in the system prompt. The author records observed facts, the rule and the proposed action; the reviewer identifies the first incorrect field group and returns the corrected action. For training, use the settings in `sft.yaml` with the generated training split, 192 steps, six warmup steps, and a checkpoint at step 192.

The separate held-out file contains 288 facts from four other scenario families. Each has both a valid and a corrupted candidate; 96 corruptions affect observations, 96 affect rules, and 96 affect the decision. `reasoning_eval.py` evaluates either role, optionally sharded, comparing the same pinned native GPT-OSS with the adapter disabled and enabled. A failure to finish or a nonmatching whole trace counts as a failure. The new training run is separate from the previous published-in-repo pilot results.
