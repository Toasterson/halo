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
