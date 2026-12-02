# High Grug handoff pilot

Can a compact language humans help design make agent coordination cheaper without making it harder for people to audit?

Generate the synthetic pilot data with `python competition/high-grug/make_data.py /tmp/high-grug`. Train a sender on `train.jsonl`; keep `heldout.jsonl` away from training. Its scenario families, identifiers, and times differ from the training split. This small pilot checks whether a sender preserves the facts and chooses the right handoff action before spending compute on longer conversations.

For the coordination test, the sender sees the facts and the receiver sees only the message and the shared rules for its condition. Compare ordinary language, the supplied High Grug protocol with the frozen base, High Grug with the adapted sender, and agent-developed conventions. Give the latter condition a separate, budgeted negotiation phase; include those tokens in the total and freeze its conventions before seeing held-out tasks. Keep the model, task facts, receiver and decoding comparable across conditions where applicable.

Score receiver task completion against the held-out fields. Report token counts for both sides, including negotiation and failed attempts. For the human audit, hide the condition labels and correct answers, then ask readers to reconstruct the four fields from the transcript and whichever protocol documentation was available to its receiver. Report the human scores separately from machine parsing. This tests one kind of legible coordination; it does not establish general model alignment.
