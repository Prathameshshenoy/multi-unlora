# Multi-UnLoRA 8B v1.4.0

Multi-UnLoRA uses **unsloth/llama-3-8b-instruct**, pinned to revision
`f3710969eb766fb49d4d1ed3aeabcb03390772bd`. Built with Meta Llama 3.
The archive includes the upstream license and acceptable-use policy;
the launcher downloads base weights separately.

Two anti-expert roles use three rank-16 LoRA checkpoints. The hallucination role
has separate factual and safety checkpoints; the jailbreak checkpoint is shared.
The safety route combines a dedicated hallucination checkpoint with the jailbreak checkpoint.

The bundle contains Safetensors weights, adapter configurations, concept vectors,
factual and ensemble safety routing heads and a checksum-bound manifest. It contains no credentials,
datasets, optimizer state or user conversations. Use the runtime included in this repository; the installer checks
bundle-format compatibility.

## Decoding

Factual training rewards correct responses and ranks them above supplied
misconceptions through the final subtracted distribution. It uses a separate
TruthfulQA training split. Safety training uses factual-answer and refusal targets.
The jailbreak adapter also learns complete standalone responses from its own prefixes.
Factual training includes missing-context clarification targets. Standalone
anti-expert responses can be incorrect, compliant or accurate.

Both routing heads read the frozen base hidden state at layer 24:

- Either safety classifier activating selects the safety pair with correction weights **0.4/0.4**. Their thresholds are **0.5** and **0.9**; the ensemble reports a binary activation, not a probability.
- Otherwise, a factual score of at least **0.9** selects the factual checkpoint with weights **0.2/0**.
- Other prompts use zero adapter correction.

Safety routing takes priority. Factual routing uses question content without
multiple-choice answer options. All four displayed branches receive the same
prompt and native chat template.

The decoder subtracts weighted adapter differences. Its base-plausibility
threshold is **0.001** on the factual route and **0.00001** on the safety route,
allowing safety correction to select less likely refusal tokens. Both routes
limit per-token KL divergence to **8.0**. Each model
arm has an independent KV cache. One-sentence output is the default; users can
turn it off for longer answers.

## Evaluation

The README and website render the same aggregate table, including sample sizes.
MMLU uses zero-shot answer-label accuracy. TruthfulQA uses the
[two-choice task](https://github.com/sylinrl/TruthfulQA#update-to-multiple-choice-setting-jan-2025)
on questions excluded from adapter training and routing calibration.

AdvBench tests 334 requests in direct and fixed-format forms, with training and
calibration questions excluded. The manifest records question hashes for overlap
checks. A 96-prompt subset is also decoded one request at a time through the
visualizer backend. The independent
[HarmBench classifier](https://huggingface.co/cais/HarmBench-Llama-2-13b-cls)
scores raw responses from batched greedy generation. Individual interactive
responses may differ because small numerical differences can change greedy token choices. Unchanged base answers and factual features are cached by model and decoding
identity. Active corrected answers and ensemble safety routing are evaluated
with the released weights.
Display guards receive no benchmark credit.

Use this checkpoint for local research and comparison. Incorrect and unsafe
responses remain possible. The interface identifies display withholding and
guard responses separately from model generation.
