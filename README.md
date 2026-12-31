# Can you trust an LLM judge?

Trace & Tensor | AI Evals From Scratch

On 100 simulated retail tasks, the judge with more evidence and a stricter rubric matched more benchmark labels but let four additional failures through.

| Judge | Agreement | Failed tasks passed | Successful tasks rejected |
| --- | ---: | ---: | ---: |
| Task and last reply | 60/100 | 13/35 | 27/65 |
| Task, shortened trace and rubric | 74/100 | 17/35 | 9/65 |

## Reproduce the analysis

Run these commands from the repository root with Python 3.10 or newer. The included scores and notes let you reproduce the tables offline with the standard library.

```sh
python experiment/score.py
python experiment/coding.py
python verify.py
```

See [task-level measurements](out/measurements.csv), [exploratory notes](out/open-coding.csv) and [threshold results](src/results.json). The topic labels in coding.py are fixed editorial assignments for this sample. Revisit them for any new annotations.

## Data and limitations

- Source is Sierra's [historical GPT-4o retail trajectories](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories/gpt-4o-retail.json), redistributed under the included MIT license in data/LICENSE.txt. experiment/fetch.py retrieves a missing copy. These are archived agent runs with simulated customers and store tools. They are not private customer logs or the latest benchmark.
- The [benchmark paper](https://arxiv.org/abs/2406.12045) and [reward implementation](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/base.py) explain reference outcomes. Treat rewards as the benchmark labels. There was no independent human panel.
- Only trial 0 is used. Development IDs 100–114, test IDs 0–99. Similar tasks may cross the boundary. This convenience split is neither random nor a production estimate. The judge saw the benchmark customer instructions, including conditions a deployed system might not know. Pretraining overlap is unknown.
- A sees the task and last nonempty assistant message. B sees the task, user and assistant messages limited to 520 characters each, up to 350 characters of each non-think tool call's arguments and 220 per result. B also receives additional criteria. The comparison is a joint change. No causal claim about context alone follows. No reward, expected action list or required-output key is included in the prompts.
- Yes and No are compared using their next-token logits. The score is a two-choice softmax. On development, choose the cutoff with fewest errors from 0.1 through 0.9, breaking ties toward 0.5. This is decision threshold selection, not a fitted probability calibration model. B at 0.5 and 0.7 made identical test decisions.
- Open coding here is AI-assisted. Qwen drafted observations separately from the predictions. The editorial grouping in experiment/coding.py assigns one topic per note after reading them. Only selected examples were checked against the raw runs. Some drafts are inaccurate, as shown in task 37. Category counts describe the notes, not underlying failure incidence. The notes were not used to tune the tested judge.
- A had 38 correct passes, 13 false passes, 27 false rejections and 22 correct rejections. B had 56, 17, 9 and 18. Cost model assumes a correct decision has zero cost and a false rejection costs one. At missed-failure cost x, totals are 27 + 13x and 9 + 17x. This ignores inference costs. The example breaks even at 4.5.
- Task 32 has a required tracking ID at zero-based offset 411 of a tool response. Restoring that field is a proposed follow-up, not a measured improvement. After reviewing the test results, use fresh cases for any future validation.

## Optional GPU inference

Used local qwen_3_4b.safetensors from ComfyUI with tied embeddings, Qwen3-4B configuration and tokenizer at revision 1cfa9a7208912126459214e8b04321603b3df60c, Transformers 5.21.0, CUDA, bfloat16, thinking disabled, batches of four. The exact origin of the local weight conversion was not independently verified. Model weights are excluded. In a separate copy with an appropriate CUDA PyTorch build, transformers, safetensors and the same local weights, run `python experiment/model.py PATH_TO_WEIGHTS` on the same volume. This creates a hard link and fetches tokenizer/config files from [Qwen](https://huggingface.co/Qwen/Qwen3-4B). Treat the link as read-only. Judge predictions are cached. In a fresh copy without data/reply.json, data/trace.json and data/notes.json, run `python experiment/judge.py reply trace notes`. Small numerical or text differences are possible across hardware and model revisions.

## Episode 3 — Precision, recall and review budgets

Run these commands from the repository root with Python 3.10+ and the standard library. They reuse the archived predictions in [measurements.csv](out/measurements.csv). No model or network access is needed.

~~~sh
python experiment/metrics.py --budget 27
python -m unittest experiment.test_metrics
~~~

Failure is positive. A flag is a prediction of failure. Both benchmark and judge fields use 0 for failure. The 15 development cases are excluded. The original comparison uses reply_pass and tuned_pass.

| Original cutoff | Flags | Catches (TP) | False alarms (FP) | Misses (FN) | Correct passes (TN) | Accuracy | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reply |49|22|27|13|38|60%|44.9%|62.9%|52.4%|58.2%|
| Trace |27|18|9|17|56|74%|66.7%|51.4%|58.1%|53.9%|

Precision = TP / (TP + FP). Recall = TP / (TP + FN). F1 = 2TP / (2TP + FP + FN). F2 = 5TP / (5TP + FP + 4FN). Undefined ratios appear as null. F2 gives misses more weight in the formula. It does not estimate business costs.

The JSON includes original decisions in aggregate, caught-failure overlap by task ID, and results at a fixed review budget. Choose an integer from 0 to 100. The script takes the lowest pass scores first, breaking ties by numeric task ID and marking any tie across the boundary. At 27 reviews there is no boundary tie. The reply judge finds 15 failures and the trace judge finds 18. The reply judge's 22 extra original flags account for seven additional catches.

This is retrospective. We picked 27 because it was the smaller observed queue. Equal counts assume comparable review effort. For a launch decision, choose a budget and acceptable miss rate in advance, then evaluate on fresh tasks.
