# Models

Which local model should the assistant run on? A larger model needs more memory and answers more slowly, so it is worth running only when it answers more questions right. The model test measures that for this assistant: it evaluates one prompt version on several models and prints one row for each.

## Compare four local models

The test needs the state the README's AI side leaves: forecasts for the last 60 days, prompt version 2 and the evaluation set. Pull the three extra models, then run the test on prompt version 2:

```bash
ollama pull qwen3.5:2b
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
python -m airq.app.evaluation model-test --prompt 2 --models ollama:qwen3:4b-instruct ollama:qwen3.5:2b ollama:qwen3.5:4b ollama:qwen3.5:9b
```

Each model answers every question of the evaluation set, scored by the two code scorers and no judge. The run below used a set of 56 questions. After the README's feedback step, yours has 57. Ollama then frees the model's memory before the next one runs. The test took about 6 minutes in the run below, on 9 December 2026, with the README's data and seed 42:

```text
                   model  value_correct  tool_called  seconds  tokens  memory_gb
ollama:qwen3:4b-instruct          1.000        1.000     1.97    1754        3.9
       ollama:qwen3.5:2b          0.804        0.929     2.20    2132        8.4
       ollama:qwen3.5:4b          1.000        1.000     2.81    2016       12.6
       ollama:qwen3.5:9b          1.000        1.000     3.65    2028       16.3
```

- **`value_correct` and `tool_called`** are the share of the answers that the scorers pass, as in the README's evaluation.
- **`seconds`** is the mean time of one answer, and it depends on your machine.
- **`tokens`** is the mean number of tokens the model reads and writes for one answer.
- **`memory_gb`** is the memory Ollama holds for the model with the 8192-token context, as its `/api/ps` reports it at the end of the model's run.

## Which model the assistant uses

`qwen3:4b-instruct` stays the default (`AIRQ_MODEL` in `airq/core/config.py`). It answers every question right, as the two larger models do, and it is the fastest and needs the least memory. `qwen3.5:2b` misses about one value in five, so the smallest model is not enough.

Memory does not follow the parameter count: `qwen3.5:2b` holds 8.4 GB, more than twice the default's 3.9 GB. `ollama show` gives what differs between the builds. `qwen3:4b-instruct` is a text-only model in 4-bit `Q4_K_M`, and the `qwen3.5` tags are models that also read images, in 8-bit `mxfp8` (2b) or 4-bit `nvfp4` (4b and 9b).

The qwen3.5 models think before they answer by default, as `ollama show` lists. The assistant turns thinking off for every Ollama model (`openai_reasoning_effort` set to `none` in `build_agent`, `airq/app/assistant.py`), because each answer is a short lookup.

## Test your own model

A model that supports tool calls can run the assistant. Add it to `--models` by its Pydantic AI name: `ollama:<tag>` after `ollama pull <tag>`, or a hosted model such as `openai:<model>` with `OPENAI_API_KEY` set. Another provider needs its Pydantic AI extra installed first, such as `pydantic-ai-slim[anthropic]` for `anthropic:<model>`, because `requirements.txt` installs the OpenAI one only. To use it in the app and the commands, set it before starting them:

```bash
export AIRQ_MODEL=ollama:qwen3.5:4b
python -m airq.app.ui
```

The judge is a separate setting, `AIRQ_JUDGE_MODEL`, and stays `qwen3.5:9b-q4_K_M`. An evaluation with the judge loads the assistant's model and the judge together, so it needs more than 16 GB of memory for Ollama. With less, evaluate with `--no-judge`, which leaves the gate unchanged because the gate reads `value_correct` only.
