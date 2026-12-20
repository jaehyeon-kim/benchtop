# Judge

The judge `names_day_and_value` checks one thing code cannot: that every PM2.5 value in an answer is stated with the day it is for. "Saturday's 13.3" passes, and "13.3, a little higher" fails. This page says how the judge was checked against labelled answers, how its prompt was improved, and how its pass rate is corrected. The code is `judge` in `airq/app/judge.py` and `airq/app/judge_check.py`.

## Labelled answers

`airq/app/judge_labels.json` holds 100 answers with a pass or fail label, 50 of each. No person or model labelled an answer after reading it. Each label is known from how the answer was written:

- A pass answer follows the shapes the assistant gives for each kind of question (a forecast, a comparison, a past measurement, several days, the worst or cleanest day, the models' error, and a decline). It names the day of every value it states. An answer about the models' error over 30 days, and an answer that declines, state no value of a day, so they pass.
- A fail answer is a pass answer with one fault planted: the day of a value removed ("The forecast PM2.5 is 12.5"), or made vague ("Later: 15.7", "an earlier reading of 14.0"). Its `fault` field says which value lost its day. Some pass answers have two fail answers, with different faults.

Each answer has a `split`, and a pass answer and the fail answers built from it share one, so no fail answer in test is a copy of a pass answer the judge saw. The test answers also use sentence forms and words that the train and dev answers do not: with dates, day and month names, and numbers replaced by placeholders, no test answer is 0.85 or more like a train or dev answer by Python's `difflib.SequenceMatcher`, and a test checks this:

| Split | Answers | Pass | Fail | Used for |
|---|---|---|---|---|
| train | 16 | 8 | 8 | the examples in the judge's prompt |
| dev | 42 | 21 | 21 | improving the prompt |
| test | 42 | 21 | 21 | the judge's rates, run once |

## Judge check

A judge check runs the judge on one split through `mlflow.genai.evaluate`, inside a run in MLflow's experiment `airq-judge`. The run is tagged with the judge model, the split and whether the judge is the base or the aligned one, and logs:

- the true positive rate (TPR), the share of pass answers the judge passes, and the true negative rate (TNR), the share of fail answers it fails;
- the size of each split;
- the seconds a verdict and the memory Ollama holds for the judge;
- every verdict (`verdicts.json`) and every disagreement with its reason (`disagreements.json`).

A missing verdict, such as a reply that could not be read, counts as a disagreement. Run it again when the judge's prompt or model changes, or when the assistant's answers change shape, first on dev and then once on test:

```bash
python -m airq.app.evaluation judge-check --split dev
python -m airq.app.evaluation judge-check --split test
python -m airq.app.evaluation judge-check --split dev --judge-model ollama:/<tag>   # another judge model
```

The command prints the rates, then one line for each disagreement with the judge's reason.

## Prompt versions

The prompt was improved on dev only, one change at a time, after reading every disagreement. Each row is one run on dev with `qwen3.5:9b-q4_K_M`, and `tests/judge_runs.jsonl` keeps each run's rates:

| Version | Change | Why | Dev TPR | Dev TNR | Run |
|---|---|---|---|---|---|
| 1 | One sentence of rule: every value comes with its day, and a weekday, a date or yesterday, today or tomorrow names a day | The first prompt | 0.81 | 1.0 | 787943d4 |
| 2 | The rule as a list (what a value is, what names a day, words that do not, the models' error needs no day, an answer with no value passes) and the 16 train answers as examples | The judge wanted a date beside a weekday, wanted a day for the models' error, and failed a decline | 0.905 | 1.0 | 84fa6673 |
| 3 | The day can come before or after its value, in any wording, with made-up examples such as "Friday's 10.1" | The judge missed "Saturday's 13.3" and "on Sunday 14.9" | 0.905 | 1.0 | 5b7ef155 |
| 4 | The reason lists each value with its day | The same two misses | 0.905 | 0.952 | 8720960b |
| 5 | The reason is written before the verdict (`generate_rationale_first=True` in `make_judge`), and a day named only in the question does not count | In version 4 the reasons said every value had its day while the verdicts said false, because the verdict came first; and one fail passed on the question's "tomorrow" | 0.952 | 1.0 | 57612354 |
| 6 | A reply limit of 800 tokens instead of 300 | In version 5 one reply ran past 300 tokens, so it could not be read and had no verdict | 1.0 | 1.0 | 3880f35f |
| 7 | A reply limit of 2000 tokens instead of 800 | In an evaluation of the assistant, one reply argued whether "Tuesday's 13.6" needed a date and ran past 800 tokens, so it had no verdict. A sentence in the rule saying that a weekday alone names the day was tried instead, and it lowered the TNR to 0.952, because the judge then took the day from the question | 1.0 | 1.0 | 9eda49fd |

No label was changed: no disagreement showed an answer whose label broke the rule it was built by.

## Test rates

Version 6 ran once on the first test answers, and gave TPR 1.0 and TNR 1.0. A review then found that 12 of those 42 answers were near copies of train or dev answers, two of them the same sentence with another day and value, so the rates measured the prompt on sentence forms it was tuned on. The 16 answers of the 8 test groups with a near copy were rewritten in new sentence forms, each group keeping its pass answer, its fail answer and its split, and version 6 ran once on the rewritten test answers. Version 7, which only raises the reply limit, ran once on them too. The aligned judge (see Alignment) ran once on each. Each row is one run, kept in `tests/judge_runs.jsonl`:

| Test answers | Judge | TPR | TNR | Seconds a verdict | Memory (GB) | Run |
|---|---|---|---|---|---|---|
| first | version 6 | 1.0 | 1.0 | 3.23 | 5.0 | 6cb18d6c |
| first | version 6, aligned | 1.0 | 0.952 | 3.0 | 5.0 | 781402b4 |
| rewritten | version 6 | 1.0 | 1.0 | 3.0 | 5.0 | 81a9e8e6 |
| rewritten | version 6, aligned | 1.0 | 0.952 | 2.85 | 5.0 | 0e1b886c |
| rewritten | version 7 | 1.0 | 1.0 | 2.66 | 5.0 | f3a284d8 |

The judge's test rates are those of version 7 on the rewritten answers, TPR 1.0 and TNR 1.0. Both are above the 0.80 a check needs before it may decide anything. The test answers come from the same construction as train and dev, so the rates measure agreement with these labels. When the assistant's answers take a shape the labels lack, add labelled answers of that shape and check again.

## Corrected pass rate

A judge that misses some passes and some fails gives a pass rate that is off by a known amount. With the test rates, the corrected rate is (raw + TNR − 1) ÷ (TPR + TNR − 1), the Rogan-Gladen formula. `judgy` computes it, and resamples the test verdicts to give a 95% interval. `run` and `report` print it after the scores, from the newest test check of the judge model. Before any test check, they print that the rate is not corrected. With test rates of 1.0, the corrected rate equals the raw rate and the interval has no width.

## Alignment

MLflow's `align()` improves a judge from people's labels on its traces. `judge-check --align` takes the traces of the newest check on dev, logs each dev label on its trace as a person's feedback with the judge's name, runs `align()` once with MLflow's MemAlign, and checks the aligned judge on test. MemAlign writes the judge's guidelines with `AIRQ_ALIGN_MODEL` and finds similar examples with the embedding model `AIRQ_EMBEDDING_MODEL` (by default `qwen3-embedding:0.6b`). MemAlign turns thinking on in the model that writes the guidelines, so a local judge gets the assistant's model, `qwen3:4b-instruct`, which does not think, and a hosted judge writes its own. Without a check on dev, the command runs one first:

```bash
ollama pull qwen3-embedding:0.6b
python -m airq.app.evaluation judge-check --split test --align
```

Each run of `align()` on the 42 dev labels gave an aligned judge with a TPR of 1.0 and a TNR of 0.952, and each passed one fail answer by taking the day from the question. On the first test answers, with the judge model writing the guidelines, it passed "For that day the forecast PM2.5 is 15.7". On the rewritten test answers, with `qwen3:4b-instruct` writing them, it passed "The forecast is 12.5 micrograms per cubic metre of PM2.5, about the same as usual"; that run took 258 seconds with its check on dev. Both rates are lower than the judge's own 1.0 and 1.0 on the same answers, so the aligned judge is not kept, and the evaluation uses the judge built by `judge`.
