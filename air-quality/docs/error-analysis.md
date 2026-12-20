# Error analysis

The evaluation's scores say how often the assistant is right on the questions it already has. They do not say how it goes wrong, or whether the questions and the checks cover the ways it does. An error analysis reads the answers themselves: an open note on each answer that failed or looks doubtful, the notes grouped into failure modes, and each mode counted. Each mode then gets a fix, a check or a question, so the next evaluation measures it.

## Traces read

117 traces, read one by one on 21 Dec 2026:

- the 56 answers of an evaluation of prompt version 1 (run `94dd756b44ce427cbabb921565e0c54f`);
- the 56 answers of an evaluation of prompt version 2 (run `2b48a5a82b7d406e8571c3485cc8c65c`);
- 5 answers from the command line and the app, one of them asked after the Airflow section's clean-up, when only one model had scored forecasts.

`value_correct`, `tool_called` and the judge failed 8 of the 112 evaluation answers. Reading every answer found 9 more among them that passed every check and were still wrong, and 1 among the 5 others.

## Failure modes

| Failure mode | Answers | Prompt | Caught before | What changed |
|---|---|---|---|---|
| The level called "good" or "clean" with nothing to go on, as "15.9 micrograms per cubic metre, which is considered good" | 8 | v1 4, v2 4 | no | `get_observed` says whether each day's measured mean is above or within the WHO's 24-hour guideline for PM2.5, 15 micrograms per cubic metre, so the model does not choose a word itself. Its sentence has no number, so the guideline is not read as a day's value |
| A range answered for some of its days, as two days for "tomorrow and the next two days" | 4 | v1 | yes, `value_correct` | none: prompt version 2's rule on ranges fixes it, and the gate measures it |
| The worst of three days chosen from two of them | 2 | v1 | yes, `value_correct` | none: prompt version 2's rule on "which day" questions fixes it |
| A wrong date beside the right day, as "Yesterday, June 2026" for a day in December | 1 | v1 | no | the code scorer `dates_right` checks every date an answer writes against the days the question covers, and the weekday written before a date |
| One model said to be the more accurate when only it had scored forecasts | 1 | v2, app | no | `get_model_error` says when only one model has scored forecasts that neither can be called more accurate, with that model's error. A first line that only said the two could not be compared still drew "the challenger has been more accurate" in the results check |
| A right comparison failed by the scorer: in "lower ... compared to Tuesday's 13.6, which means cleaner air on Sunday", Tuesday was read as the subject of "cleaner" | 1 | v2 | wrongly, `value_correct` | a day named after "compared to" or "compared with" is the day compared with, as after "than" |
| A right answer about the models' errors failed by the judge, which read "no day-specific values" as a fault | 1 | v2 | wrongly, the judge | the answer is a labelled trace for the judge, which is checked again on it ([judge.md](judge.md)) |
| Found in the results check that followed: a list of three days answered with only the lowest and the highest, copied from `get_forecast`'s last line | 1 | v2 | yes, `value_correct` | the last line of `get_forecast` carries every day's value as well as the lowest and the highest |
| Found in the results check: an answer that named the day of both its values failed by the judge, because the question asked for three days | 1 | v1 | wrongly, the judge | the judge's rule says only the values the answer states are checked, and two trace answers that leave out a day joined its labels |
| Found in the results check: a day the question never asked about, "Saturday, November 28, 2026, has no forecast available" | 1 | v1 | yes, the new `dates_right` | none: the new check caught it |

A latent fault was found in the scorer while reading the answers: a date written with a month name, as "November 25, 2026", gave its numbers to `value_correct`, so for a "worst day" question the year would have been read as the highest level. Dates with a month name are now left out of the numbers.

## Questions

Each mode already has questions in the evaluation set: "How bad was the air 3 days ago?" and "What was PM2.5 yesterday?" are the questions of the first and fourth modes, and the ranges, the "which day" questions and the comparisons are those of the others. The one-model case cannot be a question, because the evaluation's expected values follow the stack's current champion and challenger, so a test of `get_model_error` covers it. No question was added.
