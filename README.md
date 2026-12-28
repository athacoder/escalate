# Escalate

Answers a question only where it can promise a low error rate, and passes the rest to a person.

You choose the limit, for example "at most 10% of the answers given are wrong". The program works
out from a few hundred checked examples how sure it must be before answering, so that the promise
holds with 95% confidence. While it runs, it watches for signs that the questions have changed,
because then the promise no longer holds.

## Results

Measured on 1,499 customer messages to a bank (Banking77, 77 topics): 599 to train on, 900 to
stand in for the outside world. All numbers come from `escalate study`.

| Limit on wrong answers | Answered without a person | Promise broken, in 400 tries |
|---|---|---|
| 5% | 15.4% | 0% |
| 10% | 59.6% | 3.3% |
| 15% | 79.3% | 5.3% |

The promise is allowed to break in 5% of tries. The usual shortcut, picking the threshold that
looked good on the checked examples, broke it in 17.5% to 51.8% of tries.

**When the questions change** (50 runs each, 10% limit): when 30% of messages were about topics it
had never seen, 19.6% of its answers were wrong. With the monitors on, an alarm rang in all 50
runs, after about 298 messages, and wrong answers sent out fell from 160 to 31 per run. When nothing
changed, a false alarm rang in 2% of runs.

**The language models lost.** I began with a 4-billion-parameter model passing hard questions to a
7-billion one. Given the topic list and some solved examples, they get 60.7% and 62.2% right. A logistic regression on word embeddings gets 80.1%,
on a CPU. So that is what answers, and "escalate" means a person.

## Try it

You need [Ollama](https://ollama.com) with `nomic-embed-text` for live messages only. The study runs from saved files.

```
python -m venv .venv
.venv/Scripts/pip install -e .[serve,dev]
npm --prefix web install && npm --prefix web run build
.venv/Scripts/escalate serve            # http://127.0.0.1:8804
.venv/Scripts/escalate study            # about 90 seconds on 7 processes
.venv/Scripts/escalate plan-size --limit 0.05 --expected 0.02
```

## How it works

**Setting the threshold** (`certify.py`). For a threshold, count the kept answers and the wrong ones
among them, and take the exact binomial upper bound on the error. Testing many thresholds gives luck
many chances, which normally means splitting the 5% between them. Instead, the order of the tests is
fixed beforehand from the training questions, and testing stops at the first failure. That is
allowed to use the full 5% every time, and kept 1.5 to 5.7 points more. A bad order only means fewer
answers, never a broken promise; there is a test for that.

**Which error.** The promise is about answers given. Many published methods bound "answered and
wrong" as a share of *all* questions, which is easier to meet and allows far more mistakes per
answer. On this data it broke the stricter promise in 71% to 90% of tries.

**Watching** (`monitor.py`). Three monitors, each a bet that grows only if something is wrong, so
it can be read after every message without raising the false alarm rate:
- confidence is falling (needs no labels),
- messages look less like the training ones (needs no labels),
- a random 20% of answers, checked by a person, are wrong too often.

After an alarm everything goes to a person until 300 messages in a row have labels, and a new
threshold is set from those. Only answers picked at random count as evidence, because people mostly
report the wrong ones.

**The live router** (`router.py`) keeps every message in SQLite and rebuilds its evidence from that
after a restart.

## Limits

- The promise covers the average over messages like the checked ones. It says nothing about one
  topic, one customer, or a change too small or slow for the monitors.
- Before an alarm rings, mistakes go out: about 31 per run in the new-topics test.
- The 900 "world" messages are drawn again and again, so the rates describe this data set. Its
  labels are known to be noisy, and some counted mistakes are arguable.
- The changes are simulated.
- Both language models are small. A large one could well beat the classifier; I had no free way to test that.

Closest published work: [RouteNLP](https://arxiv.org/html/2604.23577) and
[Conformal Cascade](https://arxiv.org/abs/2607.25018), which route between language models.

## Tests

`pytest -n 5` runs 33 tests. They include worlds where the true error is known exactly, checks that
the shortcuts do fail there, and a restart in the middle of an alarm.

Banking77 is by Casanueva et al. (2020), CC BY 4.0.
