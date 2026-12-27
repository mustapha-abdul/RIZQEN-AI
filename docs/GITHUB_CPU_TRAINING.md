# Running RIZQEN training on GitHub's free CPU runner

The repository includes a manual GitHub Actions workflow named
**RIZQEN CPU training**. It trains the small randomly initialized prototype
on GitHub-hosted Ubuntu CPU hardware and uploads the checkpoint as a
short-lived workflow artifact.

## Start a run

1. Open the repository's **Actions** tab.
2. Select **RIZQEN CPU training**.
3. Choose **Run workflow**.
4. Start with 10 or 20 steps and context length 32 or 64.
5. Open the completed run and download the `rizqen-cpu-checkpoint` artifact.

The workflow uses the original, tiny `data/smoke_corpus.txt` file only to
test the training mechanics. It is not a meaningful pretraining dataset and
will not produce an assistant with useful general knowledge.

## Cost and limits

Standard GitHub-hosted runners are free for public repositories, but GitHub
still applies usage policies, job timeouts and artifact storage/retention
limits. Do not use larger runners or add paid services. Check the repository
owner's Actions usage and billing settings before longer experiments.
See https://docs.github.com/en/actions/concepts/billing-and-usage and
https://docs.github.com/en/billing/concepts/product-billing/github-actions.

## What this can and cannot do

This is a CPU smoke-test environment. It can prove that our training code
runs and produces a checkpoint. It cannot economically pretrain a capable
general-purpose foundation model. Meaningful pretraining needs much larger
licensed datasets, substantial compute, a more efficient tokenizer and
careful evaluation. Keep the checkpoint as an experiment, not a deployed
assistant.
