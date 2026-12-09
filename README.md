# Halo Competition

Competition projects by Divyanshu. The project directories contain the implementation, evaluation code, and benchmark evidence. Halo training and optimization projects share the upstream runtime. Each submission directory records its exact public commit in `SUBMISSION_REVISION`.

| Project | What it does | Entry |
| --- | --- | --- |
| [ArrowFlow](projects/arrowflow) | Speeds up text preparation in Halo. Includes the changed runtime files, correctness tests and baseline/candidate measurements. | [Hugging Face optimization and Modal](https://github.com/sdivyanshu90/halo/tree/arrowflow-opt-hf) |
| [TokenRelay](projects/tokenrelay) | Profiles tokenizer scheduling and independently reproduces ArrowFlow on Modal. Includes the offline reviewer, replay tools and token-integrity fixture. | Component of the ArrowFlow Modal entry |
| [SpecWitness](projects/specwitness) | Trains a model to identify behavioral regressions and checks its predictions against executable references. | [Hugging Face post-training](https://github.com/sdivyanshu90/halo/tree/work) |
| [DataSuture](projects/datasuture) | Trains and evaluates a model that repairs SQL, preserves valid queries, or requests clarification. | [Mistral post-training](https://github.com/sdivyanshu90/halo/tree/datasuture-ft-mistral) |

## Work with a full Halo checkout

From the monorepo root, run the following with a new destination directory. Choose `arrowflow`, `specwitness`, or `datasuture`. The helper checks out the pinned public submission and copies the project files from this monorepo into it, including local edits. Use the resulting checkout for commands that expect Halo at the repository root.

```sh
tools/checkout-submission arrowflow ../halo-arrowflow
cd ../halo-arrowflow
cat competition/SUBMISSION.md
```

Each project's [official submission branch](https://github.com/sdivyanshu90/halo/branches) carries its judged manifest, writeup and full source history. The copies of the manifests here describe those submissions.

## Local checks

Run each block from the monorepo root.

```sh
(cd projects/specwitness && python3 -m unittest discover -s tests)
```

```sh
(cd projects/datasuture && python3 -m pip install -r requirements-dev.txt && python3 -m pytest)
```

```sh
(cd projects/tokenrelay && python3 -m unittest discover -s profiling)
(cd projects/tokenrelay && python3 reviewer/review.py --export /tmp/tokenrelay-review.html)
```

Open the exported HTML file to inspect the replay offline. For the original Halo runtime license and its Apache terms, see [licenses/halo](licenses/halo). DataSuture also includes its [project license](projects/datasuture/datasuture/LICENSE).
