<!--

    Copyright 2026 Dukehoff GmbH
    SPDX-License-Identifier: Apache-2.0

-->
# Contributing to dukehoff-decide

Thanks for your interest. Bug reports with a reproduction (the output type, the backend and model, what you
expected) help most; pull requests are welcome too. For results on a new dataset or backend, open an issue
first, so we can agree on how to measure them.

## Contributor license agreement

Before we can merge your first pull request, you sign a contributor license agreement (CLA) with
Dukehoff GmbH, based on the standard [Harmony agreements](https://www.harmonyagreements.org/): the
[individual](https://github.com/dukehoff-gmbh/cla/blob/main/individual-cla.md) or, for work done for
an employer, the [entity](https://github.com/dukehoff-gmbh/cla/blob/main/entity-cla.md) agreement
(details in [dukehoff-gmbh/cla](https://github.com/dukehoff-gmbh/cla)).

- **You keep the copyright** of your contribution and may use it as you like. You grant Dukehoff GmbH
  a non-exclusive license to distribute it, also under other licenses than the Apache License 2.0;
  in return, your contribution always stays available under the Apache License 2.0.
- **One signature covers all projects** of Dukehoff GmbH.
- **Signing:** on your first pull request a bot comments with the link to the agreement. Read it, then
  post the sentence the bot names as a comment; `recheck` checks again.
- **Work done for an employer:** your employer signs the entity version first (an authorized
  signatory, by email to opensource@dukehoff.com); we then add you.
- **Your data:** we keep your GitHub login and id, the pull request and the time of signing, in a
  private repository of Dukehoff GmbH, as the record of the agreement, for as long as we distribute
  your contribution.

## Building and testing

You need a JDK 21 or newer and Maven.

```sh
mvn verify          # all modules and their unit tests; no model and no network needed
```

The live tests run only against a model server: `OpenAiBackendLiveTest` when
`DUKEHOFF_DECIDE_OPENAI_BASE_URL` and `DUKEHOFF_DECIDE_OPENAI_MODEL` are set, for example with a local
llama.cpp server:

```sh
llama-server -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M --port 8080
DUKEHOFF_DECIDE_OPENAI_BASE_URL=http://localhost:8080/v1 \
DUKEHOFF_DECIDE_OPENAI_MODEL=qwen2.5-1.5b-instruct-q4_k_m mvn verify
```

The numbers in the README come from `dukehoff-decide-showcase`; how to rerun them is in
[Running the showcase](README.md#running-the-showcase). It downloads public datasets into a local cache.

## Rules for code

- Java 21, match the existing style.
- `dukehoff-decide-core` has no runtime dependencies. A new backend goes into its own module and may use
  `java.net.http` and a JSON library.
- Backends stay dumb: they return raw log-probabilities per option; calibration and thresholds belong to the
  core.
- Every Java file carries the license header (`license-header.txt`). The build checks it
  (`license-maven-plugin`, in `validate`); `mvn license:format` adds it to new files.
- Public API changes come with javadoc; the release build runs javadoc with doclint
  (`mvn -Prelease -Dgpg.skip -DskipTests verify`, as CI does).
- Never commit datasets, embedding caches or score caches: several datasets may not be redistributed.
- A claim about accuracy or speed in the README needs the run that produced it: dataset, seeds, model and
  quantisation, hardware.
- Small, focused commits with a message that says why.

## Releasing (maintainers)

See [RELEASING.md](RELEASING.md).

## Reporting security issues

Please report vulnerabilities privately through GitHub's "Report a vulnerability" button on the
repository's Security tab, not in a public issue.
