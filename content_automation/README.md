# PocketQuant content automation

This is a separate batch application, not a route inside PocketQuant. It uses
the existing deterministic compiler/backtester through a narrow adapter and is
deployed to the isolated `pocketquant-content-20260810` Google Cloud project.

Daily flow:

1. `generator_job` chooses a deterministic random complexity tier for the date.
2. GPT-5.6 Sol writes one auditable LiteScript strategy.
3. The unchanged PocketQuant compiler and simulator run it.
4. The job renders evidence charts, then GPT-5.6 Sol produces a four-slide plan.
5. A deterministic renderer inserts verified metrics and writes four PNGs.
6. `publisher_job` publishes the ready manifest through Meta's official API.

Technical generation failures retry up to three times. Negative performance is
not a failure and is never silently discarded. Date-keyed manifests make both
jobs idempotent.

## Local dry run

Set `OPENAI_API_KEY`, then:

```powershell
$env:CONTENT_DRY_RUN='true'
python -m content_automation.generator_job
python -m content_automation.publisher_job
```

The second command does not contact Instagram in dry-run mode.
