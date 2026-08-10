FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /job
COPY content_automation/requirements.txt /job/content_automation/requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r /job/content_automation/requirements.txt

# Deliberately copy only the deterministic engine and content worker.  The
# production frontend, authentication, billing and Stripe code are absent.
COPY backtester_v5.py quant_script.py price_action_features.py portfolio_engine.py feature_system_prompt.py litescript_system_prompt.py litescript_education.py education_curriculum.py research_features.py research_outcomes.py /job/
COPY content_automation /job/content_automation

ARG JOB_TARGET=generator
ENV JOB_TARGET=${JOB_TARGET}
CMD ["sh", "-c", "python -m content_automation.${JOB_TARGET}_job"]
