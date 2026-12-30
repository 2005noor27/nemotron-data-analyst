# Nemotron Data Analyst

A Streamlit app where an AI agent answers questions about a CSV file.
You upload a CSV (or use the penguins sample) and ask a question. NVIDIA Nemotron 3 Ultra writes Python,
the app runs it, errors go back to the model so it can fix them, and the app shows every step,
the charts and a short report.

## How it works

- `agent.py`: the agent loop. The model calls a `run_python` tool (function calling). If the API refuses tools,
  it falls back to code written in a ```python block.
- Code runs in a separate worker process with a 60-second limit per run. The process gets a clean environment,
  so the code cannot read the app's secrets from environment variables. A slow or crashing run is stopped
  and the worker restarts.
- At most 6 code runs per question and 10 questions per visitor session.

## Security: read before you publish

The app runs Python that a model wrote, on the server. Anyone who gets in can make it run code
and spend your NVIDIA key. So:

- The app asks for a password (`APP_PASSWORD`). Share it only with people you trust.
- Keep the NVIDIA key only in the app's secrets, never in the code or on GitHub.
- The worker is not a full sandbox: code could still read files on the server. Don't put anything
  private on the server, and change the key if you think it leaked.
- Running the app on your own laptop runs model code on your laptop. Prefer the cloud deploy.

## Secrets

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` for local runs,
or paste its lines into Streamlit Cloud (App settings > Secrets):

```toml
NVIDIA_API_KEY = "nvapi-..."
APP_PASSWORD = "a-long-password"
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository. `.gitignore` keeps `secrets.toml` out.
2. On share.streamlit.io, create an app from that repository with `app.py` as the main file.
3. Before the first run, open Advanced settings > Secrets and paste your two secrets.
4. Deploy, open the link, and enter the password.
