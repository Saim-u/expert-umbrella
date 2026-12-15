# Frontend Deployment (Streamlit Community Cloud)

DocuChat frontend is a Streamlit application. Live app:
https://saim-doccu.streamlit.app/

## Streamlit Cloud Secrets

Open **App settings → Secrets** and paste:

```toml
GROQ_API_KEY = "gsk_..."
USE_OLLAMA = "false"
LLM_MODEL = "llama-3.3-70b-versatile"
```

You can also set `LLM_PROVIDER = "groq"` (or `"offline"`) to force a provider.
With only `GROQ_API_KEY` set, the app turns Groq on automatically.

After you save Secrets, click **Reboot app**, then hard refresh the browser
(**Ctrl+Shift+R** on Windows/Linux, **Cmd+Shift+R** on Mac).

The app copies these secrets into the environment before the backend loads
them, so no code change is needed. Keys are never printed or logged.

## Model guidance

Use a current Groq model, for example:

* `llama-3.3-70b-versatile` (default)
* `llama-3.1-8b-instant`
* `openai/gpt-oss-20b`
* `openai/gpt-oss-120b`
* `qwen/qwen3-32b`

Old values such as `qwen/qwen3.8-27b` do not exist on Groq. The app replaces
them with the default. When a key is present, the app checks the model against
Groq `/v1/models` and falls back to a valid default if needed.

## No key: offline mode

Leave Secrets empty to run without a key. Upload, chunking, retrieval,
citations, and extractive answers all work offline. The sidebar shows an amber
badge: `Offline · Extractive mode (no LLM key)`.

## Quick test in the sidebar

For a quick test without editing Secrets, open the sidebar **LLM Settings**
expander:

1. Paste a Groq key in the password field.
2. Keep or type a model (default `llama-3.3-70b-versatile`).
3. Optional: click **Fetch models** to list valid IDs from Groq.
4. Optional: click **Test Connection** to send a tiny prompt.
5. Click **Apply / Save**.

The sidebar key is session-only. It is lost on refresh and is not saved to
Secrets. To keep it, also add it to App secrets.
