# MemeForge
Interactive AI meme generator — Generative AI final project.

Upload one to three reference images, enter an idea, select a humor style and generate four alternatives. Refine a selected meme with feedback or edit captions manually, browse recent rounds and export PNG files.

## Run locally
Install `pip install -r requirements.txt`. Create `.streamlit/secrets.toml` with `GROQ_API_KEY = "YOUR_KEY"` (never commit it). Run `python -m streamlit run app.py`.

## Deploy
Push the source files to GitHub, create a Streamlit Community Cloud app with `app.py` as the entry point, and add the Groq key in Advanced settings / Secrets.

## Architecture and limitations
Qwen analyzes a reference template; GPT-OSS generates structured captions and effect settings; Pillow renders images. Image transformation uses conventional AI-directed effects, not a generative image editing model. History and image analysis caching are session-local. Free hosting may sleep; visitors share the configured Groq quota. Uploaded references and prompts are sent to Groq. Do not upload sensitive images.

## History
Use the history dropdown or Undo/Redo above the gallery to navigate up to five generated rounds without AI requests. Refining an earlier round discards later rounds; starting a new generation clears history. Manual edits affect the final download, not generation history. AI usage evidence is documented separately during development.
