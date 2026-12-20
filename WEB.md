# Ask Hoosier Health Matters

Run the standalone site from the repository root with Python 3.12.

    pip install -r web-requirements.txt
    uvicorn server:app --port 8765

The Render blueprint uses a single free web service. Supply OPENAI_API_KEY through the host’s secret settings to enable generated answers. Without it the site can still find guests and display transcript passages. Leave HHM_TRANSCRIBE_MISSING unset. The background process checks Buzzsprout at startup and again 15 minutes after each sync. While the service sleeps, checks pause. Local storage is ephemeral on the free plan, so cold starts can require rebuilding the archive and paying for embeddings again.

This version has no login. Anyone with access can make queries. Do not put private notes, credentials or script content into the repository. Share the verified HTTPS homepage in the Story Inbox and future script headers. Copy citation provides a direct Buzzsprout episode URL for individual references.
