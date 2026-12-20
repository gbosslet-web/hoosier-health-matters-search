from html import escape

import streamlit as st


from episode_index import (
    OPENAI_CONFIGURED,
    SearchEngine,
    format_episode_label,
    get_logo_path,
)


APP_DEPLOY_MARKER = "archive-qa-v3.1"

st.set_page_config(
    page_title="Hoosier Health Matters Episode Search",
    page_icon=str(get_logo_path()),
    layout="centered",
    initial_sidebar_state="collapsed",
)


def render_styles() -> None:
    st.markdown(
        """
        <style>
        /* Let Streamlit pair its own foreground and background in either theme. */
        .stApp {
            --surface: var(--secondary-background-color, transparent);
            --surface-strong: var(--secondary-background-color, transparent);
            --border: rgba(128, 128, 128, 0.3);
            --text: inherit;
            --muted: inherit;
            --accent: inherit;
            --accent-soft: rgba(20, 184, 166, 0.12);
            --shadow: none;
        }

        .main .block-container {
            max-width: 860px;
            padding-top: 2.6rem;
            padding-bottom: 3rem;
        }

        .hero-shell {
            text-align: center;
            margin-bottom: 1.4rem;
        }

        .hero-logo {
            display: flex;
            justify-content: center;
            margin-bottom: 1rem;
        }

        .hero-title {
            color: var(--text);
            font-size: clamp(2rem, 3vw, 2.8rem);
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.45rem;
        }

        .hero-subtitle {
            color: var(--muted);
            font-size: 1.05rem;
            line-height: 1.7;
            max-width: 680px;
            margin: 0 auto;
        }

        .card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(14px);
            padding: 1.35rem 1.35rem 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }

        .section-title {
            color: var(--text);
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.9rem;
            letter-spacing: -0.02em;
        }

        .episode-card {
            background: var(--surface-strong);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1rem 0.95rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        }

        .episode-card-title {
            color: var(--text);
            font-size: 1.03rem;
            font-weight: 800;
            line-height: 1.5;
            margin-bottom: 0.3rem;
        }

        .episode-meta {
            color: var(--muted);
            font-size: 0.92rem;
            margin-top: 0.35rem;
        }

        .episode-excerpt {
            color: var(--text);
            font-size: 0.97rem;
            line-height: 1.65;
            margin-top: 0.7rem;
        }

        .episode-excerpt-label {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }

        .episode-stamp {
            display: inline-block;
            color: var(--accent);
            background: var(--accent-soft);
            border-radius: 999px;
            padding: 0.18rem 0.55rem;
            font-size: 0.8rem;
            font-weight: 700;
            margin: 0.55rem 0 0.15rem 0;
        }

        .result-section-title {
            color: var(--text);
            font-size: 1rem;
            font-weight: 800;
            margin: 1.25rem 0 0.7rem 0;
            letter-spacing: -0.02em;
        }

        .answer-copy {
            color: var(--text);
            font-size: 1.02rem;
            line-height: 1.78;
        }

        .helper-note {
            color: var(--muted);
            text-align: center;
            font-size: 0.93rem;
            margin-top: 0.35rem;
        }

        .status-chip {
            display: inline-block;
            border-radius: 999px;
            padding: 0.35rem 0.7rem;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.86rem;
            font-weight: 700;
            margin-top: 0.4rem;
        }

        div[data-testid="stTextInputRootElement"] > div {
            border-radius: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Checking Buzzsprout for archive updates…", ttl=900)
def get_public_engine() -> SearchEngine:
    return SearchEngine()


@st.fragment(run_every=60)
def archive_status() -> None:
    engine = get_public_engine()
    count = len(engine.episodes)
    transcripts = sum(bool(e.get("transcript_text")) for e in engine.episodes)
    st.caption(f"{count} episodes · {transcripts} transcripts. "
               "Topic answers use transcripts. Guest dates can also come from show notes.")
    checked = engine.index_manifest.get("last_indexed_at")
    if checked:
        st.caption(f"Last synced {checked[:10]} at {checked[11:16]} UTC · Checks every 15 minutes while open")
    if engine.last_error:
        st.warning("Buzzsprout sync failed. Showing the last available archive. We’ll retry automatically.")


def is_admin_mode() -> bool:
    admin_value = st.query_params.get("admin", "")
    if isinstance(admin_value, list):
        admin_value = admin_value[0] if admin_value else ""
    return str(admin_value).strip().lower() in {"1", "true", "yes", "admin"}


def render_episode_list(episodes: list[dict]) -> None:
    if not episodes:
        st.markdown('<div class="result-section-title">Matched episode(s)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card"><div class="answer-copy">No matching episodes were found in the indexed archive.</div></div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown('<div class="result-section-title">Matched episode(s)</div>', unsafe_allow_html=True)
    for episode in episodes:
        label = format_episode_label(episode)
        meta = ["Transcript available" if episode.get("transcript_text") else "Show notes only"]
        if episode.get("published"):
            meta.append(episode["published"])
        if episode.get("match_reason"):
            meta.append(episode["match_reason"])
        with st.container():
            safe_label = escape(label)
            st.markdown('<div class="episode-card">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="episode-card-title">{safe_label}</div>',
                unsafe_allow_html=True,
            )
            if meta:
                safe_meta = escape(" • ".join(meta))
                st.markdown(
                    f'<div class="episode-meta">{safe_meta}</div>',
                    unsafe_allow_html=True,
                )
            if episode.get("discussion_timestamp"):
                stamp_label = escape(episode["discussion_timestamp"])
                if episode.get("discussion_timestamp_approx"):
                    stamp_label = f"Around {stamp_label} in the episode"
                else:
                    stamp_label = f"At {stamp_label} in the episode"
                st.markdown(
                    f'<div class="episode-stamp">{stamp_label}</div>',
                    unsafe_allow_html=True,
                )
            if episode.get("discussion_excerpt"):
                safe_excerpt = escape(episode["discussion_excerpt"])
                st.markdown(
                    f'<div class="episode-excerpt"><div class="episode-excerpt-label">Discusses</div>{safe_excerpt}</div>',
                    unsafe_allow_html=True,
                )
            if episode.get("episode_url"):
                st.link_button("Open episode", episode["episode_url"])
            st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar(engine: SearchEngine) -> None:
    with st.sidebar:
        st.markdown("### Archive status")
        manifest = engine.index_manifest
        if engine.last_error:
            st.error(engine.last_error)
        if manifest.get("last_indexed_at"):
            st.caption(f"Last refreshed: {manifest['last_indexed_at']}")
        st.caption(f"Episodes indexed: {len(engine.episodes)}")
        if manifest.get("rss_url"):
            st.caption(f"RSS feed: {manifest['rss_url']}")
        st.caption(f"Build: {APP_DEPLOY_MARKER}")
        if OPENAI_CONFIGURED:
            st.markdown('<div class="status-chip">OpenAI enabled</div>', unsafe_allow_html=True)
        else:
            st.warning(
                "Set `OPENAI_API_KEY` to enable embeddings, answer generation, and semantic search."
            )
        if st.button("Refresh archive", use_container_width=True):
            get_public_engine.clear()
            st.rerun()
        if st.button("Full rebuild", use_container_width=True):
            engine.refresh(force=True)
            get_public_engine.clear()
            st.rerun()
        with st.expander("Search examples"):
            st.markdown(
                "\n".join(
                    [
                        "- `When did we interview Veronica Vernon?`",
                        "- `In what episode was Jane Hartsock interviewed?`",
                        "- `What episode discussed Supreme Court rulings?`",
                        "- `What did we say about Medicaid reimbursement?`",
                        "- `Season 2 Episode 11`",
                    ]
                )
            )


def main() -> None:
    render_styles()
    admin_mode = is_admin_mode()
    engine = get_public_engine()
    if admin_mode:
        render_sidebar(engine)

    st.image(str(get_logo_path()), width=92)
    st.title("Ask Hoosier Health Matters")
    archive_status()
    if admin_mode:
        missing = [e for e in engine.episodes if not e.get("transcript_text")]
        with st.expander(f"{len(missing)} episodes without transcripts"):
            for episode in missing:
                st.text(format_episode_label(episode))
    if not engine.episodes:
        st.warning("The archive is unavailable. Please try again later.")
        return

    history = st.session_state.setdefault("questions", [])
    if history and st.button("New search"):
        history.clear()
        st.rerun()
    example = None
    if not history:
        for q in ["What did the hosts say about SUN Bucks?", "When did we interview Veronica Vernon?"]:
            if st.button(q):
                example = q
    question = st.chat_input("Ask a follow-up…" if history else "Ask about a topic, guest or episode…",
                             max_chars=400) or example
    if question and question.strip():
        context = [q for q, _ in history[-2:]]
        previous = " ".join(context)
        with st.spinner("Looking through episodes…"):
            result = engine.search(question, previous)
        history.append((question, result))
        st.rerun()

    for question, result in history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            st.text(result["answer"])
            for i, source in enumerate(result["sources"], 1):
                with st.expander(f"[{i}] {format_episode_label(source)}",
                                 expanded=i == 1 and not OPENAI_CONFIGURED):
                    st.caption(source.get("published") or "Date unknown")
                    if source.get("source") == "summary":
                        st.caption("Show notes · guest listing")
                    st.text(source["chunk_text"])
                    if source.get("episode_url"):
                        st.link_button("Listen to episode", source["episode_url"])
            if result.get("support_note"):
                st.caption(result["support_note"])
            if result["matched_episodes"]:
                with st.expander("Browse matched episodes", expanded=not result["sources"]):
                    render_episode_list(result["matched_episodes"])


if __name__ == "__main__":
    main()
