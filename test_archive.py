import json
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from episode_index import DEFAULT_ANSWER_MODEL, SearchEngine, NO_EVIDENCE


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine.__new__(SearchEngine)
        self.engine.client = None
        self.engine.episodes = [self.engine._index_episode(dict(
            episode_id="abc", title="SUN Bucks", summary_text="summer groceries",
            transcript_text="SUN Bucks helps with summer groceries.", season=2, episode_number=5))]
        self.engine.chunks = self.engine.episodes[0]["chunks"]

    def test_explanation_lookup(self):
        passage = "Tell us what Medicaid is. Medicaid provides coverage for eligible people."
        self.engine.chunks[0]["chunk_text"] = passage
        self.engine.client = Mock()
        for question in ("which episode do we explain how medicaid works?",
                         "Where did we explain what Medicaid is?",
                         "What episode explains Medicaid?"):
            result = self.engine.search(question)
            self.assertIn("Season 2, Episode 5", result["answer"])
            self.assertIn("Medicaid provides coverage for eligible people.", result["answer"])
            self.assertEqual(result["sources"][0]["chunk_text"], passage)
        self.engine.client.responses.create.assert_not_called()
        self.engine.client.embeddings.create.assert_not_called()

    def test_explanation_requires_subject_and_answer(self):
        question = "Which episode explains how SUN Bucks works?"
        chunk = self.engine.chunks[0]
        for passage in ("We mentioned SUN Bucks.", "What is SUN Bucks? I have no idea.",
                        "What is SUN Bucks? It is a myth that SUN Bucks covers every purchase."):
            chunk["chunk_text"] = passage
            self.assertIsNone(self.engine._find_explainer(question))
        chunk["chunk_text"] = "What is SUN Bucks? SUN Bucks helps with summer groceries."
        self.assertIsNotNone(self.engine._find_explainer(question))
        self.assertIsNone(self.engine._find_explainer(question.replace("Bucks", "Bucks on Mars")))
        chunk["source"] = "summary"
        self.assertIsNone(self.engine._find_explainer(question))

    def test_semantic_locator_without_word_overlap(self):
        self.engine.chunks[0]["embedding"] = [1, 0]
        self.engine.client = Mock()
        self.engine.client.embeddings.create.return_value.data = [Mock(embedding=[1, 0])]
        quote = "SUN Bucks helps with summer groceries."
        claim = dict(source=1)
        reply = self.engine.client.responses.create.return_value
        reply.output_text = json.dumps({"claims": [claim], "supported": [True]})
        q = "Which episode covered feeding children during school vacation?"
        r = self.engine.search(q)
        self.assertIn("Season 2, Episode 5", r["answer"])
        self.assertIn(quote, r["sources"][0]["chunk_text"])
        self.assertNotIn(quote, r["answer"])
        self.assertEqual(len(r["sources"]), 1)
        r = self.engine.search("When did we discuss feeding children during school vacation?")
        self.assertIn("Season 2, Episode 5", r["answer"])
        generated = self.engine.client.responses.create.call_args_list[-2].kwargs["input"][1]["content"]
        self.assertTrue(generated.startswith("Which episode did we discuss"))
        reply.output_text = json.dumps({"claims": [claim], "supported": [False]})
        r = self.engine.search(q)
        self.assertEqual(r["answer"], NO_EVIDENCE)
        self.assertFalse(r["sources"])
        self.assertFalse(r["matched_episodes"])

    def test_semantic_matches_respect_episode_and_transcript_scope(self):
        c = self.engine.chunks[0]
        c["embedding"] = [0, 1]
        self.engine.chunks.extend([dict(c, episode_id="other", embedding=[1, 0]),
                                   dict(c, source="summary", embedding=[1, 0])])
        self.engine.client = Mock()
        self.engine.client.embeddings.create.return_value.data = [Mock(embedding=[1, 0])]
        self.assertFalse(self.engine._rank_passages("tuition", self.engine.episodes))

    def test_verified_passage_when_summary_unavailable(self):
        self.engine.client = Mock()
        self.engine.client.responses.create.side_effect = [
            Mock(output_text='{"claims":[]}'), Mock(output_text='{"claims":[{"source":1}]}'),
            Mock(output_text='{"supported":[true]}')]
        result = self.engine.search("What did we say about SUN Bucks?")
        self.assertIn("relevant transcript passage [1]", result["answer"])
        self.assertEqual(result["sources"][0]["chunk_text"], "SUN Bucks helps with summer groceries.")

    def test_exact_episode_uses_metadata_only(self):
        self.engine.client = Mock()
        r = self.engine.search("Season 2 Episode 5")
        self.assertIn("Season 2, Episode 5: SUN Bucks", r["answer"])
        self.engine.client.responses.create.assert_not_called()
        self.assertFalse(self.engine.search("Season 2 Episode 5 Martian hospital")["sources"])

    def test_personal_advice(self):
        self.assertIn("clinician", self.engine.search("Should I get a flu vaccine?")["answer"])

    def test_pending_is_not_a_date(self):
        self.engine.client = Mock()
        quote = "The 2027 application needs USDA approval for late entry."
        self.engine.chunks[0]["chunk_text"] = quote
        self.engine.client.responses.create.return_value.output_text = json.dumps({
            "claims": [dict(sentence=quote, source=1, quote=quote)]})
        self.assertEqual(self.engine.search("When did USDA approve the application?")["answer"], NO_EVIDENCE)

    def test_missing_number(self):
        self.assertFalse(self.engine.search("Season 99 episode 5")["matched_episodes"])

    def test_notes_are_not_evidence(self):
        self.engine.chunks[0]["source"] = "summary"
        self.assertFalse(self.engine.search("summer groceries")["sources"])

    def test_linked_transcript(self):
        xml = ET.fromstring('<item><transcript url="https://www.buzzsprout.com/2446815/123/transcript"/></item>')
        with patch("episode_index.fetch_bytes", return_value=b"Host (00:01)<br>hello " * 60):
            self.assertIn("hello", self.engine._extract_transcript_from_item(xml, {"podcast": "urn:test"}))

    def test_answer_and_review_model_options(self):
        self.assertEqual(DEFAULT_ANSWER_MODEL, "gpt-6-luna")
        self.engine.client = Mock()
        self.engine.client.embeddings.create.return_value.data = []
        quote = "SUN Bucks helps with summer groceries."
        for model in ("gpt-6-luna", "custom-model"):
            with self.subTest(model=model), patch("episode_index.ANSWER_MODEL", model):
                create = self.engine.client.responses.create
                create.reset_mock()
                create.side_effect = [
                    Mock(output_text=json.dumps({"claims": [dict(sentence=quote, quote=quote, source=1)]})),
                    Mock(output_text='{"supported":[true]}'),
                ]
                self.assertEqual(self.engine.search("SUN Bucks")["answer"], quote + " [1]")
                self.assertEqual(create.call_count, 2)
                for call in create.call_args_list:
                    self.assertEqual(call.kwargs["model"], model)
                    if model == "gpt-6-luna":
                        self.assertEqual(call.kwargs["reasoning"], {"effort": "none"})
                    else:
                        self.assertNotIn("reasoning", call.kwargs)

    def test_followup_and_references(self):
        self.engine.client = Mock()
        self.engine.client.embeddings.create.return_value.data = []
        response = self.engine.client.responses.create.return_value
        claim = dict(sentence="The program helps with summer groceries.", source=1,
                     quote="SUN Bucks helps with summer groceries.")
        response.output_text = json.dumps({"claims": [claim, claim], "supported": [True]})
        self.assertEqual(self.engine.search("What for?", "SUN Bucks")["answer"],
                         "The program helps with summer groceries. [1]")
        response.output_text = json.dumps({"claims": [dict(claim, source=9), claim], "supported": [True]})
        self.assertEqual(self.engine.search("SUN Bucks")["answer"],
                         "The program helps with summer groceries. [1]")
        response.output_text = json.dumps({"claims": [claim], "supported": [False]})
        self.assertEqual(self.engine.search("SUN Bucks")["answer"], NO_EVIDENCE)
        for change in [dict(source=9), dict(quote="This quote was never in the transcript."),
                       dict(sentence="It provides $550 for groceries."), dict(source=True),
                       dict(sentence="The Martian hospital opened.")]:
            response.output_text = json.dumps({"claims": [dict(claim, **change)], "supported": [True]})
            self.assertEqual(self.engine.search("SUN Bucks")["answer"], NO_EVIDENCE)
        for result in ["Unsupported [1].", "{}", '{"claims":[]}']:
            response.output_text = result
            self.assertEqual(self.engine.search("SUN Bucks")["answer"], NO_EVIDENCE)

    def test_topic_is_not_a_name(self):
        self.assertIsNone(self.engine._interpret_query("What did we say about SUN Bucks?")["person_name"])

    def test_unrelated_hospital_rejected_without_api(self):
        self.engine.client = Mock()
        self.engine.chunks[0]["chunk_text"] = "A hospital in Indiana plans to open next year."
        for q in ["When does the Martian hospital open?",
                  "What did the hosts say about the opening date of the first hospital on Mars?"]:
            result = self.engine.search(q)
            self.assertEqual(result["answer"], NO_EVIDENCE)
            self.assertFalse(result["sources"])
        self.engine.client.responses.create.assert_not_called()
        self.engine.client.embeddings.create.assert_not_called()

    def test_followup_requires_both_topics(self):
        self.engine.chunks[0]["chunk_text"] = "SUN Bucks needs USDA approval for a late application."
        self.engine.chunks.append(dict(self.engine.chunks[0], chunk_text="Another program needs approval."))
        result = self.engine.search("What still needed approval?", "SUN Bucks")
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("USDA", result["sources"][0]["chunk_text"])

    def test_batch_preserves_passage_order(self):
        self.engine.client = Mock()
        create = self.engine.client.embeddings.create
        create.return_value.data = [Mock(index=1, embedding=[2]), Mock(index=0, embedding=[1])]
        ep = self.engine._index_episode(dict(episode_id="b", title="Test", transcript_text="words " * 200))
        create.assert_called_once()
        self.assertEqual([list(c["embedding"]) for c in ep["chunks"]], [[1], [2]])


class RefreshTests(unittest.TestCase):
    def test_compact_cache_roundtrip_and_legacy_vectors(self):
        from array import array
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder, patch("episode_index.DATA_DIR", Path(folder)), \
                patch("episode_index.CACHE_PATH", Path(folder) / "test.json"):
            engine = SearchEngine.__new__(SearchEngine)
            engine.index_manifest = {}
            engine.episodes = [{"episode_embedding": [0.125], "chunks": [{"embedding": [-0.75, 0.25]}]}]
            engine._save_cache()
            engine.episodes = engine._load_cache()["episodes"]
            v = engine.episodes[0]["chunks"][0]["embedding"]
            self.assertIsInstance(v, array)
            self.assertEqual(v.itemsize, 4)
            engine._save_cache()
            restored = engine._load_cache()["episodes"][0]
            self.assertEqual(list(restored["chunks"][0]["embedding"]), [-0.75, 0.25])
            self.assertEqual(list(restored["episode_embedding"]), [0.125])

    def test_live_refresh_reuses_unchanged_index_and_isolates_updates(self):
        from episode_index import CACHE_VERSION, DEFAULT_RSS_URL
        engine = SearchEngine.__new__(SearchEngine)
        engine.rss_url = DEFAULT_RSS_URL
        engine.client = engine.last_error = None
        engine.index_manifest = dict(cache_version=CACHE_VERSION, rss_url=DEFAULT_RSS_URL)
        feed = [dict(episode_id=str(i), title=str(i), episode_url="https://example.org",
                     published="2026-01-01", transcript_text="Original discussion.") for i in range(2)]
        engine.episodes = [engine._index_episode(dict(ep)) for ep in feed]
        engine.chunks = [c for ep in engine.episodes for c in ep["chunks"]]
        engine.search("discussion")
        with patch.object(SearchEngine, "_load_cache", side_effect=AssertionError), \
                patch.object(SearchEngine, "_save_cache") as save, \
                patch.object(SearchEngine, "_fetch_feed_episodes", return_value=feed) as fetch:
            fresh = engine.refreshed()
            self.assertIsNone(fresh.last_error)
            self.assertIs(fresh.chunks, engine.chunks)
            self.assertIs(fresh._passage_terms, engine._passage_terms)
            save.assert_not_called()
            feed[0]["transcript_text"] = "Updated transcript."
            updated = fresh.refreshed()
            save.assert_called_once()
            self.assertIs(updated.episodes[1], engine.episodes[1])
            self.assertTrue(updated.search("updated")["sources"])
            self.assertFalse(engine.search("updated")["sources"])
            fetch.side_effect = OSError("offline")
            failed = updated.refreshed()
            self.assertTrue(failed.last_error)
            self.assertIs(failed.chunks, updated.chunks)
            self.assertIsNone(updated.last_error)

    def test_new_episode_and_backfill_then_no_changes_and_outage(self):
        import tempfile
        from pathlib import Path

        def item(number, transcript=False):
            link = f'<podcast:transcript url="https://www.buzzsprout.com/2446815/{number}/transcript"/>' if transcript else ""
            return (f"<item><guid>{number}</guid><title>Episode {number}</title>"
                    f"<link>https://example.org/{number}</link><description>Show notes</description>"
                    f"<pubDate>Fri, 28 Mar 2025 10:00:00 GMT</pubDate>{link}</item>")

        def feed(items):
            return ('<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"><channel>'
                    + items + '</channel></rss>').encode()

        with tempfile.TemporaryDirectory() as folder, patch("episode_index.DATA_DIR", Path(folder)), \
                patch("episode_index.CACHE_PATH", Path(folder)/"test.json"), \
                patch("episode_index.OPENAI_CONFIGURED", False), patch("episode_index.fetch_bytes") as fetch:
            fetch.return_value = feed(item(1) + item(2))
            engine = SearchEngine()
            self.assertEqual(len(engine.episodes), 2)
            updated = feed(item(3) + item(2) + item(1, True))
            fetch.side_effect = [updated, b"Tracey (01:02) backfill example " * 30]
            with patch.object(engine, "_index_episode", wraps=engine._index_episode) as index:
                engine.refresh()
                self.assertIsNone(engine.last_error)
                self.assertEqual(index.call_count, 2)
                self.assertEqual(engine.search("backfill")["sources"][0]["episode_id"], "1")
                fetch.side_effect = [updated]
                engine.refresh()
                self.assertIsNone(engine.last_error)
                self.assertEqual(index.call_count, 2)
            for failure in (feed(""), OSError("offline")):
                fetch.side_effect = [failure]
                engine.refresh()
                self.assertTrue(engine.last_error)
                self.assertEqual(len(engine.episodes), 3)
                self.assertTrue(engine.search("backfill")["sources"])

    def test_guest_dates_include_notes_but_skip_mentions(self):
        engine = SearchEngine.__new__(SearchEngine)
        engine.episodes = [
            dict(title="First", summary_text="A deep dive with attorney Jane Hartsock."),
            dict(title="Preview", summary_text="Next week: Interview with Jane Hartsock."),
            dict(title="Second", summary_text="Interview with Jane Hartsock."),
            dict(title="Mention", summary_text="Thanks to Jane Hartsock."),
        ]
        answer = engine.search("when have we had jane hartsock on the show?")
        self.assertEqual([s["title"] for s in answer["sources"]], ["First", "Second"])
