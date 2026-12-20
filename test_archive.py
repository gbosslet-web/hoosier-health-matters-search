import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from episode_index import SearchEngine


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine.__new__(SearchEngine)
        self.engine.client = None
        self.engine.episodes = [self.engine._index_episode(dict(
            episode_id="abc", title="SUN Bucks", summary_text="summer groceries",
            transcript_text="SUN Bucks helps with summer groceries.", season=2, episode_number=5))]
        self.engine.chunks = self.engine.episodes[0]["chunks"]

    def test_missing_number(self):
        self.assertFalse(self.engine.search("Season 99 episode 5")["matched_episodes"])

    def test_notes_are_not_evidence(self):
        self.engine.chunks[0]["source"] = "summary"
        self.assertFalse(self.engine.search("summer groceries")["sources"])

    def test_linked_transcript(self):
        xml = ET.fromstring('<item><transcript url="https://www.buzzsprout.com/2446815/123/transcript"/></item>')
        with patch("episode_index.fetch_bytes", return_value=b"Host (00:01)<br>hello " * 60):
            self.assertIn("hello", self.engine._extract_transcript_from_item(xml, {"podcast": "urn:test"}))

    def test_followup_and_references(self):
        self.engine.client = Mock()
        self.engine.client.embeddings.create.return_value.data = []
        response = self.engine.client.responses.create.return_value
        response.output_text = "Summer groceries [1]."
        self.assertEqual(self.engine.search("What for?", "SUN Bucks")["answer"], response.output_text)
        response.output_text = "Unsupported [9]."
        self.assertNotIn("Unsupported", self.engine.search("SUN Bucks")["answer"])

    def test_batch_preserves_passage_order(self):
        self.engine.client = Mock()
        create = self.engine.client.embeddings.create
        create.return_value.data = [Mock(index=1, embedding=[2]), Mock(index=0, embedding=[1])]
        ep = self.engine._index_episode(dict(episode_id="b", title="Test", transcript_text="words " * 200))
        create.assert_called_once()
        self.assertEqual([c["embedding"] for c in ep["chunks"]], [[1], [2]])
