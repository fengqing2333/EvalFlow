import unittest
from prepare_samples import prepare
from test_scoring import fixture


class Sampling(unittest.TestCase):
    def test_pool(self):
        docs = [fixture(str(i))["doc"] for i in range(20)]
        docs += [dict(docs[0], id="copy"), dict(docs[1], id="conflict", answerKey="A"),
                 dict(docs[2], id="duplicate"), docs[3], dict(docs[4], id="empty", question=" ")]
        smoke, sample, excluded = prepare(docs, "v", [0], 17, 42)
        self.assertEqual(len(smoke), 1)
        self.assertEqual(sample, prepare(docs, "v", [0], 17, 42)[1])
        self.assertEqual({r["source_index"] for r in sample}, set(range(20)) - {0, 1, 3})
        self.assertEqual(excluded[20], "smoke_or_copy")
        self.assertEqual(excluded[21], "conflicting_labels")
        self.assertEqual(excluded[22], "duplicate_content")
        self.assertEqual(excluded[23], "duplicate_id")
        self.assertEqual(excluded[24], "question")
