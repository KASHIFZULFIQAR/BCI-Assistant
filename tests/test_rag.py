"""Run:  python tests/test_rag.py   (needs langchain-community, langchain-text-splitters, faiss-cpu, pypdf; no model download:
it uses a bag-of-words fake embedding, so it tests the pipeline, not search quality)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

import os, shutil, tempfile, time, unittest

MISSING = ""
try:
    from langchain_core.embeddings import Embeddings
    import faiss, pypdf  # noqa: F401
    import langchain_community, langchain_text_splitters  # noqa: F401
    HAVE = True
except ImportError as exc:                       # name the package so the skip is explainable
    HAVE, MISSING = False, str(exc)

import rag_engine
from rag_engine import RagEngine, RagError

class BowEmbedding(Embeddings if HAVE else object):
    """Bag-of-words hashing: similar words -> similar vectors. Enough to test the pipeline."""
    def __init__(self, size=256):
        self.size = size

    def _vec(self, text):
        import re, zlib
        v = [0.0] * self.size
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(w.encode()) % self.size] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


S1 = "Filter bank canonical correlation analysis improves SSVEP target detection accuracy a lot."
S2 = "Dry electrodes show higher impedance than gel electrodes but are far faster to set up."
S3 = "The notch filter removes 50 Hz mains interference from the EEG recording."


def make_pdf(path, pages):
    """Write a small valid PDF with the given page texts (no extra package needed)."""
    def esc(t):
        return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        lines = [text] + ["Background filler sentence number %d about brain computer interfaces "
                          "and signal processing." % i for i in range(25)] if text else []
        body = "BT /F1 10 Tf 40 800 Td 14 TL\n" + "".join("(%s) Tj T*\n" % esc(l[:110]) for l in lines) + "ET" if lines else ""
        page_no = len(objs) + 1
        objs.append(("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents %d 0 R "
                     "/Resources << /Font << /F1 3 0 R >> >> >>" % (page_no + 1)).encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(body) + body.encode("latin-1", "replace") + b"\nendstream")
        kids.append(page_no)
    objs[1] = ("<< /Type /Pages /Count %d /Kids [%s] >>" % (len(kids), " ".join("%d 0 R" % k for k in kids))).encode()
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    with open(path, "wb") as fh:
        fh.write(out)


@unittest.skipUnless(HAVE, "RAG libraries not installed: " + MISSING)
class Rag(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pdfs, self.idx = os.path.join(self.tmp, "papers"), os.path.join(self.tmp, "idx")
        os.makedirs(self.pdfs)
        make_pdf(os.path.join(self.pdfs, "fbcca.pdf"), ["intro page", S1])
        make_pdf(os.path.join(self.pdfs, "dry.pdf"), [S2])
        make_pdf(os.path.join(self.pdfs, "notch.pdf"), [S3])
        make_pdf(os.path.join(self.pdfs, "scanned.pdf"), [""])          # a page with no text
        self.emb = BowEmbedding()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def eng(self):
        return RagEngine(self.pdfs, self.idx, embeddings=self.emb, docs_dir=os.path.join(self.tmp, "nodocs"))

    def test_build_and_search_cites_source_and_page(self):
        e = self.eng(); rep = e.build()
        self.assertEqual(rep["pdfs"], 4); self.assertEqual(rep["no_text"], ["scanned.pdf"])
        hit = e.search(S1, k=3)[0]
        self.assertEqual((hit["source"], hit["page"]), ("fbcca.pdf", 2))
        self.assertGreater(hit["score"], 0.0)
        hit = e.search(S2, k=1)[0]; self.assertEqual(hit["source"], "dry.pdf")

    def test_index_is_reused_then_rebuilt_on_change(self):
        self.eng().build()
        e2 = self.eng(); e2.build()
        self.assertTrue(e2.status()["index_current"])
        e2.search(S3)
        time.sleep(1.1); make_pdf(os.path.join(self.pdfs, "new.pdf"), ["A brand new paper about SSVEP speller."])
        e3 = self.eng(); self.assertFalse(e3.status()["index_current"])
        self.assertEqual(e3.build()["pdfs"], 5)

    def test_errors_are_readable(self):
        nodocs = os.path.join(self.tmp, "nodocs")
        with self.assertRaises(RagError): RagEngine(os.path.join(self.tmp, "nope"), self.idx, embeddings=self.emb, docs_dir=nodocs).build()
        empty = os.path.join(self.tmp, "empty"); os.makedirs(empty)
        with self.assertRaises(RagError): RagEngine(empty, self.idx, embeddings=self.emb, docs_dir=nodocs).build()

    def test_documents_are_indexed_and_cited(self):
        docs = os.path.join(self.tmp, "docs"); os.makedirs(docs)
        with open(os.path.join(docs, "safety_gate.md"), "w", encoding="utf8") as fh:
            fh.write("# Safety gate\n\nReject when five or more electrodes are red or two visual electrodes are red.\n")
        e = RagEngine(self.pdfs, self.idx, embeddings=self.emb, docs_dir=docs)
        rep = e.build(); self.assertEqual(rep["documents"], 1)
        hit = e.search("reject five red electrodes visual", k=1)[0]
        self.assertEqual((hit["source"], hit["page"]), ("safety_gate.md", 0))
        docs_only = RagEngine(os.path.join(self.tmp, "none"), os.path.join(self.tmp, "i2"), embeddings=self.emb, docs_dir=docs)
        self.assertEqual(docs_only.build()["pdfs"], 0)

    def test_default_embeddings_work_with_new_fastembed(self):
        # the real fastembed path, with a stand-in model: must not depend on langchain's FastEmbed wrapper
        import types, numpy as np
        class FakeTE:
            def __init__(self, model_name): self.model_name = model_name
            def embed(self, texts): return (np.array([float(len(t)), 1.0, 0.5]) for t in texts)
        fake = types.ModuleType("fastembed"); fake.TextEmbedding = FakeTE
        saved = sys.modules.get("fastembed"); sys.modules["fastembed"] = fake
        try:
            emb = rag_engine._default_embeddings()
            self.assertEqual(emb.embed_documents(["ab", "abc"]), [[2.0, 1.0, 0.5], [3.0, 1.0, 0.5]])
            self.assertEqual(emb.embed_query("abcd"), [4.0, 1.0, 0.5])
        finally:
            if saved is None: sys.modules.pop("fastembed", None)
            else: sys.modules["fastembed"] = saved

    def test_default_embeddings_bypass_langchain_version_check(self):
        """fastembed 0.10+ must work: LangChain's wrapper rejects it by comparing versions as text."""
        import types
        import numpy as np
        fake = types.ModuleType("fastembed")

        class TextEmbedding:
            def __init__(self, model_name=None, **kw): self.model_name = model_name
            def embed(self, texts): return (np.ones(8, dtype=np.float32) * (1 + len(t) % 3) for t in texts)
        fake.TextEmbedding = TextEmbedding
        saved = sys.modules.get("fastembed")
        sys.modules["fastembed"] = fake
        try:
            emb = rag_engine._default_embeddings()
            self.assertEqual(len(emb.embed_query("hello")), 8)
            e = RagEngine(self.pdfs, self.idx, embeddings=emb, docs_dir=os.path.join(self.tmp, "nodocs"))
            self.assertGreater(e.build()["chunks"], 0)
            self.assertTrue(e.search("filter bank", k=1))
        finally:
            if saved is None: sys.modules.pop("fastembed", None)
            else: sys.modules["fastembed"] = saved

    def test_blank_query_and_module_function(self):
        self.assertEqual(self.eng().search("   "), [])
        rag_engine._ENGINE = self.eng()
        try:
            self.assertEqual(rag_engine.search_papers(S3, k=1)[0]["source"], "notch.pdf")
        finally:
            rag_engine._ENGINE = None


if __name__ == "__main__":
    unittest.main()
