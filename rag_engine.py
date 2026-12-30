"""
Step 3 -- RAG knowledge base over your PDF papers (LangChain + FAISS).

    from rag_engine import search_papers
    search_papers("SSVEP 目标频率间隔")      # Chinese question, English papers: works
    search_papers("filter bank CCA", k=3)

Put the PDFs (for example your 20 papers) in the folder  papers/  next to this file, or set
RAG_PDF_DIR. The project documents in docs/ (*.md, *.txt: device, SSVEP, safety gate, architecture)
are indexed with them, so the assistant can explain and cite its own setup. The first call reads the PDFs, builds a FAISS index and saves it in rag_index/.
Later calls load that index in a moment. The index is rebuilt by itself when a PDF is added,
removed or changed.

Embeddings are local and multilingual (default: paraphrase-multilingual-MiniLM-L12-v2, about
220 MB, downloaded once), so a Chinese question finds English passages and no API key is needed.
Heavy libraries are imported only on first use, so the assistant starts as fast as before.

    pip install langchain-community langchain-text-splitters faiss-cpu pypdf fastembed

Command line:
    python rag_engine.py --build            build / refresh the index and print a report
    python rag_engine.py --status           how many PDFs and chunks are indexed
    python rag_engine.py "your question"    search
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.environ.get("RAG_PDF_DIR", os.path.join(HERE, "papers"))
DOCS_DIR = os.environ.get("RAG_DOCS_DIR", os.path.join(HERE, "docs"))   # .md / .txt project documents
INDEX_DIR = os.environ.get("RAG_INDEX_DIR", os.path.join(HERE, "rag_index"))
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL",
                             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
CHUNK_CHARS = 600           # about 130 English tokens: fits the embedding model's sweet spot
CHUNK_OVERLAP = 100
MIN_TEXT_CHARS = 200          # a PDF with less text than this is treated as a scan
TOP_K = 4
_MANIFEST = "manifest.json"
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ". ", "? ", "! ", "; ", " ", ""]


class RagError(RuntimeError):
    """Raised with a message that is safe to show the user."""


def _install_hint(exc: BaseException) -> str:
    """Name the Python that is running this program: packages installed into a different
    Python (another venv, the IDE's interpreter) are invisible here."""
    return (f"Missing package ({exc}). This program runs on {sys.executable}. Install into that "
            f"same Python:  \"{sys.executable}\" -m pip install langchain-community "
            f"langchain-text-splitters faiss-cpu pypdf fastembed")


def _fastembed_embeddings(model_name: str) -> Any:
    """
    A LangChain Embeddings object around fastembed, written here on purpose. LangChain's own
    FastEmbedEmbeddings compares version numbers as text, so it wrongly rejects fastembed 0.10 and
    newer ("0.10.0" < "0.2.0") even though they are installed.
    """
    from fastembed import TextEmbedding
    from langchain_core.embeddings import Embeddings

    class FastEmbed(Embeddings):
        def __init__(self) -> None:
            self._model = TextEmbedding(model_name=model_name)

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return [[float(x) for x in v] for v in self._model.embed(list(texts))]

        def embed_query(self, text: str) -> List[float]:
            return self.embed_documents([text])[0]

    return FastEmbed()


def _default_embeddings() -> Any:
    try:
        return _fastembed_embeddings(EMBED_MODEL)
    except ImportError as exc:
        raise RagError(_install_hint(exc)) from exc
    except Exception as exc:                                    # model download failed, offline
        raise RagError(f"Could not load the embedding model '{EMBED_MODEL}': {exc}. "
                       f"It is downloaded once, so connect to the internet the first time. If huggingface.co "
                       f"is blocked or slow where you are, set HF_ENDPOINT=https://hf-mirror.com "
                       f"(Windows: set HF_ENDPOINT=https://hf-mirror.com) and start again.") from exc


def _walk(folder: str, suffixes: tuple, prefix: str, files: Dict[str, Any]) -> None:
    if not os.path.isdir(folder):
        return
    for root, _dirs, names in os.walk(folder):
        for n in sorted(names):
            if n.lower().endswith(suffixes):
                full = os.path.join(root, n)
                st = os.stat(full)
                files[prefix + os.path.relpath(full, folder)] = [st.st_size, int(st.st_mtime)]


def _fingerprint(pdf_dir: str, docs_dir: str = "") -> Dict[str, Any]:
    """What the index was built from. Any change here triggers a rebuild."""
    files: Dict[str, Any] = {}
    _walk(pdf_dir, (".pdf",), "pdf:", files)
    if docs_dir:
        _walk(docs_dir, (".md", ".txt"), "doc:", files)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"files": files, "digest": digest, "model": EMBED_MODEL,
            "chunk": [CHUNK_CHARS, CHUNK_OVERLAP]}


class RagEngine:
    """Load PDFs, keep a FAISS index on disk, answer search_papers(query)."""

    def __init__(self, pdf_dir: str = PDF_DIR, index_dir: str = INDEX_DIR,
                 embeddings: Any = None, docs_dir: str = DOCS_DIR) -> None:
        self.pdf_dir, self.index_dir, self.docs_dir = pdf_dir, index_dir, docs_dir
        self._emb = embeddings
        self._store: Any = None
        self.report: Dict[str, Any] = {}
        self._lock = threading.Lock()

    # -- index ---------------------------------------------------------
    @property
    def embeddings(self) -> Any:
        if self._emb is None:
            self._emb = _default_embeddings()
        return self._emb

    def _manifest_path(self) -> str:
        return os.path.join(self.index_dir, _MANIFEST)

    def _index_is_current(self, fp: Dict[str, Any]) -> bool:
        try:
            with open(self._manifest_path(), encoding="utf8") as fh:
                saved = json.load(fh)
            return (saved.get("fingerprint", {}).get("digest") == fp["digest"]
                    and saved["fingerprint"].get("model") == fp["model"]
                    and os.path.exists(os.path.join(self.index_dir, "index.faiss")))
        except (OSError, ValueError, KeyError):
            return False

    def build(self, force: bool = False) -> Dict[str, Any]:
        """Read every PDF and (re)build the FAISS index. Returns a report dict."""
        fp = _fingerprint(self.pdf_dir, self.docs_dir)
        if not fp["files"]:
            raise RagError(f"No PDF papers found in {self.pdf_dir} and no documents in "
                           f"{self.docs_dir}. Put your papers in the papers folder.")
        with self._lock:
            if not force and self._index_is_current(fp):
                return self.load()

            try:
                from langchain_community.document_loaders import PyPDFLoader
                from langchain_community.vectorstores import FAISS
                from langchain_text_splitters import RecursiveCharacterTextSplitter
            except ImportError as exc:
                raise RagError(_install_hint(exc)) from exc

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP, separators=_SEPARATORS)
            from langchain_core.documents import Document
            chunks, no_text, failed = [], [], []
            doc_splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP,
                separators=["\n## ", "\n# ", "\n\n", "\n", "。", ". ", " ", ""])
            for key in sorted(fp["files"]):
                kind, rel = key.split(":", 1)
                if kind == "doc":                        # project documents (markdown / text)
                    try:
                        with open(os.path.join(self.docs_dir, rel), encoding="utf8") as fh:
                            body = fh.read()
                    except OSError as exc:
                        failed.append(f"{rel}: {exc}")
                        continue
                    chunks.extend(c for c in doc_splitter.split_documents(
                        [Document(page_content=body, metadata={"source": os.path.basename(rel),
                                                               "page": 0})])
                                  if c.page_content.strip())
                    continue
                path = os.path.join(self.pdf_dir, rel)
                try:
                    pages = PyPDFLoader(path).load()
                except Exception as exc:
                    failed.append(f"{rel}: {exc}")
                    continue
                if sum(len(p.page_content.strip()) for p in pages) < MIN_TEXT_CHARS:
                    no_text.append(rel)                 # scanned PDF: needs OCR
                    continue
                for p in pages:
                    p.metadata = {"source": os.path.basename(rel),
                                  "page": int(p.metadata.get("page", 0)) + 1}
                chunks.extend(c for c in splitter.split_documents(pages)
                              if c.page_content.strip())
            if not chunks:
                raise RagError("No readable text was found in the PDFs "
                               f"(scanned files need OCR: {no_text or 'none'}).")

            store = FAISS.from_documents(chunks, self.embeddings, normalize_L2=True)
            os.makedirs(self.index_dir, exist_ok=True)
            store.save_local(self.index_dir)
            n_pdf = sum(k.startswith("pdf:") for k in fp["files"])
            n_doc = len(fp["files"]) - n_pdf
            self.report = {"pdfs": n_pdf, "documents": n_doc,
                           "indexed_pdfs": n_pdf - len(no_text) - sum(1 for f in failed if not f.split(":")[0].endswith((".md", ".txt"))),
                           "chunks": len(chunks), "no_text": no_text, "failed": failed,
                           "model": EMBED_MODEL}
            with open(self._manifest_path(), "w", encoding="utf8") as fh:
                json.dump({"fingerprint": fp, "report": self.report}, fh, ensure_ascii=False, indent=1)
            self._store = store
            return self.report

    def load(self) -> Dict[str, Any]:
        """Load the saved index (built by this program; the file is not from outside)."""
        from langchain_community.vectorstores import FAISS
        self._store = FAISS.load_local(self.index_dir, self.embeddings,
                                       allow_dangerous_deserialization=True,
                                       normalize_L2=True)
        try:
            with open(self._manifest_path(), encoding="utf8") as fh:
                self.report = json.load(fh).get("report", {})
        except (OSError, ValueError):
            self.report = {}
        return self.report

    def ensure_ready(self) -> None:
        if self._store is None:
            self.build()

    # -- search --------------------------------------------------------
    def search(self, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        self.ensure_ready()
        hits = self._store.similarity_search_with_score(query.strip(), k=max(1, int(k)))
        out = []
        for doc, dist in hits:
            # vectors are L2-normalised, so cosine similarity = 1 - distance^2 / 2
            sim = 1.0 - float(dist) / 2.0 if dist <= 4 else 0.0
            out.append({"text": doc.page_content.strip(),
                        "source": doc.metadata.get("source", "?"),
                        "page": doc.metadata.get("page", 0),
                        "score": round(sim, 3)})
        return out

    def status(self) -> Dict[str, Any]:
        fp = _fingerprint(self.pdf_dir, self.docs_dir)
        n_pdf = sum(k.startswith("pdf:") for k in fp["files"])
        return {"pdf_dir": self.pdf_dir, "pdfs_in_folder": n_pdf,
                "documents_in_folder": len(fp["files"]) - n_pdf,
                "index_built": os.path.exists(os.path.join(self.index_dir, "index.faiss")),
                "index_current": bool(fp["files"]) and self._index_is_current(fp),
                **{k: v for k, v in self.report.items() if k != "model"}}


# ----------------------------------------------------------------------
# The function the agent uses
# ----------------------------------------------------------------------
_ENGINE: Optional[RagEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> RagEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = RagEngine()
        return _ENGINE


def search_papers(query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    """
    Search the PDF papers. Returns the best passages, each as
    {"text", "source" (PDF file name), "page" (1-based; 0 for the project documents), "score" (cosine similarity, 0-1)}.
    Raises RagError with a readable message if the folder, packages or model are missing.
    """
    return get_engine().search(query, k=k)


def main(argv: List[str]) -> int:
    eng = get_engine()
    try:
        if "--status" in argv:
            print(json.dumps(eng.status(), ensure_ascii=False, indent=2))
        elif "--build" in argv:
            print(json.dumps(eng.build(force="--force" in argv), ensure_ascii=False, indent=2))
        elif len(argv) > 1:
            for h in search_papers(" ".join(a for a in argv[1:] if not a.startswith("--"))):
                print(f"[{h['score']:.2f}] {h['source']} p.{h['page']}\n  {h['text'][:300]}\n")
        else:
            print(__doc__)
    except RagError as exc:
        print(f"rag_engine: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
