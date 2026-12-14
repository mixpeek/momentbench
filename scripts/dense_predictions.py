"""Rank transcript cues by cosine similarity to the query with a dense text model on CPU.

The model is named by its id in Mixpeek's public model registry
(https://mixpeek.com/models), which pins the Hugging Face repo, the revision, the ONNX
export, the pooling and the query and document prefixes. The default backend runs it
through minipeek's ONNX embedder, with no torch:

    pip install -e ".[minipeek]"
    python scripts/dense_predictions.py -q data/queries/scored/film_v0.2_scored.json \
        -o dense_film.json
    python scripts/dense_predictions.py --model bge-small-en-v1-5 -q ... -o ...
    momentbench score-predictions -p dense_film.json -q data/queries/scored/film_v0.2_scored.json

With only `pip install -e ".[dense]"` (or `--backend sentence-transformers`) it runs
all-MiniLM-L6-v2 through sentence-transformers at the same pinned revision instead.
That is how data/results/baselines-v0.2.5 was made, so it reproduces those files
exactly. The prediction file records which backend and weights produced it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from momentbench.agentic.text_controls import TOP_K, load_transcripts  # noqa: E402
from momentbench.runner import load_corpus_assets, load_queries  # noqa: E402

DEFAULT_MODEL = "all-minilm-l6-v2"
REGISTRY_URL = "https://mixpeek.com/models/{}"
# The sentence-transformers backend only covers the baseline it reproduces.
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class MinipeekModel:
    """A registry text model run by minipeek: the export, pooling and prefixes the registry pins."""

    def __init__(self, model_id: str):
        from minipeek import embed, registry

        rt = registry.runtime_for(model_id)
        if rt is None:
            raise SystemExit(f"{model_id} is not in the model registry ({REGISTRY_URL.format('')})")
        if not rt.get("local_onnx") or not embed.register(f"momentbench_{model_id}", rt):
            raise SystemExit(f"{model_id} has no local ONNX export in the registry, so minipeek "
                             "cannot run it here; pick a text model with one, e.g. "
                             f"{DEFAULT_MODEL} or bge-small-en-v1-5")
        self._embedder = embed.embedder(f"momentbench_{model_id}")
        self.ref = rt["onnx_ref"]
        self.provenance = {"registry_id": model_id, "registry_url": REGISTRY_URL.format(model_id),
                           "weights": self.ref, "backend": "minipeek (onnxruntime)"}

    def encode(self, texts: list[str], role: str) -> np.ndarray:
        return np.asarray(self._embedder.text(texts, role=role), dtype=np.float32)


class SentenceTransformersModel:
    def __init__(self, model_id: str):
        if model_id != DEFAULT_MODEL:
            raise SystemExit("--backend sentence-transformers runs only all-minilm-l6-v2; "
                             "use the minipeek backend for other registry models")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(ST_MODEL, revision=ST_REVISION, device="cpu")
        self.provenance = {"registry_id": model_id, "registry_url": REGISTRY_URL.format(model_id),
                           "weights": f"hf://{ST_MODEL}@{ST_REVISION}",
                           "backend": "sentence-transformers"}

    def encode(self, texts: list[str], role: str) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def predictions(queries_path: Path, manifest: Path, transcripts_dir: Path, model,
                system: str = "dense-transcript-all-MiniLM-L6-v2") -> dict:
    durations = {a["asset_id"]: a["duration_s"] for a in load_corpus_assets(manifest)}
    transcripts = load_transcripts(sorted(durations), transcripts_dir)
    texts, moments = [], []
    for asset_id, cues in transcripts.items():
        for cue in cues:
            start = max(0, cue["t_in"])
            end = min(durations[asset_id], cue["t_out"])
            if start < end and cue["text"].strip():
                texts.append(cue["text"])
                moments.append({"asset_id": asset_id, "t_in": start, "t_out": end})

    queries = load_queries(queries_path)
    rows = [{"query_id": q.query_id, "moments": []} for q in queries]
    if texts and queries:
        cues = model.encode(texts, role="document")
        query_vectors = model.encode([q.text for q in queries], role="query")
        for row, vector in zip(rows, query_vectors):
            # Stable ties follow asset ID and then cue order within the transcript.
            top = np.argsort(-(cues @ vector), kind="stable")[:TOP_K]
            row["moments"] = [moments[i] for i in top]
    return {"system": system, "model": getattr(model, "provenance", None), "predictions": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-q", "--queries", type=Path, required=True)
    ap.add_argument("-c", "--corpus", type=Path,
                    default=ROOT / "data/corpus_manifests/sample_manifest.json")
    ap.add_argument("--transcripts-dir", type=Path, default=ROOT / "data/transcripts")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="model id in the Mixpeek model registry (default %(default)s)")
    ap.add_argument("--backend", choices=["auto", "minipeek", "sentence-transformers"],
                    default="auto",
                    help="auto: minipeek when installed, else sentence-transformers")
    args = ap.parse_args()
    backend = args.backend
    if backend == "auto":
        import importlib.util

        backend = "minipeek" if importlib.util.find_spec("minipeek") else "sentence-transformers"
    if backend == "minipeek":
        model = MinipeekModel(args.model)
    else:
        model = SentenceTransformersModel(args.model)
    # The v0.2.5 bundle names the MiniLM run this way; keep it so rows stay comparable.
    system = ("dense-transcript-all-MiniLM-L6-v2" if args.model == DEFAULT_MODEL
              else f"dense-transcript-{args.model}")
    out = predictions(args.queries, args.corpus, args.transcripts_dir, model, system)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.output}: {len(out['predictions'])} queries "
          f"({model.provenance['backend']}, {model.provenance['weights']})")


if __name__ == "__main__":
    main()
