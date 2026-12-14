# Legacy single-call track

These tools predate the agentic track and are kept for reproducing older runs. Nothing
here is ranked on the leaderboard. To evaluate a system, use the agentic track
(`momentbench agentic`) or a prediction file ([prediction-files.md](prediction-files.md)).

## Adapters (`momentbench run`)

For multimodal evaluation use the agentic track (`momentbench agentic`): the model
samples frames and reads transcripts through tools. The leaderboard ranks agentic runs
and prediction files only. The adapters below are the older single-call track. Each declares an
`input_kind`, which `momentbench run` prints and records in the run's config:

- **metadata-only**: the model sees asset titles and durations, no frames, audio or
  transcript. It measures guessing from titles.
- **whole-video-control**: ranks videos by title/description text and returns the whole
  video as the span. A retrieval floor, with no localization.
- **indexed-platform**: queries a provider's index built from the media; segment times
  come from the provider.

| Adapter | Model | Input kind |
|---------|-------|------------|
| `gemini` | Gemini 2.5 Pro | metadata-only |
| `openai` | GPT-4.1 | metadata-only |
| `claude` | Claude Sonnet 4 | metadata-only |
| `qwen-vl` | Qwen3-VL / Qwen2.5-VL (vLLM, SGLang) | metadata-only |
| `hf-vlm` | Any OpenAI-compatible VLM server | metadata-only |
| `clip` | OpenAI CLIP (ViT-L/14) | whole-video-control |
| `jina-clip` | Jina CLIP v2 | whole-video-control |
| `mixedbread` | mxbai-embed-large | whole-video-control |
| `e5-omni` | E5-Omni (Microsoft) | whole-video-control |
| `twelvelabs` | TwelveLabs Marengo | indexed-platform |
| `mixpeek` | Mixpeek pipeline | indexed-platform |

```bash
# Run API-based models
TWELVELABS_API_KEY=... momentbench run twelvelabs -q data/queries/sample.json -c data/corpus_manifests/sample_manifest.json
MIXEDBREAD_API_KEY=... momentbench run mixedbread -q data/queries/sample.json -c data/corpus_manifests/sample_manifest.json

# Run OSS models (requires a local inference server or GPU)
QWEN_API_BASE=http://localhost:8000/v1 momentbench run qwen-vl -q data/queries/sample.json -c data/corpus_manifests/sample_manifest.json
momentbench run clip -q data/queries/sample.json -c data/corpus_manifests/sample_manifest.json

# Run only OSS baselines
OSS_ONLY=1 ./scripts/run_all_baselines.sh

# Run only closed-source baselines
CLOSED_ONLY=1 ./scripts/run_all_baselines.sh
```

Install OSS dependencies: `pip install -e ".[oss]"`

## Mixpeek ingest for your own footage

These commands use the `mixpeek` adapter, one of the indexed-platform adapters above. They
record the earlier workflow and do not run end to end as written: the adapter refuses to
run without the git sha of the server build it queries (`server_build`, see
`momentbench/models/mixpeek_adapter.py`), which `momentbench run` does not pass, and
`ingest` saves nothing for the later commands to read.

```bash
# Ingest your video corpus into Mixpeek
momentbench ingest -m your_manifest.json

# Run decomposition
momentbench decompose -m your_manifest.json

# Evaluate
momentbench run mixpeek -q your_queries.json -c your_manifest.json
```
