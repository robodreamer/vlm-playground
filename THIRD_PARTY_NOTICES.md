# Third-party notices

The root MIT license covers this repository's original code and documentation. It does not
relicense the items below.

## Models and checkpoints

No model weights are committed to the repository. Hugging Face and Ollama download them to
external caches at runtime. Each checkpoint remains subject to its upstream model card,
terms, and license, including Qwen, Gemma, GGUF conversions, and vision projectors.

## Dependencies

Python packages and native tools—including PyTorch, Transformers, Ollama, FFmpeg, Gradio,
FastRTC, and RF-DETR—retain their own licenses and notices. The lock file records resolved
package versions; it is not a combined license grant.

## Bundled media

Original generated/synthetic detective assets are documented beside the files. Four
normalized Wikimedia Commons samples retain CC0, CC BY 2.0, or CC BY 3.0 terms. Creator,
source, license, checksum, and transformation details are recorded in the
[asset manifest](src/vlm_model_experiment/assets/detective/README.md).

Public README derivatives made from a completed run are documented in
[docs/media/PROVENANCE.md](docs/media/PROVENANCE.md). Their source photo and video are
original project assets under MIT; the model weights used to produce the annotations are
not redistributed.
