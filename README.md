# Gemma Scope 2 Lens

A local interpretability visualizer for **Gemma 3 270M IT** using Google DeepMind's **Gemma Scope 2** JumpReLU Sparse Autoencoders (`resid_post_all`) and Transcoders (`transcoder_all`), inspired by Neuronpedia's J-Lens.

## Demo Walkthrough

[Watch the narrated walkthrough (`demo/gemma-scope-2-lens-demo.mp4`)](https://github.com/imdigitalashish/gemma-scope-lens/raw/main/demo/gemma-scope-2-lens-demo.mp4)

<video src="https://github.com/imdigitalashish/gemma-scope-lens/raw/main/demo/gemma-scope-2-lens-demo.mp4" controls width="100%"></video>

## Features

- **3D Activation Terrain (Three.js / WebGL)**: Plots tokens (X), layers `L0–L17` (Z), and JumpReLU latent activation strength (Y) with orbit/zoom and Isometric/Top/Side presets.
- **Causal Circuit Graph (`/api/circuit`)**: Computes cross-layer virtual attribution weights (`act_i * (w_dec[i] · w_enc[j])`) from early layers into the final predicted token logits, split into excitatory (`+`) and inhibitory (`-`) edges.
- **2D Layer × Token Matrix & Side-by-Side Lenses**: Compare Residual SAE, Transcoder (with affine skip connection), and Logit Lens with live average `L0` and `FVU`.
- **Feature Inspector (`/api/feature`)**: Lazily loads `examples.safetensors` from `google/gemma-scope-2-270m-it` to show firing frequency, top promoted/suppressed logits, and max-activating text examples.
- **Causal Interventions (`/api/intervene`)**: Run **Steer**, **Ablate**, and **Swap** hooks directly in the residual stream and compare baseline vs. intervened outputs side by side.

## Quickstart

Requires Python 3.11+, Node.js 20+, and HuggingFace access to `google/gemma-3-270m-it` (`huggingface-cli login`). Runs on Apple Silicon (MPS), CUDA, or CPU.

```bash
# 1. Build frontend
cd frontend
npm install
npm run build

# 2. Install backend dependencies and run server
cd ../backend
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`.

## Configuration

Override defaults with environment variables before starting `uvicorn`:

- `GEMMA_MODEL_ID` (default: `google/gemma-3-270m-it`)
- `GEMMA_SAE_REPO_ID` (default: `google/gemma-scope-2-270m-it`)
- `GEMMA_SAE_WIDTH` (default: `16k`)
- `GEMMA_SAE_L0` (default: `small`)
