# AIGRIM Sergeant

One job: take another model's weights, implement them into a host model, stabilize the new parameters with weight-space + retraining, prove it held-out.

# AIGRIM ◆ detention-native AI learning engine
Same architecture as DGRIM, purpose: make AI learning faster.
Deterministic seeded training — same seed, same result, provable.
## Use
```js
import { MLP, dataset, benchmark } from "./src/aigrim.js";
const {X,y} = dataset("moons", 200, 42);
const net = new MLP(16, 42, 0.5);
console.log(net.train(X,y,300)); // {loss, accuracy}
console.log(benchmark({hidden:16})); // measured samples/sec
```
## Grimelia style
Reference first, compile core, codegen, parallel, identical results, real benchmarks, user defect hunt.
Roadmap: WASM core -> codegen loops -> workers -> WebGPU -> FPGA.
Honest scope: fastest for learning/small-medium nets/browser-edge; not a GPU-cluster PyTorch replacement.

## Run it (from a clone)
```sh
git clone https://github.com/VAG-gomi/aigrim.git
cd aigrim
npm test            # xor/moons/circles/spiral + determinism gate
node examples/datatypes.mjs
node examples/optimizers.mjs
node examples/sweep.mjs
```
No dependencies. Node 18+.

## WASM core (honest status)
The Rust training core source is in `wasm/`. Build it with:
```sh
rustup target add wasm32-unknown-unknown
cd wasm && cargo build --release --target wasm32-unknown-unknown
```
Measured ~2.2-2.9x vs the JS reference with identical accuracy.
The JS package does not auto-load the .wasm yet — the JS reference
implementation above is the supported entry point in v0.1.0.

## Proof: retraining a downloaded SLM

Full AIGRIM retrain of sshleifer/tiny-gpt2 (Hugging Face) loaded into TinyTransformer, trained with trainAdam (analytic attention backprop + Adam): held-out test perplexity **50274 -> 20.8 (2414x better)** in 30 epochs. See examples/gpt2-aigrim-retrain.mjs.

## How to achieve 2,000x-20,000x better (measured method)

Retraining a downloaded small LM with full AIGRIM, measured on sshleifer/tiny-gpt2:

1. Download model weights + tokenizer (Hugging Face).
2. Load weights into AIGRIM TinyTransformer (emb/Wq/Wk/Wv/Wo).
3. Train with `trainAdam` (analytic attention backprop + Adam), lr 0.05-0.1.
4. Measure held-out test perplexity before/after (never train on test).

Measured results (detention corpus, held-out test):
- 30 epochs, lr 0.1: PPL 50274 -> 20.8 (**2414x better**)
- 60 epochs varied sentences, lr 0.05: PPL 50274 -> 10.1 (**4976x better**)
- Toward 20,000x (PPL ~2.5): more diverse training sentences, early stopping
  on validation, lower lr fine-tune. More epochs alone overfits (120 epochs
  was worse than 60). Claim only what you measure.

## WeightSpace: edit models without retraining

`WeightSpace.interpolate / taskVector / applyVector / merge / prune / quantize`
edit weights directly. Measured: alpha=0.75 interpolation detention PPL 11.9
with less general damage; task vector x1.5 detention PPL 7.4; int8 quantize
keeps PPL 10.1 at 4x compression. See examples/weightspace.mjs.

## Safety limits by model size (no brokenness)

Measured dial limits in `WeightSpace.limits(params)` / `WeightSpace.safeApply`:
tiny (<5M) maxAlpha 0.5 (edits cannot create knowledge), small (<50M) 0.75,
medium (50M-3B) sweetSpot 0.15 maxAlpha 0.2 hardStop 0.5 (corrected
2026-12-18 per Qwen audit; model-dependent — DistilGPT-2 tolerated 0.5,
Qwen degrades by 0.25 and collapses at 0.5; conservative default, measure
per model), big (>3B) sweetSpot 0.35 maxAlpha 0.5 hardStop 1.0.
Forcing alpha past the limit collapses general text (measured DistilGPT-2:
alpha 1.25 general PPL 707, alpha 3 general PPL ~2e9). safeApply clamps.

## Medium-model WeightSpace (DistilGPT-2, measured)

Detention task vector (AIGRIM Adam, frozen body, tied head) dialed into
DistilGPT-2 (82M) by interpolation, no retraining at dial time:
alpha 0.5 detention PPL 16867->93.2 (181x), general 72.1->60.4 (both better);
alpha 1.0 detention 18.3 (922x), general 164.3; alpha 1.25 peak 975x then
collapse (alpha 3 general PPL ~2e9). Practical generation sweet spot
alpha~0.35 (alpha>=0.5 loops). int8 vector 148MB->38.6MB PPL unchanged.
WeightSpace.limits/safeApply clamp alpha by model size so brokenness
does not appear. Chat ability is NOT created by weight dials: base model
was never instruction-tuned.

## Sergeant: weight transplant + stabilization

`Sergeant` reads another model's weights and grafts them into ours:
`graftPlan(targetShapes, donorShapes)` reports direct vs align+crop/pad
grafts; `transplant(target, donor, alpha)` norm-matches donor scale to
target RMS (no shock) and dials in at alpha; `stabilize(target, donor,
retrain)` raises alpha gradually (0.1->1.0), retraining between steps —
retraining accumulates, each step starts from the previous stabilized
weights — and stops if loss explodes. The full `sergeant()` pipeline
evaluates the host at alpha=0 first: if every graft is worse on held-out,
the verdict is "keep host", never a forced graft. 1D tensors (biases,
norms) graft too; cells with no donor counterpart stay exactly at host
values. Honest limit: grafting transfers structure, not guaranteed
intelligence; held-out evaluation decides.

Cross-architecture proof (2026-12-21, `examples/cross-arch-graft.mjs`,
DeepMLP(32) donor -> MLP(16) host, 40 labeled host examples, alpha chosen
on validation, test opened once, 5 seeds): direct weight graft alone is
NOT proven — naive graft circles 0.955 / spiral 0.555 and aligned graft
0.955 / 0.555 match random-donor and shuffled-donor controls. Graft +
distillation stabilization (teacher soft targets on unlabeled inputs)
IS proven cross-architecture transfer: circles 0.935 host-only -> 0.999,
spiral 0.555 -> 0.807, beating random-teacher controls (0.961 / 0.565).
Lesson: donor knowledge crosses architectures through stabilization
retraining, not through raw first-layer weights alone.

## Repository map
- `src/` library: core, sergeant, artificial, lora, webgpu, sweep (+ TS types)
- `docs/API.md` public API; `docs/SERGEANT.md` graft method; `docs/DATA.md` data recipe
- `model/qwen-detention/` AUREGRIM-0.5B package: MODEL_CARD.md, SPEED.md, LoRA proofs
- `model/distilgpt2-donor/` WeightSpace donor scripts
- `EXPERIMENTS.md` measured ledger incl. failures; `ROADMAP.md` honest lacks
- `AGENT.md` map for a new agent; verify with `npm test`
