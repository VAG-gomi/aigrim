"""Talk to Qwen2.5-0.5B-Instruct (KV-cache path). Usage:
    python3 chat_qwen.py "your question" [max_tokens]
Greedy decoding, deterministic. Prints tokens as they arrive.
"""
import sys, time
import numpy as np
from qwen_kv import load_weights, encode, decode, KVModel

def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "Hey there, who are you?"
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    W, load_t = load_weights()
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    m = KVModel(W)
    t0 = time.time(); logits = m.prefill(encode(prompt)); prefill = time.time() - t0
    out = []; t0 = time.time()
    for _ in range(max_tokens):
        nxt = int(np.argmax(logits))
        if nxt == 151645:
            break
        out.append(nxt)
        print(decode([nxt]), end='', flush=True)
        logits = m.step(nxt)
    dt = time.time() - t0
    print(f"\n[{len(out)} tokens, load {load_t:.1f}s, prefill {prefill:.2f}s, "
          f"decode {dt / max(len(out),1):.2f}s/token]")

if __name__ == '__main__':
    main()
