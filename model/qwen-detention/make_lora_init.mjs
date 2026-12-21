// Regenerate the LoRA adapter init from the AIGRIM library itself.
// Usage: node model/qwen-detention/make_lora_init.mjs [out.json]
// Deterministic: loraInit(896, 4864, rank=16, seed=42) always identical.
import { writeFileSync } from 'node:fs';
import { loraInit } from '../../src/lora.js';
const out = process.argv[2] || '/tmp/lora_init.json';
writeFileSync(out, JSON.stringify(loraInit(896, 4864, 16, 42)));
console.log('wrote', out);
