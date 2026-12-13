// Node.js 18+ example. Set API_URL, API_KEY and IMAGE_PATH in the environment.
import { readFile } from "node:fs/promises";
import { basename } from "node:path";

const apiUrl = process.env.API_URL ?? "http://127.0.0.1:8000/api/v1/recognize";
const apiKey = process.env.API_KEY;
const imagePath = process.env.IMAGE_PATH ?? "sample.webp";
if (!apiKey) throw new Error("Set API_KEY first");

const bytes = await readFile(imagePath);
const form = new FormData();
form.append("file", new Blob([bytes], { type: "image/webp" }), basename(imagePath));
const response = await fetch(apiUrl, {
  method: "POST",
  headers: {
    "X-API-Key": apiKey,
    "X-Client-Request-ID": "node-client-001",
  },
  body: form,
  signal: AbortSignal.timeout(30_000),
});
if (!response.ok) throw new Error(`API error ${response.status}: ${await response.text()}`);
console.log(await response.json());
