// MLX・ONNXの4形式のCERと保存容量の比較図（SVG）を標準出力に書く。
//   node scripts/release/chart-formats.mjs <version> <mlx-bf16.json> <mlx-8bit.json> <onnx-fp32.json> <onnx-int8.json> [--en]
// 引数はscripts/release/score.pyが書いた評価JSON。PNGにはmacOSのrsvg-convertで変換する（Hiragino Sans）。
import { readFileSync } from "node:fs";

const args = process.argv.slice(2).filter(a => a !== "--en");
const english = process.argv.includes("--en");
const version = args[0];
const colors = ["#3B5578", "#1861BD", "#087E68", "#7343A7"];
const names = ["MLX bf16", "MLX 8bit", "ONNX fp32", "ONNX int8"];
const rows = args.slice(1).map((path, i) => {
  const d = JSON.parse(readFileSync(path, "utf8"));
  const cer = s => d.subsets[s].metrics.cer_strict.percent;
  return { name: names[i], color: colors[i], fleurs: cer("fleurs"), jvnv: cer("jvnv"), size: d.model_bytes / 1e6,
    n: { fleurs: d.subsets.fleurs.utterances, jvnv: d.subsets.jvnv.utterances } };
});
if (rows.length !== 4) throw new Error("need four evaluation files");

const ink = "#102843", muted = "#425773", track = "#E6ECF4";
const text = (x, y, s, size = 30, color = ink, weight = 500, anchor = "start") =>
  `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${s}</text>`;
const rect = (x, y, w, h, c, r = 0) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}"/>`;
const count = n => n.toLocaleString("en-US");

let svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1060" viewBox="0 0 1200 1060" font-family="Helvetica Neue, Hiragino Sans, sans-serif">';
svg += rect(0, 0, 1200, 1060, "#F2F6FB") + rect(0, 0, 1200, 165, ink);
svg += text(50, 54, `Haas-ja-v${version} / MLX + ONNX`, 31, "#94E6DA", 700) + text(1150, 54, "Basyauma Technologies LLC", 24, "#DCE7F4", 600, "end");
svg += text(50, 120, english ? "Japanese ASR accuracy and model size" : "日本語音声認識の精度とモデル容量", 48, "white", 700);

svg += rect(28, 188, 1144, 396, "white", 18);
svg += text(60, 243, english ? "Character error rate (CER)" : "文字誤り率（CER）", 35, ink, 700);
svg += text(1134, 241, english ? "Lower is better" : "低いほど正確", 26, muted, 500, "end");
const unit = english ? "utterances" : "発話";
svg += text(300, 300, "FLEURS", 28, ink, 600) + text(425, 300, `${count(rows[0].n.fleurs)} ${unit}`, 23, muted);
svg += text(743, 300, "JVNV", 28, ink, 600) + text(868, 300, `${count(rows[0].n.jvnv)} ${unit}`, 23, muted);
rows.forEach((r, i) => {
  const y = 351 + i * 63;
  svg += text(60, y + 11, r.name, 31, ink, 700);
  [[300, r.fleurs], [743, r.jvnv]].forEach(([x, cer]) => {
    svg += rect(x, y - 14, 252, 28, track, 6) + rect(x, y - 14, 252 * cer / 5, 28, r.color, 6);
    svg += text(x + 390, y + 12, cer.toFixed(2) + "%", 34, ink, 700, "end");
  });
});

svg += rect(28, 604, 1144, 330, "white", 18);
svg += text(60, 663, english ? "Model size on disk" : "モデルの保存容量", 35, ink, 700);
svg += text(1134, 661, english ? "1 MB = 1,000,000 bytes" : "1 MB ＝ 100万バイト", 26, muted, 500, "end");
const largest = Math.max(...rows.map(r => r.size));
rows.forEach((r, i) => {
  const y = 721 + i * 58;
  svg += text(60, y + 11, r.name, 31, ink, 700);
  svg += rect(300, y - 14, 571, 28, track, 6) + rect(300, y - 14, 571 * 0.985 * r.size / largest, 28, r.color, 6);
  svg += text(1134, y + 12, r.size.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + " MB", 32, ink, 700, "end");
});
svg += text(46, 987, english ? "asr-ja-bench v1.1  /  jacer strict  /  greedy TDT decoding" : "asr-ja-bench v1.1 ／ jacer strict ／ TDT 貪欲復号", 26, ink, 600);
svg += text(46, 1031, english ? "Sizes include the files shared by each format. Memory in use during inference differs." : "各形式の容量には共通ファイルを含みます。推論中のメモリ使用量とは異なります。", 23, muted);
console.log(svg + "</svg>");
