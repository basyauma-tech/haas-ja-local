// lite版3種と元のMLX版のCER・保存容量の比較図（SVG）を標準出力に書く。
//   node scripts/release/chart-lite.mjs <evaluation/ directory> <version> [--en]
// evaluation/にはbf16-all.json・bf16-model.jsonと、g155・g166・g178の-all.json・-model.jsonが要る。
// Convert the SVG with rsvg-convert on macOS (Hiragino Sans).
import { readFileSync } from "node:fs";
import { join } from "node:path";

const data = name => JSON.parse(readFileSync(join(process.argv[2], name + ".json"), "utf8"));
const english = process.argv.includes("--en");
const labels = {bf16:"Baseline", g166:"Standard", g178:"Small", g155:"Accurate"};
const rows = [
  ["元モデル", "bf16", "#576981"],
  ["通常版", "g166", "#1861C7"],
  ["軽量版", "g178", "#087E78"],
  ["高精度版", "g155", "#6548A7"]
].map(([label, id, color]) => {
  const size = data(id + "-model").model_bytes / 1e6;
  const cer = data(id + "-all").splits.test.cer_percent.cer_strict;
  return {label: english ? labels[id] : label, color, size, cer};
});

const ink = "#102843", muted = "#425773", rule = "#D2DFEC";
const text = (x,y,s,size=30,color=ink,weight=500,anchor="start") =>
  `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${s}</text>`;
const rect = (x,y,w,h,c,r=0) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}"/>`;
let svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1160" viewBox="0 0 1200 1160" font-family="Helvetica Neue, Hiragino Sans, sans-serif">';
svg += rect(0,0,1200,1160,"#F2F6FB") + rect(0,0,1200,171,ink);
svg += text(52,57,`Haas-ja-v${process.argv[3]}-lite`,33,"#94E6DA",700) + text(1148,55,"Basyauma Technologies LLC",25,"#DCE7F4",600,"end");
svg += text(50,127,english?"Japanese ASR accuracy and model size":"日本語音声認識の精度とモデル容量",50,"white",700);
for (const isCer of [true,false]) {
  const y = isCer ? 195 : 627;
  svg += rect(28,y,1144,410,"white",18);
  svg += text(59,y+59,english ? (isCer?"Character error rate (CER)":"Model size on disk") : (isCer?"文字誤り率（CER）":"モデルの保存容量"),37,ink,700);
  svg += text(1140,y+57,english ? (isCer?"Lower is better":"1 MB = 1,000,000 bytes") : (isCer?"低いほど正確":"1 MB ＝ 100万バイト"),26,muted,500,"end");
  svg += rect(59,y+85,1080,2,rule);
  rows.forEach(({label,color,size,cer},i)=>{
    const cy = y+135+i*73;
    const value = isCer ? cer/5 : size/rows[0].size;
    const formatted = isCer ? cer.toFixed(2)+"%" : size.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2})+" MB";
    const diff = isCer ? "+"+(cer-rows[0].cer).toFixed(2)+" pt" : "−"+(100-100*size/rows[0].size).toFixed(1)+"%";
    svg += text(59,cy+11,label,32,ink,600);
    svg += rect(252,cy-17,456,34,"#ECF2F8",6);
    svg += rect(252,cy-17,456*value,34,color,6);
    svg += text(943,cy+12,formatted,isCer?38:32,ink,700,"end");
    svg += rect(968,cy-25,171,50,i?"#EFF5FB":"#F4F6FA",9);
    svg += text(1053,cy+10,i?diff:(english?"Reference":"基準"),28,color,600,"middle");
  });
}
svg += text(46,1087,english?"Google FLEURS  /  650 Japanese test utterances  /  MLX bf16 baseline":"Google FLEURS 日本語テスト音声 650件  ／  元モデルはMLX bf16版",26,ink,600);
svg += text(46,1131,english?"jacer strict, beam width 6. Differences in percentage points (pt) use unrounded values.":"同じ条件で測定（jacer strict、ビーム幅6）。差は丸め前の値で計算。pt はポイント。",23,muted);
console.log(svg+"</svg>");
