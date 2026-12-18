// Offline smoke test for the three released Haas-ja-v1.0-lite checkpoints.
// Fixed architecture. Only use checksum-verified release files and FLEURS WAVs.
#include "json.hpp"
#include "mobile_codec.h"
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sys/resource.h>
#include <unordered_map>
#include <unsupported/Eigen/FFT>
#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

using namespace std;
using Json = nlohmann::json;
using M = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Row = Eigen::RowVectorXf;
using Clock = chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return chrono::duration<double>(Clock::now() - start).count();
}
void require(bool ok, string msg) {
  if (!ok)
    throw runtime_error(msg);
}

template <class T> T readValue(istream &in) {
  T value{};
  in.read((char *)&value, sizeof(value));
  require(bool(in), "truncated stream");
  return value;
}

struct Weights {
  ifstream f;
  Json index;
  uint64_t start;
  unordered_map<string, M> cached;
  explicit Weights(string file) : f(file, ios::binary) {
    auto len = readValue<uint64_t>(f);
    require(len < 4000000, "header length");
    string header(len, ' ');
    f.read(header.data(), len);
    index = Json::parse(header);
    start = len + 8;
  }
  template <class T> vector<T> read(const string &name, string dtype) {
    const auto &meta = index.at(name);
    uint64_t a = meta.at("data_offsets").at(0), b = meta.at("data_offsets").at(1);
    require(meta.at("dtype") == dtype && a < b && b <= 150000000 && (b - a) % sizeof(T) == 0, name);
    vector<T> out((b - a) / sizeof(T));
    f.seekg(start + a);
    f.read((char *)out.data(), b - a);
    require(bool(f), name);
    return out;
  }
  // Encoder matrices are expanded one at a time to keep memory bounded.
  M expand(const string &key) {
    auto row = read<__fp16>(key + ".row", "F16"), col = read<__fp16>(key + ".col", "F16");
    int r = row.size(), c = col.size();
    require(r > 0 && r <= 4096 && c > 0 && c <= 4096, key);
    auto data = read<uint8_t>(key + ".codes", "U8");
    auto freq = read<uint16_t>(key + ".freq", "U16");
    vector<int8_t> codes(r * c);
    int rc;
    if (index.contains(key + ".lengths")) {
      auto lengths = read<int32_t>(key + ".lengths", "I32");
      bool indexed = index.contains(key + ".bins");
      int groups = indexed ? 16 : 8;
      vector<uint16_t> table(groups * 256);
      require(lengths.size() == groups && freq.size() % groups == 0 &&
                  !haas_expand_freq(freq.data(), groups, freq.size() / groups, table.data()),
              key);
      if (indexed) {
        auto bins = read<uint8_t>(key + ".bins", "U8");
        require(bins.size() == c / 2, key);
        rc = haas_unpack_indexed(data.data(), data.size(), table.data(), lengths.data(), bins.data(), r,
                                 c, codes.data());
      } else {
        vector<uint16_t> scales(c);
        memcpy(scales.data(), col.data(), 2 * c);
        rc = haas_unpack_matrix(data.data(), data.size(), table.data(), lengths.data(), scales.data(), 8,
                                r, c, codes.data());
      }
    } else {
      require(freq.size() == 256, key);
      rc = haas_unpack_matrix(data.data(), data.size(), freq.data(), nullptr, nullptr, 1, r, c,
                              codes.data());
    }
    require(rc == 0, key);
    M out(r, c);
    for (int i = 0; i < r; ++i)
      for (int j = 0; j < c; ++j)
        out(i, j) = codes[i * c + j] * float(row[i]) * float(col[j]);
    return out;
  }
  const M &get(const string &key) {
    if (cached.count(key))
      return cached.at(key);
    if (!index.contains(key))
      return cached.emplace(key, expand(key)).first->second;
    auto raw = read<uint16_t>(key, "BF16");
    int n = index.at(key).at("shape").at(0);
    require(n > 0 && raw.size() % n == 0, key);
    M result(n, raw.size() / n);
    for (size_t i = 0; i < raw.size(); ++i) {
      uint32_t bits = uint32_t(raw[i]) << 16;
      memcpy(result.data() + i, &bits, 4);
    }
    return cached.emplace(key, std::move(result)).first->second;
  }
  M linear(const M &x, const string &name) {
    string key = name + ".weight";
    M y;
    if (key.find("encoder.layers.") == 0)
      y.noalias() = x * expand(key).transpose();
    else
      y.noalias() = x * get(key).transpose();
    if (index.contains(name + ".bias"))
      y.rowwise() += get(name + ".bias").col(0).transpose();
    return y;
  }
  M norm(M x, const string &name) {
    const M &w = get(name + ".weight"), &b = get(name + ".bias");
    for (int i = 0; i < x.rows(); ++i) {
      auto a = x.row(i).array();
      float mean = a.mean();
      a -= mean;
      a *= 1.f / sqrtf(a.square().mean() + 1e-5f);
      a = a * w.col(0).transpose().array() + b.col(0).transpose().array();
    }
    return x;
  }
};

M features(Weights &w, string path) {
  ifstream f(path, ios::binary);
  require(readValue<uint32_t>(f) == 0x46464952, "expected RIFF");
  f.seekg(8);
  require(readValue<uint32_t>(f) == 0x45564157, "expected WAVE");
  bool mono = false;
  uint32_t bytes = 0;
  while (f) {
    auto id = readValue<uint32_t>(f), size = readValue<uint32_t>(f);
    auto begin = f.tellg();
    if (id == 0x20746d66)
      mono = readValue<uint16_t>(f) == 3 && readValue<uint16_t>(f) == 1 &&
             readValue<uint32_t>(f) == 16000 && readValue<uint32_t>(f) == 64000;
    if (id == 0x61746164) {
      bytes = size;
      break;
    }
    f.seekg(begin + streamoff(size + (size & 1)));
  }
  require(mono && bytes >= 1280 && bytes <= 30 * 64000 && bytes % 4 == 0,
          "expected 16k mono float WAV, <=30s");
  vector<float> audio(bytes / 4);
  f.read((char *)audio.data(), bytes);
  require(bool(f), "short WAV");
  for (int i = int(audio.size()) - 1; i > 0; --i)
    audio[i] -= .97f * audio[i - 1];
  int n = audio.size() / 160;
  auto &window = w.get("preprocessor.featurizer.window");
  auto &fb = w.get("preprocessor.featurizer.fb");
  Eigen::FFT<float> fft;
  M power(n, 257);
  for (int i = 0; i < n; ++i) {
    float frame[512] = {};
    complex<float> spec[512];
    for (int j = 0; j < 400; ++j) {
      int t = i * 160 + j - 200;
      if (t >= 0 && t < int(audio.size()))
        frame[j + 56] = window(j, 0) * audio[t];
    }
    fft.fwd(spec, frame, 512);
    for (int j = 0; j <= 256; ++j)
      power(i, j) = std::norm(spec[j]);
  }
  M x = power * Eigen::Map<const M>(fb.data(), 128, 257).transpose();
  x = (x.array() + 0x1p-24f).log();
  for (int j = 0; j < 128; ++j) {
    auto col = x.col(j);
    double mean = col.cast<double>().mean();
    double sd = sqrt((col.cast<double>().array() - mean).square().sum() / (n - 1));
    col = ((col.cast<double>().array() - mean) / (sd + 1e-5)).cast<float>();
  }
  return x;
}

M subsample(Weights &w, M mel) {
  int t = mel.rows(), f = 128;
  mel.resize(t * f, 1);
  for (int k : {0, 2, 5}) {
    string base = "encoder.pre_encode.conv." + to_string(k);
    auto &kernel = w.get(base + ".weight"), &bias = w.get(base + ".bias");
    int nt = (t + 1) / 2, nf = f / 2;
    M out(nt * nf, 256);
    out.rowwise() = bias.col(0).transpose();
    for (int i = 0; i < nt; ++i)
      for (int j = 0; j < nf; ++j) {
        auto dst = out.row(i * nf + j).array();
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            int ti = 2 * i + a - 1, fj = 2 * j + b - 1;
            if (ti < 0 || ti >= t || fj < 0 || fj >= f)
              continue;
            auto coef = kernel.col(3 * a + b).transpose().array();
            auto src = mel.row(ti * f + fj);
            if (k == 0)
              dst += src(0) * coef;
            else
              dst += src.array() * coef;
          }
      }
    if (k)
      out = w.linear(out, "encoder.pre_encode.conv." + to_string(k + 1));
    mel = out.cwiseMax(0.f);
    t = nt;
    f = nf;
  }
  M flat(t, 4096);
  for (int i = 0; i < t; ++i)
    for (int j = 0; j < f; ++j)
      for (int c = 0; c < 256; ++c)
        flat(i, c * f + j) = mel(i * f + j, c);
  return w.linear(flat, "encoder.pre_encode.out") * 32.f;
}

float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
float silu(float x) { return x * sigmoid(x); }

M attention(Weights &w, const string &prefix, const M &x, const M &pos) {
  int t = x.rows();
  auto project = [&](string name) { return w.linear(x, prefix + "linear_" + name); };
  M q = project("q"), k = project("k"), v = project("v"), p = w.linear(pos, prefix + "linear_pos"),
    out(t, 1024);
  const auto &u = w.get(prefix + "pos_bias_u"), &b = w.get(prefix + "pos_bias_v");
  for (int h = 0; h < 8; ++h) {
    int col = h * 128;
    auto query = q.middleCols(col, 128);
    M scores = (query.rowwise() + u.row(h)) * k.middleCols(col, 128).transpose();
    M rel = (query.rowwise() + b.row(h)) * p.middleCols(col, 128).transpose();
    for (int i = 0; i < t; ++i) {
      auto a = scores.row(i).array();
      a += rel.row(i).segment(t - 1 - i, t).array();
      float peak = a.maxCoeff();
      a = ((a - peak) / sqrtf(128.f)).exp();
      a /= a.sum();
    }
    out.middleCols(col, 128).noalias() = scores * v.middleCols(col, 128);
  }
  return w.linear(out, prefix + "linear_out");
}

M convolution(Weights &w, string prefix, const M &x) {
  M y = w.linear(x, prefix + "pointwise_conv1");
  M gated = y.leftCols(1024).array() * y.rightCols(1024).unaryExpr(&sigmoid).array();
  M conv = M::Zero(x.rows(), 1024);
  auto &filter = w.get(prefix + "depthwise_conv.weight");
  for (int i = 0; i < x.rows(); ++i)
    for (int k = 0; k < 9; ++k) {
      int j = i + k - 4;
      if (j >= 0 && j < x.rows())
        conv.row(i).array() += gated.row(j).array() * filter.col(k).transpose().array();
    }
  auto param = [&](string name) -> Row {
    return w.get(prefix + "batch_norm." + name).col(0).transpose();
  };
  Row mean = param("running_mean"), bias = param("bias");
  Row scale = param("weight").array() / (param("running_var").array() + 1e-5f).sqrt();
  for (int i = 0; i < x.rows(); ++i)
    conv.row(i) = ((conv.row(i) - mean).cwiseProduct(scale) + bias).unaryExpr(&silu);
  return w.linear(conv, prefix + "pointwise_conv2");
}

M encode(Weights &w, const M &mel) {
  M x = subsample(w, mel);
  int t = x.rows();
  M pos(2 * t - 1, 1024);
  for (int i = 0; i < pos.rows(); ++i)
    for (int j = 0; j < 1024; j += 2) {
      float angle = (t - 1 - i) * expf(-logf(10000.f) * j / 1024.f);
      pos(i, j) = sinf(angle);
      pos(i, j + 1) = cosf(angle);
    }
  for (int i = 0; i < 24; ++i) {
    string prefix = "encoder.layers." + to_string(i) + ".";
    auto ff = [&](string name) {
      M y = w.norm(x, prefix + "norm_" + name);
      y = w.linear(y, prefix + name + ".linear1").unaryExpr(&silu);
      x += .5f * w.linear(y, prefix + name + ".linear2");
    };
    ff("feed_forward1");
    x += attention(w, prefix + "self_attn.", w.norm(x, prefix + "norm_self_att"), pos);
    x += convolution(w, prefix + "conv.", w.norm(x, prefix + "norm_conv"));
    ff("feed_forward2");
    x = w.norm(x, prefix + "norm_out");
    require(x.allFinite(), "non-finite encoder output");
  }
  return w.linear(x, "joint.enc");
}

struct Layer {
  M rec = M::Zero(320, 64);
  M cache[3] = {M::Zero(320, 4), M::Zero(320, 4), M::Zero(320, 4)};
};
struct State {
  Layer layers[2];
};

M predict(Weights &w, int token, State &state) {
  M x = w.get("decoder.prediction.embed.weight").row(token);
  string root = "decoder.prediction.dec_rnn.";
  for (int i = 0; i < 2; ++i) {
    auto &layer = state.layers[i];
    string prefix = root + "layers." + to_string(i) + ".";
    M z = w.norm(x, root + "norms." + to_string(i));
    auto conv = [&](int n, string name) -> Row {
      M &cache = layer.cache[n];
      cache.leftCols(3) = cache.rightCols(3).eval();
      cache.col(3) = w.linear(z, prefix + name + "_proj").transpose();
      return cache.cwiseProduct(w.get(prefix + name + "_conv1d.weight"))
          .rowwise()
          .sum()
          .transpose()
          .unaryExpr(&silu);
    };
    Row q = conv(0, "q"), k = conv(1, "k"), v = conv(2, "v");
    Row f = w.linear(w.linear(z, prefix + "f_proj.0"), prefix + "f_proj.1");
    f += w.get(prefix + "dt_bias").col(0).transpose();
    Row beta = w.linear(z, prefix + "b_proj").unaryExpr(&sigmoid);
    Row gate = w.linear(w.linear(z, prefix + "g_proj.0"), prefix + "g_proj.1").unaryExpr(&sigmoid);
    Row out(320);
    for (int h = 0; h < 5; ++h) {
      int j = h * 64;
      auto s = layer.rec.middleRows(j, 64);
      auto kh = k.segment(j, 64), qh = q.segment(j, 64);
      kh /= sqrtf(kh.squaredNorm() + 1e-6f);
      qh /= 8.f * sqrtf(qh.squaredNorm() + 1e-6f);
      float a = -expf(w.get(prefix + "A_log")(h, 0));
      for (int l = 0; l < 64; ++l) {
        float u = f(j + l);
        s.col(l) *= expf(a * (max(u, 0.f) + log1pf(expf(-fabsf(u)))));
      }
      Row updated = (v.segment(j, 64) - (s * kh.transpose()).transpose()) * beta(h);
      s.noalias() += updated.transpose() * kh;
      Row y = (s * qh.transpose()).transpose();
      y /= sqrtf(y.squaredNorm() / 64 + 1e-5f);
      out.segment(j, 64) = y.cwiseProduct(w.get(prefix + "o_norm.weight").col(0).transpose())
                               .cwiseProduct(gate.segment(j, 64));
    }
    x += w.linear(out, prefix + "o_proj");
  }
  return w.linear(w.norm(x, root + "final_norm"), "joint.pred");
}

// Blank transitions keep the old KDA state. Duration is chosen greedily.
struct Path {
  double score = 0;
  int time = 0, count = 0;
  vector<int> ids;
  shared_ptr<State> state;
};
vector<int> decode(Weights &w, const M &enc) {
  constexpr int blank = 3072, width = 6;
  vector<Path> active(1);
  active[0].state = make_shared<State>();
  Path best;
  best.score = -INFINITY;
  vector<int> indices(blank + 1);
  iota(indices.begin(), indices.end(), 0);
  while (!active.empty()) {
    vector<Path> candidates;
    for (auto &path : active) {
      auto next = make_shared<State>(*path.state);
      M pred = predict(w, path.ids.empty() ? blank : path.ids.back(), *next);
      Row logits = w.linear((pred.row(0) + enc.row(path.time)).cwiseMax(0.f), "joint.joint_net.2");
      require(logits.allFinite(), "non-finite joint output");
      Eigen::Index duration;
      logits.tail(5).maxCoeff(&duration);
      auto scores = logits.head(blank + 1).array();
      float peak = scores.maxCoeff();
      float normalizer = peak + logf((scores - peak).exp().sum());
      partial_sort(indices.begin(), indices.begin() + width, indices.end(),
                   [&](int a, int b) { return scores[a] > scores[b]; });
      for (int j = 0; j < width; ++j) {
        int id = indices[j];
        Path p = path;
        p.score += scores[id] - normalizer;
        if (id == blank) {
          p.time += max(1, int(duration));
          p.count = 0;
        } else {
          p.ids.push_back(id);
          p.state = next;
          p.count = duration ? 0 : p.count + 1;
          p.time += p.count == 10 ? 1 : duration;
          if (p.count == 10)
            p.count = 0;
        }
        candidates.push_back(std::move(p));
      }
    }
    active.clear();
    stable_sort(candidates.begin(), candidates.end(),
                [](auto &a, auto &b) { return a.score > b.score; });
    for (auto &c : candidates) {
      if (c.score < best.score)
        break;
      if (c.time >= enc.rows()) {
        best = std::move(c);
        break;
      }
      if (none_of(active.begin(), active.end(),
                  [&](auto &p) { return p.time == c.time && p.ids == c.ids; }))
        active.push_back(std::move(c));
      if (active.size() == width)
        break;
    }
  }
  require(isfinite(best.score), "no completed path");
  return best.ids;
}

string render(const vector<string> &pieces, const vector<int> &ids) {
  string text;
  for (int id : ids) {
    auto p = pieces.at(id);
    if (id >= 1 && id <= 256)
      text += char(id - 1);
    else
      text += p;
  }
  for (size_t i = 0; (i = text.find("▁", i)) != string::npos;)
    text.replace(i, 3, " ");
  auto first = text.find_first_not_of(' ');
  return first == string::npos ? "" : text.substr(first, text.find_last_not_of(' ') - first + 1);
}
int main(int argc, char **argv) try {
  require(argc >= 4, "usage: smoke model.safetensors vocab.json file.wav ...");
#if defined(__ANDROID__)
  string target = "android";
#elif TARGET_OS_SIMULATOR
  string target = "ios-simulator";
#else
  string target = "host";
#endif
  Weights w(argv[1]);
  auto vocab = Json::parse(ifstream(argv[2])).get<vector<string>>();
  require(vocab.size() == 3072 && vocab[1] == "<0x00>" && vocab[256] == "<0xFF>", "wrong vocabulary");
  for (int i = 3; i < argc; ++i) {
    string file = argv[i];
    auto start = Clock::now();
    M mel = features(w, file);
    M enc = encode(w, mel);
    auto ids = decode(w, enc);
    auto text = render(vocab, ids);
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    Json report = {{"target", target},
                   {"file", file.substr(file.find_last_of('/') + 1)},
                   {"frames", mel.rows()},
                   {"seconds", elapsed(start)},
                   {"ids", ids},
                   {"text", text},
                   {"ru_maxrss", usage.ru_maxrss}};
    cout << report.dump(-1, ' ', false, Json::error_handler_t::replace) << endl;
  }
  return 0;
} catch (const exception &ex) {
  cerr << ex.what() << endl;
  return 1;
}
