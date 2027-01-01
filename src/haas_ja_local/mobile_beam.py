"""Token beam search for the MLX backend with greedy duration prediction."""

from functools import partial

import mlx.core as mx
import numpy as np

from haas_ja_local.decode import TimedToken


def _step_with_module(backend, encoded, times, tokens, state):
    """step_batchを持たないバックエンドは、moduleのdecoderとjointを直接呼ぶ。"""
    rec, conv = state
    g, rec, conv = backend.module.decoder.prediction(tokens, rec, conv)
    return backend.module.joint(encoded[times].astype(mx.float32), g), (rec, conv)


def beam_tdt(backend, encoded, width):
    # __getattr__で委譲する代理もあるので、属性の有無で選ぶ
    step_batch = getattr(backend, "step_batch", None) or partial(_step_with_module, backend)
    cfg = backend.config
    blank = cfg.blank_id
    frames = backend.num_frames(encoded)
    # Each hypothesis has its own frame offset, zero-duration count and predictor state.
    active = [(0.0, 0, 0, ())]
    rec, conv = backend.init_state()
    finished = []
    while active and frames:
        ids = mx.array([tokens[-1].id if tokens else blank for _, _, _, tokens in active])
        t = mx.array([time for _, time, _, _ in active])
        logits, (new_rec, new_conv) = step_batch(encoded, t, ids, (rec, conv))
        scores = logits[:, : blank + 1]
        logp = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        durations = mx.argmax(logits[:, blank + 1 :], axis=1)
        mx.eval(logp, durations, new_rec, new_conv)
        candidates = []
        for j, (row, d_id) in enumerate(zip(np.asarray(logp), np.asarray(durations), strict=True)):
            base, time, symbols, tokens = active[j]
            d = cfg.durations[d_id]
            for idx in np.argpartition(-row, width - 1)[:width]:
                score = base + float(row[idx])
                if idx == blank:
                    candidates.append((score, time + max(1, d), 0, tokens, j))
                else:
                    count = symbols + 1 if d == 0 else 0
                    advance = 1 if count == cfg.max_symbols else d
                    path = (*tokens, TimedToken(int(idx), time, d))
                    candidates.append((score, time + advance, 0 if advance else count, path, j + len(active)))

        parents = []
        active = []
        seen = set()
        for score, time, count, tokens, parent in sorted(candidates, key=lambda item: -item[0]):
            if finished and score < finished[0][0]:
                break
            if time >= frames:
                finished = [(score, tokens)]
                break
            key = (time, tuple(token.id for token in tokens))
            if key in seen:
                continue
            seen.add(key)
            active.append((score, time, count, tokens))
            parents.append(parent)
            if len(active) == width:
                break
        if parents:
            indices = mx.array(parents)
            rec = mx.concatenate([rec, new_rec], axis=1)[:, indices]
            conv = mx.concatenate([conv, new_conv], axis=1)[:, indices]
    return list(finished[0][1]) if finished else []
