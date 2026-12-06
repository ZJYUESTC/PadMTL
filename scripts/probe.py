"""Gradient evidence on fixed training batches, using complete weighted losses."""
def run_probe(model, mod, cfg, arm, rmi, count, losses, stream):
    import torch
    if arm['tasks'] != 'csd': raise ValueError('Probe requires all three tasks')
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    params = [p for p in model.det.backbone.encoder.parameters() if p.requires_grad]
    weights = dict(zip('csd', cfg['weights']))
    batches = stream(mod, cfg, 0)
    records = []
    for batch_id in range(count):
        model.train(); model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            parts = losses(model, next(batches), mod, arm, rmi)
        grads, norms = {}, {}
        for t in 'csd':
            g = torch.autograd.grad(weights[t] * parts[t], params, retain_graph=True, allow_unused=True)
            # Float64 scalar products avoid epsilon-dominated tiny-gradient cosines.
            grads[t] = [None if x is None else x.detach().float() for x in g]
            norm2 = sum(float((x.double() ** 2).sum()) for x in grads[t] if x is not None)
            norms[t] = norm2 ** .5
        cos = {}
        for x, y in ('cs', 'cd', 'sd'):
            den = norms[x] * norms[y]
            dot = sum(float((u.double() * v.double()).sum()) for u, v in zip(grads[x], grads[y]) if u is not None and v is not None)
            cos[x+y] = dot / den if den > 0 else None
        records.append(dict(batch=batch_id, weighted_norms=norms, cosine=cos,
                            zero_norm_tasks=[t for t in norms if norms[t] == 0]))
        del parts, grads
    return dict(scope='shared encoder; training batches; full weighted objective; one checkpoint',
                batches=records, seed=cfg['seed'], rmi=arm['rmi'], weights=cfg['weights'])
