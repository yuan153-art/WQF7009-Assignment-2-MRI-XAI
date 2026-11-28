import copy
import numpy as np
import torch
import torch.nn as nn


def _new_layer(layer, g):
    """Clone one layer and transform its weights."""
    layer = copy.deepcopy(layer)
    try:
        layer.weight = nn.Parameter(g(layer.weight))
    except AttributeError:
        pass
    if getattr(layer, "bias", None) is not None:
        layer.bias = nn.Parameter(g(layer.bias))
    return layer


def _dense_to_conv(layers):
    out = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                nl = nn.Conv2d(m, n, 7)
                nl.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                nl = nn.Conv2d(m, n, 1)
                nl.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            nl.bias = nn.Parameter(layer.bias)
            out.append(nl)
        else:
            out.append(layer)
    return out


def _norm_conv(mean, std):
    """Write (x - mean) / std as a per-channel 1x1 conv so LRP can pass through it."""
    conv = nn.Conv2d(3, 3, 1, groups=3, bias=True)
    w = torch.tensor(1.0 / np.asarray(std), dtype=torch.float32).reshape(3, 1, 1, 1)
    b = torch.tensor(-np.asarray(mean) / np.asarray(std), dtype=torch.float32)
    conv.weight = nn.Parameter(w)
    conv.bias = nn.Parameter(b)
    return conv


def lrp_vgg16(model, image, target=None, rule="eps",
              mean=None, std=None, return_layer_sums=False):
    """Compute relevance on the input pixels."""
    model = copy.deepcopy(model).cpu().eval()
    img = image.detach().cpu()
    if img.dim() == 3:
        img = img.unsqueeze(0)

    pre = []
    if mean is not None and std is not None:
        pre.append(_norm_conv(mean, std))
    pre += list(model.vgg16._modules["features"])
    pre.append(model.vgg16._modules["avgpool"])

    first_conv = len(pre)                       # position of the first classifier conv
    layers = pre + _dense_to_conv(list(model.vgg16._modules["classifier"]))
    n = len(layers)

    acts = [img] + [None] * n
    for l in range(n):
        if l == first_conv:
            acts[l] = acts[l].reshape((1, 512, 7, 7))
        a = layers[l].forward(acts[l])
        if isinstance(layers[l], nn.AdaptiveAvgPool2d):
            a = torch.flatten(a, start_dim=1)
        acts[l + 1] = a

    logits = acts[-1].detach()
    t = int(logits.argmax(1)) if target is None else int(target)
    one_hot = torch.zeros_like(logits)
    one_hot[0, t] = logits[0, t]
    acts[-1] = one_hot

    rel = [None] * n + [acts[-1]]
    for l in range(n - 1, -1, -1):
        cur = layers[l]
        if isinstance(cur, nn.MaxPool2d):
            layers[l] = nn.AvgPool2d(2)
            cur = layers[l]
        if isinstance(cur, (nn.Conv2d, nn.AvgPool2d, nn.Linear)):
            acts[l] = acts[l].data.requires_grad_(True)
            if rule == "starter":
                if l <= 16:
                    rho = lambda p: p + 0.25 * p.clamp(min=0)
                    incr = lambda z: z + 1e-9
                elif l <= 30:
                    rho = lambda p: p
                    incr = lambda z: z + 1e-9 + 0.25 * ((z ** 2).mean() ** 0.5).data
                else:
                    rho = lambda p: p
                    incr = lambda z: z + 1e-9
            elif rule == "eps0":
                rho = lambda p: p
                incr = lambda z: z + 1e-9
            else:
                rho = lambda p: p
                incr = lambda z: z + 1e-3
            z = incr(_new_layer(layers[l], rho).forward(acts[l]))
            s = (rel[l + 1] / z).data
            (z * s).sum().backward()
            rel[l] = (acts[l] * acts[l].grad).data
        else:
            rel[l] = rel[l + 1]

    if return_layer_sums:
        sums = [None if r is None else float(r.sum()) for r in rel]
        return rel[0].detach()[0], sums
    return rel[0].detach()[0]
