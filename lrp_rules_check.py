import inspect
import json
import os

import captum
from captum.attr._utils.lrp_rules import (
    Alpha1_Beta0_Rule,
    EpsilonRule,
    GammaRule,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "outputs", "lrp_rules.json")


def defaults(cls):
    """Read the default arguments of __init__."""
    sig = inspect.signature(cls.__init__)
    return {
        name: (None if p.default is inspect.Parameter.empty else p.default)
        for name, p in sig.parameters.items()
        if name != "self"
    }


def main():
    from captum.attr._core import lrp as lrp_mod

    default_map = {
        layer.__name__: rule.__name__
        for layer, rule in lrp_mod.SUPPORTED_LAYERS_WITH_RULES.items()
    }
    nonlinear = sorted(c.__name__ for c in lrp_mod.SUPPORTED_NON_LINEAR_LAYERS)

    report = {
        "captum_version": captum.__version__,
        "library_default_rule_map": default_map,
        "non_linear_layers": nonlinear,
        "rule_default_parameters": {
            "EpsilonRule": defaults(EpsilonRule),
            "GammaRule": defaults(GammaRule),
            "Alpha1_Beta0_Rule": defaults(Alpha1_Beta0_Rule),
        },
        "applied_in_report": {
            "Conv2d": "GammaRule(gamma=0.25, set_bias_to_zero=True)",
            "Linear": "Alpha1_Beta0_Rule(set_bias_to_zero=True)",
            "MaxPool2d": "library default, unchanged",
            "ReLU": "non-linear layer, relevance passes through",
        },
        "note": (
            "Rules work by rewriting module weights. captum calls _restore_model "
            "when attribute() returns and puts the original weights back, so the "
            "rules must be attached again before every attribution call."
        ),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
