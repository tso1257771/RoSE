# SeisBench compatibility

Bridge that turns the RoSE-fine-tuned PhaseNet and EQTransformer checkpoints
into the artifact layout SeisBench's `from_pretrained` expects.

```
seisbench_compat/
├── convert.py        # RoSE .pt  → SeisBench (.pt.v1, .json.v1) pair
├── smoke_test.py     # Stage into temp cache, call from_pretrained, diff state_dicts
└── weights/          # Generated artifacts (gitignored)
    ├── eqtransformer/
    │   ├── rose.pt.v1     # state_dict only (torch.save)
    │   └── rose.json.v1   # docstring, model_args, default_args, version
    └── phasenet/
        ├── rose.pt.v1
        └── rose.json.v1
```

Both pairs give weights identical to those of
`rose.pickers.load_eqt_rose` and `load_phasenet_rose`. `smoke_test.py` checks
this: 249 and 111 state_dict tensors equal, and the forward pass gives the
expected shape.

## Regenerating

The smoke test needs SeisBench 0.11 or later, the floor written into `rose.json.v1`.

```bash
PYTHONPATH=. python seisbench_compat/convert.py            # writes weights/
PYTHONPATH=. python seisbench_compat/smoke_test.py         # verifies round-trip
sha256sum seisbench_compat/weights/*/rose.pt.v1            # capture hashes
```
