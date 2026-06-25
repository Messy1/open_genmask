# Contributing

Contributions should preserve the numerical conventions used by the current
checkpoints:

- Wan flow target: `epsilon - z0`
- segmentation signal fraction: `z_s = (1 - s) * epsilon + s * z0`
- temporal order: clean image latent first, noisy mask latent second
- image-frame timestep: zero
- mask-frame timestep: `(1 - s) * 1000`

Before opening a pull request:

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m compileall -q genmask scripts tests
```

Keep model weights, datasets, outputs, reports, and machine-specific paths out
of version control. New behavior should include a focused unit test.
