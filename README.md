# Representative Acoustic States
Representative Acoustic States (RAS): a general, conceptually principled method to partition an arbitrary spectrogram into a structured vocabulary of states.

## Installation

The repository has been tested with Python 3.12. Runtime dependencies are declared in `pyproject.toml` and installed automatically by pip.

Clone RAS and [`STSW`](https://github.com/lilythchu/STSW) into sibling directories:

```bash
git clone https://github.com/dbetchkal/ras.git
git clone https://github.com/lilythchu/STSW.git
cd ras
```

Create virtual environment with updated pip
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

Install required Python packages
```bat
python -m pip install -e ".[dev,stsw,plot]"
```

The `stsw` extra installs PyTorch; STSW itself is loaded from the sibling `STSW`
source checkout. The example notebooks locate that checkout automatically; run
them with `examples/` as the Jupyter working directory.

## Quick start

Try it yourself: `RAS` is applicable to any spectrogram and the **repo provides self-contained demonstrations for [sound level](https://github.com/dbetchkal/ras/blob/release/v0.0.1/examples/RAS%20demonstration%20-%20sound%20level%20spectrogam.ipynb) and [audio data](https://github.com/dbetchkal/ras/blob/release/v0.0.1/examples/RAS%20demonstration%20-%20audio%20spectrogam.ipynb)**.

To use the default analysis on your own spectrogram, `S`, only two lines are necessary:

```
model = RAS(RASConfig())    # default configuration
result = model.analyze(S)   # `S` is a DataFrame with DatetimeIndex and band center-frequency columns
```

A `RAS` analysis `result` centrally includes the following objects:
```
S_E = result.S_E            # Ambient-relative spectral contrast
M = result.M                # Hypersphere of spectral directions
X_N = result.X_N            # Representative Acoustic States matrix
G = result.G_MST            # Minimum Spanning Tree graph
S_Pi = result.S_Pi          # Spectrogram, RAS-partitioned
```
These trace the process: 
```math
S \to S_E \to M \to X_N \to G \to \Pi
```


## License

### Public domain

This project is in the worldwide [public domain](LICENSE.md):

> This project is in the public domain within the United States,
> and copyright and related rights in the work worldwide are waived through the
> [CC0 1.0 Universal public domain dedication](https://creativecommons.org/publicdomain/zero/1.0/).
>
> All contributions to this project will be released under the CC0 dedication.
> By submitting a pull request, you are agreeing to comply with this waiver of copyright interest.
