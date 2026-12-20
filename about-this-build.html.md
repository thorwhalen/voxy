# About this build

This documentation was built on **2026-12-20 08:53 UTC** from commit 7468d89 on branch main, for **voxy 0.0.88** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.88) is behind the latest release on PyPI (0.0.89): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 7468d895af94173e1b1084efdd030e152d343619 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50603967611                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 7468d895af94173e1b1084efdd030e152d343619 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #00658b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.89, newer than the documented version (0.0.88).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 7468d895af94173e1b1084efdd030e152d343619
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
