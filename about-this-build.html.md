# About this build

This documentation was built on **2026-12-20 08:28 UTC** from commit 382310e on branch main, for **voxy 0.0.87** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.87) is behind the latest release on PyPI (0.0.88): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 382310e5cacdf8b4f7c6246a1f448cf573659756 |
| Branch              | main                                     |
| Tags at this commit | 0.0.87                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50601672685                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 06757f65eb8ef9ace5ff6294f2422ce0e277556d (in the history of the built commit) |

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

Latest release: 0.0.88, newer than the documented version (0.0.87).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 382310e5cacdf8b4f7c6246a1f448cf573659756
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
