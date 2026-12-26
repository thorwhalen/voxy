# Changelog

## 0.0.105

**Behaviour change:** a string given as `text` (or a clone `transcript`) is always spoken as written. A path in a string is never opened; before, an absolute path to a file was read and its contents spoken. To speak a file, pass its contents (`path.read_text()`) or an open file. A `Path` object raises a `TypeError`.
