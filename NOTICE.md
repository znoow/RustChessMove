# Licence and third-party code

RustChessMove is distributed under the **GNU General Public License, version 3 only**
(`GPL-3.0-only`, see `LICENSE`).

That choice follows from what the program contains:

| Component | Where | Licence |
|---|---|---|
| shakmaty (rules, move generation of the first built-in engine, UI) | Cargo dependency | GPL-3.0-or-later |
| wustite: board, move generator, search, NNUE code and the network `nets/wustite.nnue` | `src/native/`, `nets/` | GPL-3.0-only |
| gigachess: board, bitboard move generator, FEN, Zobrist | Cargo dependency | MIT |
| Reckless | separate executable next to the program, started as a process | AGPL-3.0 |

* wustite is <https://github.com/scriptednob/wustite>. Its source files in `src/native/` were
  adapted (generic board interface, MultiPV, external stop flag, progress callback, magic
  bitboards instead of PEXT, lint fixes). Its repository declares GPL-3.0-only in `Cargo.toml`.
* gigachess is <https://github.com/itshak/gigachess-rs>, used unmodified from crates.io. Its
  `Cargo.toml` declares MIT.
* Reckless is not linked into the program. If a release ships Reckless executables, the
  AGPL-3.0 terms of Reckless apply to them (including the offer of their source code).

The published crates of both projects now ship a `LICENSE` file (gigachess 0.5.1: MIT,
wustite 0.5.2: GPL-3.0).
