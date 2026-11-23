"""Rich held-out world for the project7 trainer, exported from the rearing repository's 2.5D raycaster.

export.py   runs the rearing renderer, encoder and observer once (rearing on the path) and writes a
            self-contained world file (.npz) and its manifest (.json). Nothing here imports the rearing
            package at runtime.
world.py    builds pomdp Worlds from that file: the trainer world (family 'rich_export') and the observer
            world that reproduces rearing's observer.py filter with the project7 oracle.
sheet.py    the oracle sheet of the target distinctions (V5, bound, delay, input and distinguishing energy).
train_rich.py   one-entry prediction files for the trainer, and the trainer itself ('rich_export' is in twin_worlds.FAMILIES).
"""
