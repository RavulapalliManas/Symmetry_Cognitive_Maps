"""Competing models of hippocampal maps scored with the networks' own measures (run.py, cscg_run.py, table.py,
order.py, input_drive.py).

Colgin twin transfer rule (owner decision relayed 21 Nov 2026; not implemented: apply when the Colgin networks
exist). Every model is trained on the `double` or the `single` world, then frozen, then run on the `morph` paths
with no learning during the test:
  RNN    forward pass
  SR/SF  the learned map applied to the morph observations (SF: W phi; the tabular SR has no states in common with
         the morph world and does not transfer)
  CSCG   forward filtering with the trained model; a morph observation not seen in training is mapped to the
         nearest seen observation, and every such mapping is recorded. Proposed metric, open for the owner:
         Euclidean distance between view vectors among the seen symbols with the same heading.
"""
