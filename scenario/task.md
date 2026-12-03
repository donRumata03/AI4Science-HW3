# HW3 experiment
Minimize joint TV and inference FLOPs for the four-bit HW2 hierarchy. Reuse its seed-11 checkpoint. The optimizer chooses a paired sweep over fine steps, independent trajectory groups and within-trajectory noise correlation. The critic executes the frozen sweep on the resource selected by MCP, using the existing verifier. No rental. One autonomous round.
