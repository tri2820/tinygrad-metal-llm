"""Run tinygrad's LLM CLI with the Metal Q4_K kernel patched in."""
import sys
import metal_q4.patch
metal_q4.patch.apply()
from tinygrad.llm.cli import main

if __name__ == "__main__":
  main()
