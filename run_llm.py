"""Run tinygrad's LLM CLI with the Metal Q4_K kernel patched in."""
import sys
import metal_q4.patch
import metal_q4.tools_patch
import metal_q4.attn_patch
metal_q4.patch.apply()
metal_q4.tools_patch.apply()
metal_q4.attn_patch.apply()
from tinygrad.llm.cli import main

if __name__ == "__main__":
  main()
