"""Stdio launcher for the c2-assistant MCP server.

Absolute-path based: works regardless of the client's working directory
(Claude Desktop and Cursor handle `cwd` inconsistently, and `-m app...`
requires the repo root on sys.path). Run as:
  python3 /Users/ae/c2/c2/run_mcp_server.py
with MCP_API_KEY (and optionally LLM_MODE) in the environment.
"""
import os
import runpy
import sys

_REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO)
os.chdir(_REPO)

runpy.run_module("app.mcp_server", run_name="__main__")
