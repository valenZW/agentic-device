# GUI Demo Screenshots

| File | Language | Content |
|---|---|---|
| `image.png` / `image2.png` | Chinese UI | Main console and log views of the Chinese agent run |
| `image_en.png` / `image2_en.png` | English UI | English agent run (project `run`): console and planning logs |

## About the English version

- The English screenshots come from an English agent run:
  `AGENTIC_GAN_PROMPT_LANG=en`, project `run`, local HSPICE backend; the capture is
  from the planning stage.
- The English agent's prompts, decisions and logs are in English; a few low-level log
  strings may still be Chinese.
- Running an English agent locally requires `modules/gan/llm.env` (or equivalent LLM
  key environment variables). The release package does not include this file; if it was
  removed during release sanitization, a newly started agent has no key, the plan call
  fails, and the agent falls back to the default stage table.
- The screenshots keep the original UI (the data field shows the runtime local path;
  for demonstration only).