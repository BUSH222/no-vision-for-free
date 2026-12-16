# no-vision-for-free

A Hermes Agent plugin that turns vision off for every model whose id ends in `free`
(for example `deepseek/deepseek-v4.1-flash-1214-free`), and makes the agent ask the
user to describe images instead.

Paid/named models are untouched: the plugin is a no-op unless the active model id
ends in `free`.

## What it does

Three layers, all keyed on the session's model id:

1. **System-prompt rule** — when a session starts on a free model id, a short
   section is rendered into its system prompt: vision is off, do not call
   `vision_analyze` / `video_analyze`, and when the user asks about an image,
   give the file path, say vision is off, and ask the user to describe it,
   paste its text, or answer specific questions.
2. **Tool block** — `pre_tool_call` refuses `vision_analyze` and `video_analyze`
   with a message telling the model to ask the user instead.
3. **Request strip** — an `llm_request` middleware replaces every image part in
   the outbound provider request (`image`, `image_url`, `input_image` in
   `messages` / `input`) with a one-line text placeholder. Pasted or attached
   images, browser and computer-use screenshots and MCP images therefore never
   reach the model on a free model id.

## Escape hatch ("unless explicitly instructed")

If the user's latest message explicitly asks for vision — e.g. "use vision on
file.png", "look at this screenshot", "посмотри на картинку", "vision_analyze" —
the tool block and the image strip are lifted for that turn only. A negation
guard keeps phrases like "don't use vision" or "не используй vision" from
lifting it. The detector is a regex over the user's message; if a request is
phrased in an unlisted way the agent gets the block message and tells the user
to repeat it with an explicit phrase such as `use vision on <file>`.

## Install

From a Git URL or `BUSH222/no-vision-for-free` shorthand:

```bash
hermes plugins install https://github.com/BUSH222/no-vision-for-free
# or
hermes plugins install BUSH222/no-vision-for-free
```

The repository root is the plugin directory (`plugin.yaml` + `__init__.py`), so
no subdirectory fragment is needed. Re-run `hermes plugins enable no-vision-for-free`
or restart the gateway if the plugin does not load immediately.

## Manage

```bash
hermes plugins disable no-vision-for-free   # turn it off
hermes plugins enable no-vision-for-free    # turn it back on (also force-reloads code)
hermes plugins capabilities no-vision-for-free
hermes plugins doctor .                     # runtime-contract check for this checkout
hermes plugins validate .                   # catalog-style validation
```

## Requirements

- A Hermes Agent build with plugin hooks, an `llm_request` middleware registry and
  `ctx.register_system_prompt_section` (the plugin degrades gracefully: the
  prompt section is the only piece that needs registration to succeed).
- No third-party dependencies; pure Python standard library.

## Layout

```
plugin.yaml       manifest (name, version, description, provides_hooks, provides_middleware)
__init__.py       register(ctx) + hook/middleware/section callbacks
tests/test_plugin.py  stdlib-only unit tests (python3 tests/test_plugin.py)
```

## Tests

```bash
python3 tests/test_plugin.py
```
