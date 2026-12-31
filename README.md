# llm-access

> One registry of language models, and one way to call them, for any Python project.

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/StuartG24/llm_access/blob/main/LICENSE)

- **Call a model by your own name for it,** such as `judge_a`. Which model that is, and its settings, are in one file and
  not spread through your code.
- **Find out when a model changes under you.** If its maker says that a model has changed or been withdrawn, the call is
  refused, so your results do not shift unnoticed.
- **Know what each result came from.** Every reply records the model and its version, the settings and the tokens used.
- **Try your code for nothing,** with a pretend model that needs no key.

**Calling a model costs money.** So does the package's own small test call, for each alias that is new or has changed,
and for every real alias after you upgrade the package. A warning always appears before a test call is sent.

**This is an early version.** So far it calls only Anthropic's models, and a pretend one that is free. OpenAI's
`gpt-6-luna` is in the registry but cannot be called yet, and no model's `proven_settings`, such as tools, have been
tested. It needs Python 3.12 or later, and has been tested on 3.12, 3.13 and 3.14.

---

## Use it in a project

1. **Add the package,** from [PyPI](https://pypi.org/project/llm-access/):

   ```bash
   uv add llm-access
   ```

   With pip, it is `pip install llm-access`. The package finds your aliases file by the project's `uv.lock`, so without
   uv, give the path from the project's folder: `llm-access setup-aliases definitions/model_aliases.toml` in step 2, and
   `model_aliases("definitions/model_aliases.toml")` in step 4.

2. **Set up the project.** Store your API key first (see *API keys* below), then:

   ```bash
   uv run llm-access setup-aliases
   ```

   This creates `definitions/model_aliases.toml` with two aliases, and tests them: `pretend_alias`, which is free and needs
   no key, and `example_alias`, which makes one small paid call. It never changes a file that is already there.

3. **Add your own aliases** to that file. An alias is your name for one use of a model, such as `judge_a`. The comment at
   the top of the file explains every line:

   ```toml
   [aliases.judge_a]
   model = "claude-sonnet-5-6"
   route = "anthropic_direct"
   effort = "low"
   max_output_tokens = 2000
   ```

4. **Call a model by its alias:**

   ```python
   from llm_access import model_aliases

   aliases = model_aliases()
   reply = aliases.call_model("judge_a", user_message="Why is the sky blue?", system_message=None)    # a paid call
   print(reply.text)
   ```

An alias is checked on its first call after `model_aliases()`, and tested if it has not passed with its present settings
and this version of the package. The passes are kept beside your file, in `model_aliases_passed.json`: commit both, and
never edit the second.

**This guards against a maker changing a model under you, not against your own changes.** If the model has changed since
the alias last passed, the alias is refused. If you change an alias, its effort say, you get a warning that names the
change, and a new test call. Only the last pass is kept, so if you need to know what each result came from, save what its
reply records: the model and its version (`reply.model`), the settings (`reply.sent`) and the package (`reply.source`).
To try something else, add another alias rather than changing one you have results from.

**To see which models there are,** with their effort levels, routes and prices, see *Choose a Model* in
[using_the_package.ipynb](https://github.com/StuartG24/llm_access/blob/main/examples/using_the_package.ipynb).
A model that the package does not have yet can go in a file of your own: see *Extra Models* there.

**To see everything it does,** step by step and for nothing, run the same notebook.
Real calls are in [paid_calls.ipynb](https://github.com/StuartG24/llm_access/blob/main/examples/paid_calls.ipynb).

### When a call fails

| Error | Means |
| --- | --- |
| `AliasRefused` | Something is wrong with the alias or its model, such as a model that its maker has retired or changed; or its test call failed, and cost money or may have. Your messages were not sent. It stays refused until you run `model_aliases()` again. To use a changed model, give the alias a new name |
| `CallError` | The call failed, with the maker's reasons in `.details`; or the reply was cut off, refused, empty or from another model, and is in `.reply` |

### Try your code for nothing

An alias with `model = "pretend"` and `route = "pretend"` needs no key, sends nothing and costs nothing. Its reply is your
own message, sent back. To test a project, keep a second file with the same aliases, all pretend, and read it with
`model_aliases("tests/pretend_aliases.toml")`.

### See what calls cost

Python hides these messages unless you ask for them, so add this after your project's own logging set-up:

```python
import logging

logging.getLogger("llm_access").setLevel(logging.INFO)
```

```
PAID, your call: judge_a (claude-sonnet-5-6), 14 tokens in, 150 out, about $0.001528, own_account
```

`MAY HAVE COST` means that no whole answer arrived, or that you stopped the call, so the package cannot tell. The cost is
the tokens at the registry's price: the maker's bill is the true figure. The token counts are also on each reply, as
`reply.metrics`.

### Confidential text

The package keeps your messages, and the replies, out of its logs, but printing a reply shows its text.

**Watch for one warning.** If part of a reply has an unexpected type, pydantic, a library that Anthropic's package uses,
shows a warning that quotes that part, on the screen or in your log. The replies tested so far caused none. After each
run, search its output and logs for `Pydantic serializer warnings`, and treat any match as confidential.

---

## API keys

Each route in the registry names the key it needs, such as `ANTHROPIC_API_KEY`. The package looks for a key of that
name in the macOS Keychain, then in the environment, and never shows its value. To see which keys this machine has:

```python
from llm_access import model_registry

print(model_registry().describe_keys())
```

**On a Mac,** store each key in the Keychain, from a terminal running zsh, the Mac's usual shell. Put its name in place
of `NAME`, then paste the key when asked; nothing appears as you do, and nothing is stored if you enter nothing:

```zsh
read -s "K?Key: "; echo; [ -n "$K" ] && security add-generic-password -U -a "$USER" -s NAME -w "$K"; unset K
```

Then check that it was stored. This prints only its length, and 0 means that nothing was:

```bash
security find-generic-password -s NAME -w | tr -d '\n' | wc -c
```

**On other systems,** put the keys in a file called `.env`, a line for each (`NAME=value`), keep that file out of git,
and have uv load it when you run your program:

```bash
uv run --env-file .env python your_program.py
```

Nothing is sent to Anthropic while `ANTHROPIC_CUSTOM_HEADERS` is set in the environment, since it could replace your key;
the error says so. Proxy settings are ignored.

---

## Work on the package

Needs [uv](https://docs.astral.sh/uv/). From the repository folder:

```bash
uv sync              # set up Python 3.12 and every dependency, once and after each pull
uv run pytest        # run the tests, including lint, type and documentation checks
```

[Architecture](https://github.com/StuartG24/llm_access/blob/main/docs/architecture.md) explains how it fits together, which
tests cost money and how to add a model to the package's own registry. Some documents that it links to are kept private,
and a short note stands in place of each.

---

## Questions and problems

Open an [issue](https://github.com/StuartG24/llm_access/issues). Everyone can read it, so leave out API keys and anything
confidential.

**For a security problem,** [report it privately](https://github.com/StuartG24/llm_access/security/advisories/new) instead.

---

## AI assistance

This code was written with substantial help from Claude Code (Anthropic), in a pair-programming mode: Claude drafted
and tested each change, and the author set the design, ruled on every decision and reviewed the changes. The record of
who decided what is kept privately.

---

## Licence

MIT — see [LICENSE](https://github.com/StuartG24/llm_access/blob/main/LICENSE).
