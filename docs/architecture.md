# Architecture

How llm-access fits together, for a reader who is new to it or coming back after a while. It describes
what is built, not what is planned. The detail behind each file is in [internals.md](internals.md).

**The one idea:** facts about models live in one registry inside the package, and every model
is called the same way; a project that imports it adds only its own names for the models it uses,
and any model the registry does not have yet. *(So far only Anthropic's models can be called, and a
pretend one that costs nothing.)*

---

## Where things live

```mermaid
flowchart LR
    project["Your project<br/>its messages and<br/>model aliases"]
    repo["llm_access<br/>registry, aliases,<br/>checks, adapters"]
    keys["Your API keys<br/>macOS Keychain, or<br/>the environment"]
    maker["Anthropic"]
    project -- "call_model()" --> repo
    repo -- "Reply, or CallError" --> project
    keys -- "read when needed,<br/>never stored or shown" --> repo
    repo -- "the messages and the key,<br/>to the route's address only" --> maker
    maker -- "the answer" --> repo
```

The messages and the key leave this machine only in a call to a model, or, for the key alone, a check or a test of one.

---

## Structure

```
llm_access/
├── src/llm_access/            # the package
│   ├── __init__.py            #   what `import llm_access` offers other projects
│   ├── aliases/               #   a project's own names for the models it uses
│   │   ├── model_aliases.py   #     reads them, checks each on its first use, and calls by them
│   │   ├── alias_checks.py    #     finds the mistakes in an aliases file
│   │   ├── alias_passes.py    #     keeps the record of which have passed their check, beside the aliases file
│   │   ├── alias_setup.py     #     creates a project's aliases file, and tests every alias in it
│   │   └── example_aliases.toml   # the aliases file that a project starts from
│   ├── models/                #   the facts about each model, and how one is called
│   │   ├── registry.toml      #     the models: facts, not code
│   │   ├── registry.py        #     reads registry.toml into Python objects
│   │   └── registry_checks.py #     finds the mistakes in the registry, or in a project's extra models
│   ├── adapters/              #   one for each kind of API
│   │   ├── adapter.py         #     what an adapter is, and the table of them all
│   │   ├── anthropic_messages.py  # Anthropic's API, the only real one built so far
│   │   └── pretend.py         #     answers in place of a maker, for nothing: the model `pretend`
│   ├── reply.py               #   what a call gives back, and the error when it is no good
│   ├── keys.py                #   finds an API key, in the Keychain or the environment, and never shows it
│   ├── cli.py                 #   where a run of the command starts
│   ├── __main__.py            #   lets `python -m llm_access` run it
│   └── _tools/                #   private utilities: logging set-up, finding the repo, the story map and the overview,
│                              #     the check of the registry before a release, and the public copy
├── tests/                     # the tests, in the same folders as the source; general/ holds the checks on the whole
│                              #   repo, and stand_in.py a maker that the tests can tell to go wrong
├── definitions/               # requirements.toml: the goals, their tasks and the requirements of each;
│                              #   public_copy.toml: which files are public
├── docs/                      # this file, walkthrough.md, development.md and internals.md; story-map.md and
│                              #   traceability.md, both generated from the requirements and the tests; and
│                              #   public_releases.md, a row for each public release
├── examples/                  # using_the_package.ipynb: what a project does, in order, for nothing; paid_calls.ipynb:
│                              #   real calls, which cost money. In the public copy, but not in the installed package
├── notebooks/                 # the owner's own workings, never published
├── data_in/, data_results/    # data, kept out of git apart from .gitkeep
└── pyproject.toml             # dependencies and tool settings
```

---

## What is built

A project names its uses of the models in an aliases file and calls each one by its alias. The package checks the alias,
sends the call to the model's maker and gives back a reply, or an error that says why there is none. So far it calls
Anthropic's models, and a pretend one that costs nothing.

**What it does for a project, and what is still to come, is on the [story map](story-map.md).** The rest of this section
is how it does it: what the classes hold, then what happens in a run.

### What the registry and the aliases hold

Each box is a class. The five along the top and right are in `models/registry.py`; `Route`, `Model` and `ModelRoute` match
the three kinds of table in `registry.toml`. The two at the lower left are in `aliases/model_aliases.py`. An alias holds
only names, and the dashed lines show the facts they point to. The two at the bottom are in `aliases/alias_passes.py`, and
hold what an alias last passed its check with, as `model_aliases_passed.json` does.

![The nine classes and how they refer to each other](data-model.drawio.svg)

Open the drawing: [data-model.drawio.svg](data-model.drawio.svg)

### What happens when a project lists the models

```mermaid
sequenceDiagram
    participant project as Another project
    participant package as llm_access
    participant file as registry.toml
    project->>package: model_registry()
    package->>file: finds it inside the installed package and reads it
    file-->>package: its text
    package->>package: checks the lines, their values and how they agree, and refuses the file if any is wrong
    package->>package: does the same with the project's extra models, if any, and refuses one it already has
    package->>package: turns each table into an object
    package-->>project: the registry
    project->>package: registry.list_models()
    package-->>project: the models' names
```

### The life of an alias

From the day it is written to the calls made with it. The shaded part is the check on its first use after
`model_aliases()`. `llm-access setup-aliases` does the same for every alias, with no call of the project's to follow.

```mermaid
sequenceDiagram
    actor you as You
    participant program as Your program
    participant aliases as model_aliases.py
    participant passed as model_aliases_passed.json
    participant maker as The maker
    you->>aliases: write judge_a in model_aliases.toml
    program->>aliases: model_aliases()
    aliases-->>program: the aliases, or every mistake in the file
    program->>aliases: call_model("judge_a")
    rect rgba(128, 128, 128, 0.15)
        Note over program, maker: only on judge_a's first use since model_aliases()
        aliases->>maker: what do you publish about this model? (free)
        maker-->>aliases: its id, its version, and whether it is retired
        aliases->>passed: how did judge_a last pass?
        passed-->>aliases: with which settings, package, id and version, or never
        opt no pass with the present settings, package and id
            aliases-->>you: a warning, with the most a test call could cost
            aliases->>maker: a small test call (paid)
            maker-->>aliases: a good reply
            aliases->>passed: judge_a passed today, and with what
        end
    end
    aliases->>maker: your call (paid)
    maker-->>aliases: the answer
    aliases-->>program: the reply, which names judge_a
    program->>aliases: call_model("judge_a") again
    aliases->>maker: your call (paid)
    maker-->>aliases: the answer
    aliases-->>program: the reply
```

It stops with `AliasRefused`, and your call is not sent, if the model is retired, is another one, or has a new version since
judge_a passed; or if the reply to the test call is no good, or none comes and the call may have cost. The walk-through has
a table of [everything that can change, and what follows](walkthrough.md#what-can-change-and-what-follows).

### What happens when a project calls a model

One call, seen from inside. By now the alias has been checked.

```mermaid
sequenceDiagram
    participant project as Another project
    participant aliases as model_aliases.py
    participant registry as registry.py
    participant keys as keys.py
    participant adapter as Anthropic's adapter
    participant maker as Anthropic
    project->>aliases: call_model()
    aliases->>registry: _call_model(), with the alias's settings
    registry->>registry: checks the messages, model, effort and route, and refuses a wrong one
    registry->>keys: find_key()
    keys-->>registry: the key
    registry->>adapter: a Request and the key
    adapter->>maker: the same, in Anthropic's words
    maker-->>adapter: the answer, or an error
    adapter-->>registry: an Answer
    registry->>registry: is it finished, not empty, and from the model asked for?
    registry-->>aliases: the Reply, or CallError if not
    aliases->>aliases: logs what it cost, and puts the alias on the reply
    aliases-->>project: the Reply, or CallError
```

### What happens when the command runs

```mermaid
sequenceDiagram
    actor you as You
    participant setup as alias_setup.py
    participant file as model_aliases.toml
    participant aliases as model_aliases.py
    participant maker as Anthropic
    you->>setup: uv run llm-access setup-aliases
    setup->>file: writes the example, if there is no file yet
    setup->>aliases: model_aliases()
    aliases->>file: reads and checks what is written
    loop each alias
        setup->>aliases: the check on its first use
        aliases->>maker: asks about the model, for nothing
        aliases-->>you: a warning, if a paid test call is needed
        aliases->>maker: the test call
        aliases-->>setup: it passed, or why not
    end
    setup-->>you: how many can be used, and exit code 0 only if all can
```

1. `uv run llm-access setup-aliases` calls `main()` in `src/llm_access/cli.py`, which sets up logging and
   hands over.
2. `setup_aliases()`, in `alias_setup.py`, finds the project's top folder, and writes the package's example there if there
   is no aliases file.
3. It reads the file, then runs the same check on each alias as its first call would. One that fails is reported, and the
   rest go on.
4. The return value becomes the exit code.

`uv run llm-access` on its own shows the help.

`uv run python -m llm_access` takes the same path through `src/llm_access/__main__.py`.

---

## Coming back to it

1. **Where it stands:** the resume point in the project's notes, which are kept privately.
2. **Get it running:** `uv sync`, then `uv run pytest`. A green run means lint, types and the generated
   docs are all in order too.
3. **Read these first:** the [story map](story-map.md) (what it does, and what is planned), then
   [traceability.md](traceability.md) (each task's requirements, and what is checked).
4. **Then how it was built:** [walkthrough.md](walkthrough.md), one section per main step, in order.
5. **Then the reasoning:** [internals.md](internals.md).

---

## Which tests to run

| Command | What it does | Cost |
| --- | --- | --- |
| `uv run pytest` | Everything that needs no maker, including lint, types and the documents | free |
| `uv run pytest --live -k test_99` | Asks Anthropic whether each model is still offered, is unchanged and takes the registry's effort levels | free |
| `uv run pytest --live -k test_93` | Sends one short message to each Anthropic model | **paid** |
| `uv run pytest --live` | All of the above | **paid** |
| `uv run python -m llm_access._tools.release_check` | Before a release: names each price to read again, and lists what the registry says is not known | free |

If test 20 says that a document is out of date, run `uv run python -m llm_access._tools.traceability`. It rewrites the
story map and `traceability.md` from `definitions/requirements.toml` and the tests, so correct those and never the two
documents.

**In the public copy,** the scripts that maintain the repo, `traceability` and `release_check` among them, are left out
with the tests that need them, test 20 included. The commands here that run them work only in the dev repo.

---

## Before a Release

Run `uv run python -m llm_access._tools.release_check`. It stops on a price that was read over 30 days ago, has ended or
has not been read. Read each on the maker's page, correct it if it has changed, set its `price_checked` to today, and run
the check again. The gaps that it lists do not stop a release, since the registry says openly that they are not known.

**Before a public release, run the tests on each newer Python** that `pyproject.toml` lists, as `uv run pytest` uses 3.12
alone:

```bash
uv run --isolated --python 3.13 pytest -q
uv run --isolated --python 3.14 pytest -q
```

**To make the public copy,** commit everything, then run
`uv run python -m llm_access._tools.public_copy "<its folder>"`. It copies only what `definitions/public_copy.toml`
lists as public, stops if it finds anything private or a test fails, and adds a row to `docs/public_releases.md`. Never
edit in the public folder, as the next copy replaces what is there.

---

## Adding a Model to the Package's Registry

For the package's own registry, `src/llm_access/models/registry.toml`, whose notes at the top say what each line means.
A project that needs a model before the next release lists it in an extra models file instead.

1. **Read the facts from the maker's pages,** never from another model's entry: the price, the effort levels and the
   default level. `price_checked` is the day you read the price, or `"unchecked"` until you have. **No check can
   catch a wrong price or default level,** so read those twice.
2. **Write the entry,** in two tables: `[models."<name>"]`, and one `[models."<name>".routes.<route>]` for each route.
   Write what you do not know as the notes say (`"unchecked"`, `"untested"`, `"unknown"`), never leave it out.
3. **Run `uv run pytest`.** A missing or misspelt line stops the run before any test, with a message naming the table and
   the line.
4. **Ask the maker about the model,** which is free. Test 99 does this for each model on `anthropic_direct`:

   ```bash
   uv run pytest --live -k test_99
   ```

   It fails with a line for each model that is not as the registry says. `the registry has no version to compare with;
   this route gives "<version>"` means that `version` is still `"unchecked"`: copy the one given, and run it again.
5. **Make one paid call to it.** Test 93 sends a short message to every model on `anthropic_direct`, at effort `low`:

   ```bash
   uv run pytest --live -k test_93
   ```

   It shows that your account can use the model and that its reply is read. It proves neither the price nor the other
   effort levels, nor any of the `proven_settings`, which stay `"untested"` until each has been tried.

---

## Ground rules

- **Every test carries the IDs of the requirements it checks,** so [traceability.md](traceability.md)
  shows at a glance what is covered and what is not.
- **Two layers of documents.** This file and the README are for people; [development.md](development.md)
  and [internals.md](internals.md) are written mainly for Claude.
