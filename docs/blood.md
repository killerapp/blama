# Blood for agents

> **Alpha.** Blood calls itself early pre-alpha, and blama is alpha too. Neither comes with a warranty. See the [disclaimer](../DISCLAIMER.md).

[Blood](https://github.com/anomalyco/blood) is a new general-purpose programming language that compiles to native code. It is new for people and for coding agents. It comes with written instructions for agents, and most of blama was written by agents using it.

## Why it suits an agent

- **A function says what it touches.** `needs { std.sys.Fs }` in its first line means that it uses files, and the compiler holds it to that. An agent sees what a call can do without reading everything below it.
- **Failures are in the signature too.** `fails { BadChat }` names what can go wrong, and a caller has to deal with it.
- **Tests can stand in for the outside world.** A test can provide its own files, clock or graphics driver. blama's tests run its programs for NVIDIA cards on a card made of Blood code, so an agent can check most of its work on a computer without one.
- **Some things can be proved.** The `verify` library walks through every state of a small model. blama uses it to show that wrong guesses leave no trace in a conversation.
- **Checks are quick.** Blood keeps what it already checked, and `blood test` skips tests whose results can't have changed.

## What makes it hard

- **Models hardly know it.** Blood is newer than most of what they learned from. An agent that writes it from memory mixes in Rust.
- **It changes.** There is no promise that older code keeps compiling before version 1.0. blama uses 0.0.29.
- **It has bugs.** Its ownership checker still accepts some programs that aren't safe.

## Before an agent changes blama

Paste this:

```text
Install Blood 0.0.29 from https://github.com/anomalyco/blood and read skills/blood/SKILL.md at the tag v0.0.29.
Then read README.md, docs/reference.md, docs/testing.md and the files of blama you are going to change.
Run `blood pkg fetch` once, and `blood test` after each change.
Don't run anything on a graphics card without asking me.
```

Some traps:

- Read the skill at the tag `v0.0.29`. The newest one describes a newer language.
- `blood test` in the same folder twice at once: the second stops the first. Copy the folder.
- Some tests take longer than the usual 30 seconds. Use `--timeout 1500` for all of them.
- A pass on the card made of Blood code doesn't cover the driver. Five of eight ways to do one step passed there and were wrong on a real RTX 4090. So blama checks its programs on the card at every start, and a new one needs a case there too.
- To translate Python, JavaScript, Go or Rust functions to Blood, there is a skill in `.claude/skills/blood-anything`.

## A taste of it

```rust
fn page_size() -> u64 needs { std.sys.Fs } {
    let text = std.sys.Fs.read_text("page_size.txt") ?? ""
    std.num.parse_u64(text.trim()) ?? 25
}

test "read the page size from a file" {
    provide { std.sys.MemFs } {
        std.sys.write_text("page_size.txt", "50\n")?
        assert page_size() == 50
    }
}
```

The function says that it needs files. The test gives it a file system that exists only in memory. The example is from Blood's own README (MIT License, Copyright 2026 Anomaly).
