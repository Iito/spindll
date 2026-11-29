#!/usr/bin/env python3
"""PreToolUse(Bash) guard.

Turns the AGENTS.md hard rules from prose an agent is trusted to remember into
gates it cannot walk past. Deny = exit 2 with the reason on stderr; Claude Code
feeds that back to the model instead of running the command.

Precision is the whole point. The first version of this matched the raw command
string and cheerfully blocked `grep 'git push'`, which is how you train someone
to stop reading guard output. So the command is read the way the shell reads
it: quotes honoured, comments and heredoc bodies dropped (unless a shell runs
the body as its script), one command per line, wrappers like `env` and
`timeout` looked through, and nested `sh -c` / `eval` strings read in turn.
Rules only fire on segments that actually invoke git or gh.

Deliberately NOT enforced here: which branch you commit on or open a PR into.
AGENTS.md's branch flow covers that (release work into main, the rest into next).
Nor can it see commands assembled at runtime, inside scripts, behind aliases or
in raw `gh api` calls: it stops accidents, it is not a sandbox.

A publish (a push, opening or merging a PR, a release) needs the user's
approval each time: their Go on an inbox card whose lead names it on a
`Publish:` line. The hook reads the click back from the hiroba hub, where only
the user's signed-in browser can record one, and lets each line through once,
within a day of the click. When the hub is down, the user can touch the
lockfile instead: one touch, one publish.
"""

import collections
import contextlib
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime

try:
    import fcntl
except ImportError:  # Windows: the ledger goes unlocked
    fcntl = None

LOCK = os.environ.get(
    "SPINDLL_PUSH_LOCK",
    os.path.expanduser("~/.local/state/spindll-harness/push.allowed"),
)
# Inbox approvals. The hub is found the way hiroba's board.py finds it. Each
# Publish line a card's Go lets through is written to LEDGER, so it goes
# through once.
HIROBA_CONFIG = os.environ.get(
    "HIROBA_CONFIG", os.path.expanduser("~/.config/hiroba/config.json")
)
LEDGER = os.path.join(os.path.dirname(LOCK), "publish-approvals.jsonl")
CARD_WINDOW = 24 * 3600
# Seconds for every hub request together. Claude Code gives the hook 10, and
# a hook that runs out of time doesn't block the command.
HUB_BUDGET = 5.0
RECENT = 20  # the newest decisions on the hub that the hook reads
SHA = r"[0-9a-f]{7,40}"
PUBLISH_LINE = re.compile(r"\s*(?:[-*]\s+)?Publish:\s*(.+?)\s*")
# The forms a Publish line takes, as line_for() writes them. A commit is
# matched by prefix, everything else exactly.
LINE_FORMS = (
    ("push", re.compile(r"push\s+(%s)\s+to\s+(?:refs/heads/)?(\S+)" % SHA)),
    ("force-push", re.compile(r"force-push\s+(%s)\s+to\s+(?:refs/heads/)?(\S+)" % SHA)),
    ("push tag", re.compile(r"push\s+tag\s+(?:refs/tags/)?(\S+)\s+at\s+(%s)" % SHA)),
    ("delete", re.compile(r"delete\s+(branch|tag)\s+(\S+)")),
    ("open PR", re.compile(r"open\s+(?:PR|pr)\s+(\S+)\s+into\s+(\S+)")),
    ("merge PR", re.compile(r"merge\s+(?:PR|pr)\s+#?(\d+)")),
    ("release", re.compile(r"release\s+(\S+)")),
)
SHA_FIELD = {"push": 1, "force-push": 1, "push tag": 2}
# What the hub puts in front of a card's text in its decision entry.
PICKED_DATE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}\)\.\n\n")
PUSH_VALUE_OPTS = {"-o", "--push-option", "--receive-pack", "--exec", "--repo"}
PUSH_BROAD = {"--all", "--branches", "--mirror", "--tags", "--follow-tags", "--prune"}
MERGE_VALUE_OPTS = {"-b", "--body", "-F", "--body-file", "-t", "--subject",
                    "-A", "--author-email", "--match-head-commit", "-R", "--repo"}
RELEASE_VALUE_OPTS = {"-t", "--title", "-n", "--notes", "-F", "--notes-file",
                      "--target", "--discussion-category", "--notes-start-tag",
                      "-R", "--repo"}
Approval = collections.namedtuple("Approval", "card sha line text")
# Every publish in the command: (what, wants, why). They are settled together
# once the whole command is read, so a command that is denied spends nothing.
PENDING = []

HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Commands that run the command after them, each with its options that take a
# value, so `env -u NAME git push` and `sudo -u me git push` still read as git.
WRAPPERS = {
    "env": {"-u", "--unset", "-C", "--chdir", "-P"},
    "sudo": {"-u", "--user", "-g", "--group", "-C", "-D", "--chdir", "-h",
             "--host", "-p", "--prompt", "-r", "-t", "-T", "-U", "-R"},
    "command": set(),
    "nohup": set(),
    "time": {"-o", "-f"},
    "exec": {"-a"},
    "nice": {"-n"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "caffeinate": {"-t", "-w"},
}
SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
SHELL_VALUE_OPTS = {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}
SEPARATORS = set(";&|()")
FORCE_FLAGS = {"--force", "-f", "--force-with-lease"}
PROTECTED = {"main", "next"}
LOCAL_ONLY = ("PUNCHLIST", "WORKLOG", ".refs")
# Options that can sit between the command and the subcommand the rules key
# on, and that take the next token as their value: `git -C <dir> push`,
# `gh pr -R <repo> create`. Any other leading `-...` token (`--no-pager`,
# `--git-dir=<path>`) is self-contained.
GIT_VALUE_OPTS = {
    "-C", "-c", "--git-dir", "--work-tree", "--namespace",
    "--config-env", "--super-prefix", "--attr-source",
}
GH_VALUE_OPTS = {"-R", "--repo"}
# `git commit` options whose value could otherwise pass for -n: `-mn` is the
# message "n", `-m -n` the message "-n". -S and -u take an optional attached one.
COMMIT_VALUE_SHORTS = set("mFCct")
COMMIT_OPTIONAL_SHORTS = set("Su")
COMMIT_VALUE_LONGS = {
    "--message", "--file", "--reuse-message", "--reedit-message", "--template",
    "--author", "--date", "--cleanup", "--fixup", "--squash", "--trailer",
    "--pathspec-from-file",
}
CONFIG_WRITE_FLAGS = {"--unset", "--unset-all", "--replace-all", "--add"}
CONFIG_READ_FLAGS = {
    "--get", "--get-all", "--get-regexp", "--get-urlmatch", "-l", "--list",
}
NO_VERIFY_WHY = (
    "The pre-commit hook enforces this repo's commit identity, and stepping "
    "around it is how the wrong author lands in history."
)


def deny(msg):
    print("guard-git: " + msg, file=sys.stderr)
    sys.exit(2)


def strip_heredocs(cmd):
    """Drop heredoc bodies: their text is data, not commands to police.

    Returns the remaining text and the bodies a shell reads as its script
    (`bash <<EOF`, `cat <<EOF | sh`), which are commands after all.
    """
    lines = cmd.split("\n")
    out, scripts, i = [], [], 0
    while i < len(lines):
        m = HEREDOC.search(lines[i])
        line = HEREDOC.sub("", lines[i]) if m else lines[i]
        out.append(line)
        i += 1
        if m:
            delim, body = m.group(2), []
            while i < len(lines) and lines[i].strip() != delim:
                body.append(lines[i])
                i += 1
            i += 1
            if feeds_shell(line):
                scripts.append("\n".join(body))
    return "\n".join(out), scripts


def logical_lines(cmd):
    """Split where the shell ends a command at a newline.

    Not inside quotes, not after a backslash (a backslash-newline joins the
    lines), and not inside a comment, which is dropped here.
    """
    lines, cur, quote, comment, i = [], [], None, False, 0
    while i < len(cmd):
        c = cmd[i]
        if comment:
            if c == "\n":
                comment = False
                lines.append("".join(cur))
                cur = []
        elif quote:
            cur.append(c)
            if c == "\\" and quote == '"' and i + 1 < len(cmd):
                i += 1
                cur.append(cmd[i])
            elif c == quote:
                quote = None
        elif c == "\\" and i + 1 < len(cmd):
            i += 1
            if cmd[i] != "\n":
                cur += [c, cmd[i]]
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif c == "#" and (not cur or cur[-1] in " \t;&|()"):
            comment = True
        elif c == "\n":
            lines.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    lines.append("".join(cur))
    return lines


def segments(cmd):
    """Split into command segments, honouring quotes. None if unparseable."""
    segs = []
    for line in logical_lines(cmd):
        lex = shlex.shlex(line, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        # logical_lines already dropped real comments. shlex would also treat
        # a `#` inside a word as one and swallow the rest of the line with it.
        lex.commenters = ""
        try:
            tokens = list(lex)
        except ValueError:
            return None
        cur = []
        for tok in tokens:
            if tok and set(tok) <= SEPARATORS:
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur:
            segs.append(cur)
    return segs


def head(seg):
    """(command, args) past leading VAR=val assignments and wrappers.

    A wrapper's own options go with it, and the value of those that take one,
    so `env -u NAME git push` and `timeout 60 git push` read as git. The
    command line `env -S '<cmd>'` splits out is handed on as an eval. Commands
    compare by basename, so `/usr/bin/git` is git.
    """
    i = 0
    while i < len(seg):
        if ASSIGN.match(seg[i]):
            i += 1
            continue
        name = os.path.basename(seg[i])
        if name not in WRAPPERS:
            return name, seg[i + 1 :]
        i += 1
        while i < len(seg) and seg[i].startswith("-"):
            opt = seg[i]
            if name == "env" and opt in ("-S", "--split-string"):
                return "eval", seg[i + 1 :]
            if name == "env" and opt.startswith("--split-string="):
                return "eval", [opt.split("=", 1)[1]] + seg[i + 1 :]
            if name == "env" and opt.startswith("-S"):
                return "eval", [opt[2:]] + seg[i + 1 :]
            i += 2 if opt in WRAPPERS[name] else 1
        if name == "timeout":
            i += 1  # the duration comes before the command
    return None, []


def shell_scripts(args):
    """Command strings a shell runs from its arguments.

    `-c '<cmd>'`, whatever flags sit around it, and a `<<< '<cmd>'` here-string.
    """
    scripts, has_c, skip = [], False, False
    for tok in args:
        if skip:
            skip = False
        elif tok in SHELL_VALUE_OPTS:
            skip = True
        elif tok.startswith("--"):
            continue
        elif tok[:1] in ("-", "+") and len(tok) > 1:
            has_c = has_c or "c" in tok[1:]
        else:
            if has_c:
                scripts.append(tok)
            break
    if "<<<" in args:
        at = args.index("<<<")
        scripts += args[at + 1 : at + 2]
    return scripts


def shell_reads_stdin(args):
    """Whether a shell takes its script from stdin.

    That means no `-c`, and no script file unless `-s` makes the operands
    arguments.
    """
    skip = False
    for tok in args:
        if skip:
            skip = False
        elif tok in SHELL_VALUE_OPTS:
            skip = True
        elif tok.startswith("--"):
            continue
        elif tok[:1] in ("-", "+") and len(tok) > 1:
            if "c" in tok[1:]:
                return False
            if "s" in tok[1:]:
                return True
        else:
            return False
    return True


def feeds_shell(line):
    """Whether a heredoc on this line ends up as a shell's script."""
    for seg in segments(line) or []:
        cmd, args = head(seg)
        if cmd in SHELLS and shell_reads_stdin(args):
            return True
    return False


def strip_options(args, value_opts):
    """args with leading options dropped; those in value_opts take the next token too."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in value_opts else 1
    return args[i:]


def git_config_keys(args):
    """Config keys set by git's own leading `-c <k>=<v>` / `--config-env`.

    Lowercased: config section and key names are case-insensitive.
    """
    keys, i = [], 0
    while i < len(args) and args[i].startswith("-"):
        opt = args[i]
        if opt in ("-c", "--config-env") and i + 1 < len(args):
            keys.append(args[i + 1].split("=", 1)[0].lower())
        elif opt.startswith("--config-env="):
            keys.append(opt[len("--config-env=") :].split("=", 1)[0].lower())
        i += 2 if opt in GIT_VALUE_OPTS else 1
    return keys


def commit_skips_hooks(args):
    """Whether `git commit` args carry -n, the short form of --no-verify.

    Alone or in a cluster like `-anm`, but not as the value of another option.
    """
    skip = False
    for a in args:
        if skip:
            skip = False
        elif a == "--":
            return False
        elif a.startswith("--"):
            skip = a in COMMIT_VALUE_LONGS
        elif a.startswith("-") and len(a) > 1:
            for k, ch in enumerate(a[1:], 1):
                if ch == "n":
                    return True
                if ch in COMMIT_VALUE_SHORTS:
                    skip = k == len(a) - 1  # no attached value: it is the next token
                    break
                if ch in COMMIT_OPTIONAL_SHORTS:
                    break
    return False


def writes_hooks_path(args):
    """Whether `git config` args set, unset or replace core.hooksPath."""
    lowered = [a.lower() for a in args]
    if "core.hookspath" not in lowered:
        return False
    if args[:1] in (["set"], ["unset"]) or set(args) & CONFIG_WRITE_FLAGS:
        return True
    if args[:1] in (["get"], ["list"]) or set(args) & CONFIG_READ_FLAGS:
        return False
    # Legacy `git config <key> [<value>]`: a value after the key is a write.
    after = args[lowered.index("core.hookspath") + 1 :]
    return any(not a.startswith("-") for a in after)


def git(*args):
    try:
        return subprocess.run(
            ("git",) + args, capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:
        return ""


def require_approval(what, wants=None, why="the command couldn't be read"):
    """Note a publish; settle() decides once the whole command is read.

    `wants` lists the Publish lines it needs, as tuples line_for() can write,
    or is None when no card can name it, `why` saying so.
    """
    PENDING.append((what, wants, why))


def line_for(want):
    kind, a, b = (want + (None,))[:3]
    if kind in ("push", "force-push"):
        return "%s %s to %s" % (kind, a[:7], b)
    if kind == "push tag":
        return "push tag %s at %s" % (a, b[:7])
    if kind == "delete":
        return "delete %s %s" % (a, b)
    if kind == "open PR":
        return "open PR %s into %s" % (a, b)
    if kind == "merge PR":
        return "merge PR #%s" % a
    return "release %s" % a


def parse_line(text):
    """A card's Publish line as the tuple a command's wants are, or None."""
    t = text.replace("`", "").strip()
    if t.endswith("."):
        t = t[:-1]  # the end of a sentence: no ref name ends in a dot
    for kind, form in LINE_FORMS:
        m = form.fullmatch(t)
        if m:
            return (kind,) + m.groups()
    return None


def matches(want, line):
    if want[0] != line[0] or len(want) != len(line):
        return False
    at = SHA_FIELD.get(want[0])
    return all(
        w.startswith(l) if i == at else w == l
        for i, (w, l) in enumerate(zip(want, line))
    )


def short_ref(name):
    for prefix in ("refs/heads/", "refs/tags/"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def commit(name):
    """The full sha `name` resolves to in the project checkout.

    Every worktree shares its refs and objects, but not HEAD, so HEAD and
    `@` resolve to nothing here.
    """
    if not name or name.startswith(("HEAD", "@", "-")):
        return None
    sha = git("rev-parse", "--verify", "--quiet", "--end-of-options", name + "^{commit}")
    return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def is_tag(name):
    if name.startswith("refs/"):
        return name.startswith("refs/tags/")
    return bool(git("rev-parse", "--verify", "--quiet", "--end-of-options", "refs/tags/" + name))


def push_wants(args):
    """The Publish lines a `git push` needs: (lines, None), or (None, why)."""
    force = delete = False
    rest, i = [], 1
    while i < len(args):
        a = args[i]
        if a == "--":
            rest += args[i + 1 :]
            break
        if a in FORCE_FLAGS or a.startswith("--force-with-lease="):
            force = True
        elif a in ("-d", "--delete"):
            delete = True
        elif a in PUSH_BROAD:
            return None, "%s pushes more than a card can name" % a
        elif a in PUSH_VALUE_OPTS:
            i += 1
        elif not a.startswith("-"):
            rest.append(a)
        i += 1
    if len(rest) < 2 or rest[0] != "origin":
        return None, ("name the remote and what goes where, as in "
                      "git push origin <sha>:refs/heads/<branch>")
    wants = []
    for spec in rest[1:]:
        if spec.startswith("+"):
            force, spec = True, spec[1:]
        src, colon, dst = spec.partition(":")
        if delete or (colon and not src):
            name = dst or src
            if short_ref(name) in PROTECTED:
                return None, "%s isn't deleted by an agent" % short_ref(name)
            wants.append(("delete", "tag" if is_tag(name) else "branch", short_ref(name)))
            continue
        sha = commit(src)
        if sha is None and src.startswith(("HEAD", "@")):
            return None, ("name the commit by its sha or a branch, not %r: HEAD "
                          "differs from worktree to worktree" % src)
        if sha is None:
            return None, "%r isn't a commit or branch in this repo" % src
        dst = dst or src
        if is_tag(dst):
            if force:
                return None, "a card doesn't move a tag"
            wants.append(("push tag", short_ref(dst), sha))
        elif dst.startswith("refs/") and not dst.startswith("refs/heads/"):
            return None, "a card names branches and tags, not %s" % dst
        elif re.fullmatch(SHA, short_ref(dst)):
            return None, "name the branch: git push origin <sha>:refs/heads/<branch>"
        elif short_ref(dst) in PROTECTED:
            return None, "%s moves only when a PR merges, or by the user's own push" % short_ref(dst)
        else:
            wants.append(("force-push" if force else "push", sha, short_ref(dst)))
    return wants, None


def flag(args, short, long):
    for i, a in enumerate(args):
        if a in (short, long) and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(long + "="):
            return a.split("=", 1)[1]
    return None


def positional(args, value_opts):
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            return args[i + 1] if i + 1 < len(args) else None
        if a in value_opts:
            i += 2
            continue
        if not a.startswith("-"):
            return a
        i += 1
    return None


def gh_wants(args):
    """The Publish line a `gh pr create|merge` or `gh release create` needs."""
    if args[:2] == ["pr", "create"]:
        base, head = flag(args, "-B", "--base"), flag(args, "-H", "--head")
        if not (base and head):
            return None, "name both --base and --head"
        return [("open PR", head, base)], None
    if args[:2] == ["pr", "merge"]:
        m = re.fullmatch(r"#?(\d+)|.*/pull/(\d+)/?", positional(args[2:], MERGE_VALUE_OPTS) or "")
        if not m:
            return None, "name the PR by its number"
        return [("merge PR", m.group(1) or m.group(2))], None
    tag = positional(args[2:], RELEASE_VALUE_OPTS)
    if not tag:
        return None, "name the tag"
    return [("release", tag)], None


def hub():
    """(url, token) of the hiroba hub, or None."""
    try:
        with open(HIROBA_CONFIG) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = {}
    url = os.environ.get("HIROBA_URL") or cfg.get("url")
    token = os.environ.get("HIROBA_TOKEN") or cfg.get("token")
    return (url.rstrip("/"), token) if url and token else None


def card_lines(entry, now):
    """The Publish lines an inbox decision approves.

    None unless it is the user's Go on a card in the last day (the hub alone
    writes decisions, and only for a click from the signed-in reviewer), and
    the entry holds the full text of the card they clicked. Only the lead,
    above the first ## heading, counts.
    """
    src, fields = entry.get("source") or {}, entry.get("fields") or {}
    action, picks = fields.get("action"), fields.get("picks") or ""
    body = entry.get("body") or ""
    # The hub records a click only on a card in decisions/. A proposal the
    # user saved is stamped the same way but names who proposed it.
    if (src.get("by"), src.get("via")) != ("user", "card") or src.get("proposed_by"):
        return []
    if not (src.get("card") or "").startswith("decisions/"):
        return []
    # A card without options gets its Go two ways: Authorize on the Today
    # page records "accepted" with the user's note, Go ahead on the card's
    # own page "chose" with "go". A pick among options isn't a Go.
    if action == "accepted":
        head = "Accepted: %s (" % picks if picks else "Accepted ("
    elif action == "chose" and (picks == "go" or picks.startswith("go |")):
        head = "Picked: %s (" % picks
    else:
        return []
    try:
        age = now - datetime.fromisoformat(entry["updated_at"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return []
    if not -300 <= age <= CARD_WINDOW:
        return []
    m = PICKED_DATE.match(body, len(head)) if body.startswith(head) else None
    text = body[m.end() :] if m else ""
    sha = hashlib.sha256(text.encode()).hexdigest()
    if not text or sha != fields.get("sha") or sha != src.get("sha"):
        return []
    out = []
    for raw in text.split("\n## ", 1)[0].splitlines():
        m = PUBLISH_LINE.fullmatch(raw)
        line = parse_line(m.group(1)) if m else None
        if line:
            out.append(Approval(src.get("card") or "", sha, line, " ".join(m.group(1).split())))
    return out


def card_approvals(wants=(), spent=frozenset()):
    """([Approval], None) from the hub's newest decisions, or ([], trouble).

    Reading stops early once every want has an unspent match: each decision
    is a round trip.
    """
    found = hub()
    if found is None:
        return [], "no hiroba inbox is configured"
    # Here, not at the top: it costs every command ~25 ms, and most never publish.
    import urllib.parse
    import urllib.request

    url, token = found
    deadline = time.monotonic() + HUB_BUDGET

    def get(path):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("no answer within %gs" % HUB_BUDGET)
        req = urllib.request.Request(url + path, headers={"Authorization": "Bearer " + token})
        with urllib.request.urlopen(req, timeout=min(3.0, left)) as r:
            return json.load(r)

    try:
        out, now = [], time.time()
        for hit in get("/api/ref?kind=decision&limit=%d" % RECENT):
            if (hit.get("source") or {}).get("by") == "user":
                entry = get("/api/ref/decision/" + urllib.parse.quote(hit["id"], safe=""))
                out += card_lines(entry, now)
                if wants and all(any((a.sha, a.text) not in spent and matches(w, a.line)
                                     for a in out) for w in wants):
                    break
        return out, None
    except Exception as e:
        return [], "the inbox couldn't be read: %s" % e


def spent_lines():
    """The (card sha, line) pairs already let through."""
    spent = set()
    if os.path.exists(LEDGER):
        with open(LEDGER) as f:
            for row in f:
                if row.strip():
                    e = json.loads(row)
                    spent.add((e["sha"], e["line"]))
    return spent


@contextlib.contextmanager
def ledger():
    """spent_lines(), read again and held under a lock until the block ends."""
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER + ".lock", "a") as lock:
        if fcntl:
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield spent_lines()


def refusal(what, wants, why, trouble):
    touch = ("If the inbox is down, the user can approve one publish instead with:\n"
             "  mkdir -p %s && touch %s" % (os.path.dirname(LOCK), LOCK))
    if not wants:
        return "%s needs the user's approval, and no card can approve it as written: %s.\n%s" % (
            what, why, touch)
    lines = "\n".join("  Publish: " + line_for(w) for w in wants)
    msg = ("%s needs the user's approval. Put %s in the lead of an inbox card, above its "
           "first ## heading, and wait for their Go; it then goes through once, within "
           "%d hours of the click:\n%s"
           % (what, "this line" if len(wants) == 1 else "these lines", CARD_WINDOW // 3600, lines))
    if trouble:
        msg += "\n(%s.)" % trouble
    return msg + "\n" + touch


def settle(pending):
    """Let the command's publishes through, or deny the whole command.

    Each publish needs unspent Publish lines on cards the user said Go to,
    and the lockfile can stand in for one publish. Nothing is spent unless
    every publish passes.
    """
    if not pending:
        return
    wants = [w for _, ws, _ in pending for w in ws or ()]
    approvals, trouble = card_approvals(wants, spent_lines()) if wants else ([], None)
    with ledger() as spent:
        use, short = [], []
        for what, wants, why in pending:
            got = []
            for want in wants or ():
                a = next((a for a in approvals
                          if (a.sha, a.text) not in spent and a not in use and a not in got
                          and matches(want, a.line)), None)
                if a is None:
                    break
                got.append(a)
            if wants and len(got) == len(wants):
                use += got
            else:
                short.append((what, wants, why))
        if short and not (len(short) == 1 and os.path.isfile(LOCK)):
            what, wants, why = short[0]
            deny(refusal(what, wants, why, trouble))
        with open(LEDGER, "a") as f:
            for a in use:
                f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"),
                                    "card": a.card, "sha": a.sha, "line": a.text}) + "\n")
        if short:
            os.remove(LOCK)
            print("guard-git: consumed the publish approval at " + LOCK, file=sys.stderr)
    for a in use:
        print("guard-git: approved by the user's Go on %s: Publish: %s" % (a.card, a.text),
              file=sys.stderr)


def without_redirections(args):
    """args minus the shell's redirections, which shlex hands over as
    separate tokens: `2>&1` as 2, >& and 1, and `> out` as > and out."""
    out, i = [], 0
    while i < len(args):
        if args[i].startswith(("<", ">", "&>")):
            if out and out[-1] in ("0", "1", "2"):
                out.pop()  # the descriptor in 2>&1
            i += 2  # the operator and its target
        else:
            out.append(args[i])
            i += 1
    return out


def read_wants(reader, args):
    # A crash in a hook lets the command run, so a reader that fails leaves
    # the publish to the lockfile instead.
    try:
        return reader(args)
    except Exception as e:
        return None, "the hook couldn't read it (%s)" % e


def check(cmd, args):
    # git accepts any unambiguous prefix of a long option; --no-veri is the
    # shortest one that is not also --no-verbose.
    if any(a.startswith("--no-veri") and "--no-verify".startswith(a) for a in args):
        deny("--no-verify is banned. " + NO_VERIFY_WHY)

    if cmd == "git" and "core.hookspath" in git_config_keys(args):
        deny("Overriding core.hooksPath skips the pre-commit hook just like "
             "--no-verify. " + NO_VERIFY_WHY)

    # The rules below key on the subcommand's position, so read it past the
    # options allowed in front of it. Otherwise `git -C <dir> push` is not a
    # push and walks straight past the approval gate.
    if cmd == "git":
        args = strip_options(args, GIT_VALUE_OPTS)
    elif cmd == "gh":
        args = args[:1] + strip_options(args[1:], GH_VALUE_OPTS)
    argset = set(args)

    if cmd == "git" and args[:1] == ["push"]:
        # A +refspec and --force-with-lease=<ref> force too, and a branch can
        # be named refs/heads/<name>.
        if argset & FORCE_FLAGS or any(
            a.startswith(("+", "--force-with-lease=")) for a in args
        ):
            current = git("branch", "--show-current")
            named = {short_ref(a.lstrip("+").rsplit(":", 1)[-1]) for a in args}
            if (named & PROTECTED) or current in PROTECTED:
                deny(
                    "force-push touching main/next is refused outright. "
                    "Run it in your own terminal if you truly mean it."
                )
        require_approval("push", *read_wants(push_wants, without_redirections(args)))

    if cmd == "gh" and args[:2] in (["pr", "create"], ["pr", "merge"]):
        require_approval("opening/merging a PR", *read_wants(gh_wants, without_redirections(args)))

    if cmd == "gh" and args[:2] == ["release", "create"]:
        require_approval("cutting a release", *read_wants(gh_wants, without_redirections(args)))

    if cmd == "git" and args[:1] == ["commit"] and commit_skips_hooks(args[1:]):
        deny("git commit -n is --no-verify, which is banned. " + NO_VERIFY_WHY)

    if cmd == "git" and args[:1] == ["commit"] and "--amend" in argset:
        on_remote = git("branch", "-r", "--contains", "HEAD")
        if on_remote:
            deny(
                "HEAD is already published on: %s. Never amend a pushed "
                "commit — add a new one."
                % ", ".join(on_remote.split())
            )

    if cmd == "git" and args[:1] == ["config"] and writes_hooks_path(args[1:]):
        deny("Changing core.hooksPath skips the pre-commit hook just like "
             "--no-verify. " + NO_VERIFY_WHY)

    if cmd == "git" and args[:1] == ["add"] and (argset & {"-f", "--force"}):
        if any(marker in a for a in args for marker in LOCAL_ONLY):
            deny(
                "docs/PUNCHLIST.md, docs/WORKLOG.md and .refs/ are per-host "
                "local files. They are never committed."
            )


def scan(raw):
    """Police every git/gh invocation in a command line, nested ones included."""
    text, scripts = strip_heredocs(raw)
    segs = segments(text)
    if segs is None:
        # Unbalanced quotes. Keep only the highest-stakes gate closed rather
        # than guessing at the rest.
        if re.search(r"\bgit\s+push\b|\bgh\s+pr\s+(create|merge)\b", raw):
            require_approval("push")
        return

    for seg in segs:
        cmd, args = head(seg)
        if cmd in ("git", "gh"):
            check(cmd, args)
        elif cmd == "eval":
            scan(" ".join(args))
        elif cmd in SHELLS:
            for script in shell_scripts(args):
                scan(script)
    for script in scripts:
        scan(script)


def main():
    try:
        payload = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    if payload.get("tool_name") != "Bash":
        sys.exit(0)
    raw = payload.get("tool_input", {}).get("command", "")
    if not raw.strip():
        sys.exit(0)

    os.chdir(os.environ.get("CLAUDE_PROJECT_DIR", "."))
    scan(raw)
    try:
        settle(PENDING)
    except SystemExit:
        raise
    except Exception as e:
        # A crash would let the command run: deny instead.
        deny("couldn't check the publish approval (%s), so it is refused." % e)
    sys.exit(0)


if __name__ == "__main__":
    main()
