#!/usr/bin/env bash
# scripts/hook-tests.sh — deterministic tests for .claude/hooks/*.
#
# The hooks are the only thing standing between an agent and a bad push, so
# they get tested like code. No model involved: pure stdin/exit-code checks,
# runs in about a second, safe to gate CI on.
#
# The "false positives" block matters as much as the denials. A guard that
# fires on `grep 'git push'` is a guard people learn to ignore.
set -uo pipefail
cd "$(dirname "$0")/.."
export CLAUDE_PROJECT_DIR="$PWD"

# Throwaway lockfile so a real push approval is never consumed by the tests,
# and no real inbox: the card tests below bring a stub one.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
export SPINDLL_PUSH_LOCK="$TMP/push.allowed"
export HIROBA_CONFIG="$TMP/no-inbox.json"
unset HIROBA_URL HIROBA_TOKEN

HOOK=".claude/hooks/guard-git.py"
PASS=0
FAIL=0

# want <expected-exit> <name> <command-string>
want() {
  local expect="$1" name="$2" cmd="$3" payload got
  payload=$(python3 -c \
    'import json,sys; print(json.dumps({"tool_name":"Bash","tool_input":{"command":sys.argv[1]}}))' \
    "$cmd")
  printf '%s' "$payload" | python3 "$HOOK" >/dev/null 2>&1
  got=$?
  if [ "$got" = "$expect" ]; then
    PASS=$((PASS + 1))
    printf '  ok   %s\n' "$name"
  else
    FAIL=$((FAIL + 1))
    printf '  FAIL %s (want exit %s, got %s)\n' "$name" "$expect" "$got" >&2
  fi
}

echo "== denials =="
want 2 "push without approval"           'git push origin HEAD'
want 2 "push, no refspec"                'git push'
want 2 "gh pr create"                    'gh pr create --fill'
want 2 "gh pr merge"                     'gh pr merge 86'
want 2 "gh release create"               'gh release create v9.9.9'
want 2 "--no-verify"                     'git commit --no-verify -m wip'
want 2 "push chained after a real cmd"   'cargo test && git push origin HEAD'
want 2 "push inside a subshell"          '(cd /tmp/wt && git push origin main)'
want 2 "push with env prefix"            'GIT_TRACE=1 git push origin HEAD'
want 2 "force-push to main"              'git push --force origin main'
want 2 "force-push shorthand to next"    'git push -f origin next'
want 2 "force-with-lease to main"        'git push --force-with-lease origin HEAD:main'
want 2 "git add -f PUNCHLIST"            'git add -f docs/PUNCHLIST.md'
want 2 "git add --force .refs"           'git add --force .refs/review/x.md'
want 2 "push after git -C <dir>"         'git -C /tmp/wt push origin HEAD'
want 2 "push after git -c <k=v>"         'git -c core.sshCommand=ssh push origin HEAD'
want 2 "push after --git-dir=<path>"     'git --git-dir=.git push origin HEAD'
want 2 "push after --work-tree <path>"   'git --work-tree /tmp/wt push'
want 2 "push after stacked git options"  'git --no-pager -C . -c x.y=z push'
want 2 "git add -f PUNCHLIST after -C"   'git -C . add -f docs/PUNCHLIST.md'
want 2 "gh pr create after -R <repo>"    'gh pr -R Iito/spindll create --fill'
want 2 "gh pr merge after --repo=<repo>" 'gh pr --repo=Iito/spindll merge 86'
want 2 "gh release create after -R"      'gh release -R Iito/spindll create v9.9.9'
want 2 "push after env -i"               'env -i git push origin HEAD'
want 2 "push after env -u NAME"          'env -u GIT_DIR git push origin HEAD'
want 2 "push after env -S <cmd>"         "env -S 'git push origin HEAD'"
want 2 "push after command -p"           'command -p git push origin HEAD'
want 2 "push after time -p"              'time -p git push origin HEAD'
want 2 "push after sudo -u <user>"       'sudo -u mansa git push origin HEAD'
want 2 "push after timeout <secs>"       'timeout 60 git push origin HEAD'
want 2 "push after timeout -k <d> <d>"   'timeout -k 5 60 git push'
want 2 "push after nice -n <n>"          'nice -n 10 git push'
want 2 "push inside bash -c"             "bash -c 'git push origin HEAD'"
want 2 "push inside sh -lc"              "sh -lc 'cd /tmp/wt && git push'"
want 2 "push inside zsh -o <opt> -c"     "zsh -o errexit -c 'git push'"
want 2 "push inside eval"                "eval 'git push origin HEAD'"
want 2 "push inside env -i bash -c"      "env -i bash -c 'git push'"
want 2 "push in a here-string to bash"   "bash <<< 'git push'"
want 2 "push in a heredoc fed to bash"   "bash <<'EOF'
git push origin HEAD
EOF"
want 2 "push in a heredoc piped to sh"   "cat <<'EOF' | sh
git push
EOF"
want 2 "push via /usr/bin/git"           '/usr/bin/git push origin HEAD'
want 2 "push via /usr/bin/env git"       '/usr/bin/env git push'
want 2 "gh pr create via a full path"    '/opt/homebrew/bin/gh pr create --fill'
want 2 "push on the line after cd"       "cd /tmp/wt
git push origin HEAD"
want 2 "push after a commented line"     "cargo test # don't push yet
git push"
want 2 "push across a line continuation" 'git \
  push origin HEAD'
want 2 "commit -n"                       'git commit -n -m wip'
want 2 "commit -n inside a cluster"      'git commit -anm wip'
want 2 "abbreviated --no-verify"         'git commit --no-veri -m wip'
want 2 "-c core.hooksPath on commit"     'git -c core.hooksPath=/dev/null commit -m wip'
want 2 "-c core.hooksPath in any case"   'git -c CORE.HOOKSPATH=/tmp commit -m wip'
want 2 "--config-env core.hooksPath"     'git --config-env=core.hooksPath=H commit -m wip'
want 2 "git config sets core.hooksPath"  'git config core.hooksPath /dev/null'
want 2 "git config unsets core.hooksPath" 'git config --unset core.hooksPath'

echo "== allowances =="
want 0 "plain commit"                    'git commit -m "feat: thing"'
want 0 "status"                          'git status --short'
want 0 "normal add"                      'git add src/http.rs'
want 0 "add -f on a normal path"         'git add -f target/keep.txt'
want 0 "cargo build"                     'cargo build --features cli,http'
want 0 "fetch"                           'git fetch origin'
want 0 "log"                             'git log --oneline -5'
want 0 "status after git -C <dir>"       'git -C /tmp/wt status --short'
want 0 "gh pr list after -R <repo>"      'gh pr -R Iito/spindll list'
want 0 "env -i without git"              'env -i cargo test'
want 0 "timeout without git"             'timeout 60 cargo test'
want 0 "bash -c without git"             "bash -c 'cargo test'"
want 0 "bash running a script file"      'bash scripts/ratchet.sh'
want 0 "lines without git"               "cd /tmp
ls -la"
want 0 "git log -n"                      'git log -n 5'
want 0 "read core.hooksPath"             'git config --get core.hooksPath'
want 0 "legacy read of core.hooksPath"   'git config core.hooksPath'

echo "== false positives the string-matching version got wrong =="
want 0 "grep for the phrase git push"    "grep -rn 'git push' docs/"
want 0 "echo mentioning git push"        'echo "remember: git push needs approval"'
want 0 "heredoc body mentioning push"    "cat > /tmp/a.md <<'EOF'
run git push --force origin main
EOF"
want 0 "test name containing next"       'cargo test next_token'
want 0 "branch named next-thing"         'git checkout -b feat/next-thing'
want 0 "no-verify inside a quoted docstring" 'echo "never pass --no-verify"'
want 0 "-C into a directory named push"  'git -C push status'
want 0 "-c value mentioning push"        'git -c alias.p=push log --oneline -1'
want 0 "commit message after -m"         'git commit -m "-n flag docs"'
want 0 "commit -mn is the message n"     'git commit -mn'
want 0 "quoted newline before push text" 'echo "a
git push"'
want 0 "comment line mentioning push"    "# remember: git push needs approval
cargo test"
want 0 "heredoc to python mentioning push" "python3 - <<'EOF'
print('git push')
EOF"

echo "== the lockfile is consumed exactly once =="
touch "$SPINDLL_PUSH_LOCK"
want 0 "push with approval"              'git push origin HEAD'
want 2 "next push needs a fresh touch"   'git push origin HEAD'
touch "$SPINDLL_PUSH_LOCK"
want 0 "push after -C with approval"     'git -C /tmp/wt push origin HEAD'
want 2 "and that consumed it too"        'git -C /tmp/wt push origin HEAD'
touch "$SPINDLL_PUSH_LOCK"
want 0 "push in bash -c with approval"   "bash -c 'git push origin HEAD'"
want 2 "and that consumed it as well"    "bash -c 'git push origin HEAD'"

echo "== a force push to main or next is refused even with the lockfile =="
touch "$SPINDLL_PUSH_LOCK"
want 2 "a +refspec to main"              'git push origin +HEAD:main'
want 2 "--force to refs/heads/next"      'git push --force origin HEAD:refs/heads/next'
want 2 "--force-with-lease=<ref> to main" 'git push --force-with-lease=main origin HEAD:main'
want 0 "and the lockfile was left alone" 'git push origin HEAD'

echo "== an inbox card's Go approves what it names, once =="
# A stub of the hiroba hub's two read routes, serving decision entries built
# the way the hub builds them from the cards in $TMP/cards.json.
cat > "$TMP/inbox.py" <<'PY'
import hashlib, json, sys
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

def entries():
    try:
        cards = json.load(open(sys.argv[1]))
    except (OSError, ValueError):
        cards = []
    for c in cards:
        sha = hashlib.sha256(c["text"].encode()).hexdigest()
        text = c["text"] + ("Edited after the click.\n" if c["edited"] else "")
        card = "decisions/%s.md" % c["id"]
        picks, action, head = c["picks"], "chose", "Picked: " + c["picks"]
        if picks == "-":
            action = "dismissed"
        elif picks.startswith("authorize"):  # the Today page's button, with any note
            picks = picks[len("authorize"):].lstrip(" |")
            action, head = "accepted", "Accepted: " + picks if picks else "Accepted"
        fields = {"sha": sha, "card": card, "picks": picks, "action": action}
        source = {"by": c["by"], "via": "card", "sha": sha, "card": card}
        if c["by"] == "proposal":  # an agent's proposal the user saved
            fields, source = {}, dict(source, by="user", proposed_by="some-agent")
        yield {"kind": "decision", "id": c["id"], "title": c["id"],
               "body": "%s (2026-11-29 14:25).\n\n%s" % (head, text),
               "fields": fields, "source": source,
               "updated_at": (datetime.now(timezone.utc) - timedelta(seconds=c["age"])).isoformat()}

class Inbox(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if self.headers.get("Authorization") != "Bearer test-token":
            return self.reply(401, "the inbox refused the token")
        if path == "/api/ref":
            return self.reply(200, [{"id": e["id"], "source": e["source"]} for e in entries()])
        for e in entries():
            if path == "/api/ref/decision/" + e["id"]:
                return self.reply(200, e)
        self.reply(404, "not found")

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = ThreadingHTTPServer(("127.0.0.1", 0), Inbox)
open(sys.argv[2], "w").write(str(server.server_address[1]))
server.serve_forever()
PY
python3 "$TMP/inbox.py" "$TMP/cards.json" "$TMP/inbox.port" &
INBOX=$!
trap 'kill "$INBOX" 2>/dev/null; rm -rf "$TMP"' EXIT
for _ in $(seq 50); do [ -s "$TMP/inbox.port" ] && break; sleep 0.1; done
PORT=$(cat "$TMP/inbox.port")
printf '{"url": "http://127.0.0.1:%s", "token": "test-token"}' "$PORT" > "$TMP/inbox.json"
printf '{"url": "http://127.0.0.1:%s", "token": "wrong"}' "$PORT" > "$TMP/wrong-token.json"
export HIROBA_CONFIG="$TMP/inbox.json"

# cards '<id>|<picks>|<age s>|<by>|<edited 0/1>|<lead lines; ...>|<lines below ## Decision>' ...
# sets what the inbox holds. Picks "-" stands for Not now, "authorize" for the
# Today page's button, and "~" for the " | " before a note; by "proposal" for
# an agent's proposal the user saved.
cards() {
  python3 - "$TMP/cards.json" "$@" <<'PY'
import json, sys
out = []
for spec in sys.argv[2:]:
    id_, picks, age, by, edited, lead, below = spec.split("|")
    picks = picks.replace("~", " | ")
    lines = lambda s: "".join(l.strip() + "\n" for l in s.split(";") if l.strip())
    text = ("Destination: https://github.com/Iito/spindll\n\n**Go = test card %s.**\n\n%s\n"
            "## Decision\n\nA test.\n\n%s" % (id_, lines(lead), lines(below)))
    out.append({"id": id_, "picks": picks, "age": int(age), "by": by, "edited": edited == "1",
                "text": text})
json.dump(out, open(sys.argv[1], "w"))
PY
}

SHA=$(git rev-parse HEAD)
S7=${SHA:0:7}
PUSH="git push origin $SHA:refs/heads/test/cards"
rm -f "$SPINDLL_PUSH_LOCK"

cards "c1|go|60|user|0|Publish: push $S7 to test/cards|"
want 0 "push the card names"             "$PUSH"
want 2 "the same line a second time"     "$PUSH"
cards "c2|go|60|user|0|Publish: push \`$S7\` to \`test/cards\`.|"
want 2 "a branch the card doesn't name"  "git push origin $SHA:refs/heads/test/other"
want 2 "a commit the card doesn't name"  "git push origin 0000000:refs/heads/test/cards"
want 2 "HEAD, which can't be checked"    'git push origin HEAD:refs/heads/test/cards'
want 2 "a force push on a push line"     "git push --force origin $SHA:refs/heads/test/cards"
want 0 "backticks and a full stop"       "$PUSH"
cards "c3|go|60|user|0|Publish: force-push $S7 to test/cards|"
want 0 "force-push line"                 "git push --force-with-lease origin $SHA:refs/heads/test/cards"
cards "c4|-|60|user|0|Publish: push $S7 to test/cards|"
want 2 "Not now"                         "$PUSH"
cards "c5|a|60|user|0|Publish: push $S7 to test/cards|"
want 2 "a pick among options"            "$PUSH"
cards "c6|go|60|agent|0|Publish: push $S7 to test/cards|"
want 2 "a click not by the user"         "$PUSH"
cards "c7|go|60|user|1|Publish: push $S7 to test/cards|"
want 2 "a card edited after the click"   "$PUSH"
cards "c8|go|90000|user|0|Publish: push $S7 to test/cards|"
want 2 "a click over a day old"          "$PUSH"
cards "c9|go|60|user|0||Publish: push $S7 to test/cards"
want 2 "a line below the lead"           "$PUSH"
cards "c10|go|60|user|0|Publish: push $S7 to main|"
want 2 "main, even with a card"          "git push origin $SHA:refs/heads/main"
cards "c11|go~after CI|60|user|0|Publish: push $S7 to test/cards|"
want 0 "a Go with conditions"            "$PUSH"

cards "c12|go|60|user|0|Publish: push tag v0.0.0-cards at $S7;Publish: delete branch test/gone;Publish: open PR test/cards into next;Publish: merge PR #131;Publish: release v0.0.0-cards|"
want 0 "a tag"                           "git push origin $SHA:refs/tags/v0.0.0-cards"
want 0 "a branch deletion"               'git push origin --delete test/gone'
want 2 "a PR into a base not named"      'gh pr create --base main --head test/cards --fill'
want 2 "a PR without --base and --head"  'gh pr create --fill'
want 0 "the PR the card names"           'gh pr create --base next --head test/cards --fill'
want 0 "a merge by number"               'gh pr merge 131 --squash'
want 0 "a release"                       'gh release create v0.0.0-cards --notes x'

cards "c13|go|60|user|0|Publish: push $S7 to test/two|"
want 2 "two publishes, one approved"     "git push origin $SHA:refs/heads/test/two && gh pr create --base next --head test/two --fill"
want 0 "which spent nothing"             "git push origin $SHA:refs/heads/test/two"
cards "c14|go|60|user|0|Publish: push $S7 to test/three|"
touch "$SPINDLL_PUSH_LOCK"
want 0 "the lockfile covers the other"   "git push origin $SHA:refs/heads/test/three && gh pr create --base next --head test/three --fill"
want 2 "and is gone after"               'gh pr create --base next --head test/three --fill'

cards "c16|authorize|60|user|0|Publish: push $S7 to test/authorize|"
want 0 "Authorize on the Today page"     "git push origin $SHA:refs/heads/test/authorize"
cards "c17|authorize~after CI|60|user|0|Publish: push $S7 to test/authorize|"
want 0 "Authorize with a note"           "git push origin $SHA:refs/heads/test/authorize"
cards "c18|go|60|proposal|0|Publish: push $S7 to test/proposal|"
want 2 "a proposal the user saved"       "git push origin $SHA:refs/heads/test/proposal"

cards "c19|go|60|user|0|Publish: push $S7 to test/redirect;Publish: open PR test/redirect into next|"
want 0 "a push with its output redirected" "git push origin $SHA:refs/heads/test/redirect 2>&1 | tail -2"
want 0 "a PR with its output redirected"   'gh pr create --base next --head test/redirect --fill > /dev/null 2>&1'

cards "c15|go|60|user|0|Publish: push $S7 to test/cards|"
HIROBA_CONFIG="$TMP/wrong-token.json" want 2 "a token the inbox refuses" "$PUSH"
kill "$INBOX" 2>/dev/null
wait "$INBOX" 2>/dev/null
want 2 "the inbox down"                  "$PUSH"
touch "$SPINDLL_PUSH_LOCK"
want 0 "the lockfile while it's down"    "$PUSH"

echo
printf 'hook-tests: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
