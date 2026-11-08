#!/usr/bin/env bash
# push-to-github.sh: unpack the Mimic-5 archive and push everything to your existing GitHub repo.
#
#   ./push-to-github.sh                                    # uses ./Mimic-5-v0.1.3.tar.gz or ./Mimic-5.tar.gz next to this script
#   ./push-to-github.sh ~/Downloads/Mimic-5-v0.1.3.tar.gz --tag v0.1.3
#
# Assumes git (and ideally the GitHub CLI `gh`) are installed and already logged in on this machine.
# Never force-pushes. Safe to run again.

set -euo pipefail

REPO="5ivesaw/Mimic-5"
BRANCH=""                       # empty = use the repo's default branch (or "main" if the repo is empty)
WORKDIR="${HOME}/Mimic-5"       # the local clone this script creates / reuses
ARCHIVE=""
TAG=""
USE_SSH=0
REMOTE_URL=""                   # overrides everything (handy for testing against a local bare repo)
MIRROR=0
SET_META=1
ASSUME_YES=0
DRY_RUN=0
MESSAGE=""

DESCRIPTION="Real-time voice-chat ransom note: learns the words people say in voice chat, then speaks what you type by stitching their own clips together through a virtual microphone. Concatenative unit selection, permanent voice bank, instant Echo replay, no GPU. Linux + Windows."
TOPICS=(voice-chat concatenative-synthesis unit-selection speech-synthesis virtual-microphone vosk pyside6 discord audio python)

# ---------------------------------------------------------------------------------------------------- output helpers
if [ -t 1 ] && command -v tput >/dev/null 2>&1 && [ "$(tput colors 2>/dev/null || echo 0)" -ge 8 ]; then
  B=$(tput bold); D=$(tput dim); R=$(tput sgr0); RED=$(tput setaf 1); GRN=$(tput setaf 2); YEL=$(tput setaf 3); CYA=$(tput setaf 6)
else
  B=""; D=""; R=""; RED=""; GRN=""; YEL=""; CYA=""
fi
step() { printf '%s==>%s %s%s%s\n' "$CYA" "$R" "$B" "$*" "$R"; }
ok()   { printf '  %s✓%s %s\n' "$GRN" "$R" "$*"; }
note() { printf '  %s%s%s\n' "$D" "$*" "$R"; }
warn() { printf '  %s!%s %s\n' "$YEL" "$R" "$*" >&2; }
die()  { printf '\n%s✗ %s%s\n' "$RED" "$*" "$R" >&2; exit 1; }

usage() {
  cat <<EOF
${B}push-to-github.sh${R}: unpack the Mimic-5 archive and push it to your existing GitHub repo

Usage: $(basename "$0") [ARCHIVE] [options]

  ARCHIVE              path to Mimic-5-v0.1.3.tar.gz (default: ./Mimic-5-v0.1.3.tar.gz next to this script)

Options:
  --repo OWNER/NAME    target repo                        (default: ${REPO})
  --branch NAME        branch to push                     (default: the repo's default branch, "main" if empty)
  --dir PATH           local clone to use / create        (default: ${WORKDIR})
  --tag vX.Y.Z         also create + push this tag; the Release workflow then builds the Linux and Windows downloads
  --message "text"     commit message                     (default: a descriptive one)
  --ssh                use git@github.com:... instead of https
  --mirror             also DELETE files in the repo that are not in the archive (default: leave them alone)
  --no-meta            do not touch the repo description / topics
  --dry-run            do everything except push, tag and edit the repo
  -y, --yes            do not ask for confirmation
  -h, --help           this text
EOF
}

# ---------------------------------------------------------------------------------------------------- arguments
while [ $# -gt 0 ]; do
  case "$1" in
    --repo)     REPO="${2:?--repo needs OWNER/NAME}"; shift 2 ;;
    --branch)   BRANCH="${2:?--branch needs a name}"; shift 2 ;;
    --dir)      WORKDIR="${2:?--dir needs a path}"; shift 2 ;;
    --tag)      TAG="${2:?--tag needs a name like v0.1.3}"; shift 2 ;;
    --message)  MESSAGE="${2:?--message needs text}"; shift 2 ;;
    --remote)   REMOTE_URL="${2:?--remote needs a URL or path}"; shift 2 ;;
    --ssh)      USE_SSH=1; shift ;;
    --mirror)   MIRROR=1; shift ;;
    --no-meta)  SET_META=0; shift ;;
    --dry-run)  DRY_RUN=1; shift ;;
    -y|--yes)   ASSUME_YES=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    -*)         usage >&2; die "unknown option: $1" ;;
    *)          [ -z "$ARCHIVE" ] || die "only one archive path, please"; ARCHIVE="$1"; shift ;;
  esac
done

case "$REPO" in */*) ;; *) die "--repo must look like OWNER/NAME" ;; esac
if [ -n "$TAG" ]; then
  case "$TAG" in v[0-9]*) ;; *) die "tag should look like v0.1.3 (the Release workflow triggers on v*)" ;; esac
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "$ARCHIVE" ]; then
  for c in \
    "$SCRIPT_DIR/Mimic-5-v0.1.3.tar.gz" \
    "$PWD/Mimic-5-v0.1.3.tar.gz" \
    "$SCRIPT_DIR/Mimic-5.tar.gz" \
    "$PWD/Mimic-5.tar.gz"
  do
    [ -f "$c" ] && { ARCHIVE="$c"; break; }
  done
fi
[ -n "$ARCHIVE" ] && [ -f "$ARCHIVE" ] || die "can't find the archive. Put Mimic-5-v0.1.3.tar.gz next to this script or pass its path."
ARCHIVE="$(cd "$(dirname "$ARCHIVE")" && pwd)/$(basename "$ARCHIVE")"

# ---------------------------------------------------------------------------------------------------- pre-flight
step "Checking this machine"
command -v git >/dev/null 2>&1 || die "git is not installed (sudo apt install git)"
command -v tar >/dev/null 2>&1 || die "tar is not installed"
HAVE_GH=0
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then HAVE_GH=1; fi
if [ "$HAVE_GH" = 1 ]; then ok "git + GitHub CLI (logged in as $(gh api user --jq .login 2>/dev/null || echo '?'))"
else ok "git"; note "GitHub CLI not found or not logged in: using plain git credentials, and skipping repo description/topics"; fi

if [ -f "${ARCHIVE}.sha256" ] && command -v sha256sum >/dev/null 2>&1; then
  ( cd "$(dirname "$ARCHIVE")" && sha256sum -c "$(basename "${ARCHIVE}.sha256")" >/dev/null 2>&1 ) \
    || die "checksum mismatch: the archive is damaged or was changed. Download it again."
  ok "archive checksum matches"
fi

# ---------------------------------------------------------------------------------------------------- extract
step "Unpacking $(basename "$ARCHIVE")"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/mimic5-push.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
listing="$(tar -tzf "$ARCHIVE")" || die "that file isn't a readable .tar.gz archive"
if printf '%s\n' "$listing" | grep -qE '(^/|(^|/)\.\.(/|$))'; then die "the archive contains unsafe paths; refusing to extract"; fi
tar -xzf "$ARCHIVE" -C "$TMP"
shopt -s nullglob dotglob
tops=("$TMP"/*)
shopt -u nullglob dotglob
if [ "${#tops[@]}" -eq 1 ] && [ -d "${tops[0]}" ]; then SRC="${tops[0]}"; else SRC="$TMP"; fi
[ -f "$SRC/pyproject.toml" ] && [ -d "$SRC/src/mimic5" ] || die "that doesn't look like the Mimic-5 project (no pyproject.toml / src/mimic5)"
[ ! -e "$SRC/.git" ] || die "the archive contains a .git folder; refusing (it would overwrite your repo's history)"
NFILES=$(find "$SRC" -type f | wc -l | tr -d ' ')
ok "${NFILES} files"

# ---------------------------------------------------------------------------------------------------- get the repo
if [ -n "$REMOTE_URL" ]; then URL="$REMOTE_URL"
elif [ "$USE_SSH" = 1 ]; then URL="git@github.com:${REPO}.git"
else URL="https://github.com/${REPO}.git"; fi

step "Preparing the local copy of ${REPO}"
if [ -d "$WORKDIR/.git" ]; then
  git -C "$WORKDIR" remote get-url origin >/dev/null 2>&1 || die "$WORKDIR is a git repo without an 'origin' remote"
  have="$(git -C "$WORKDIR" remote get-url origin)"
  norm() { printf '%s' "$1" | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##' | tr 'A-Z' 'a-z'; }
  if [ -z "$REMOTE_URL" ] && [ "$(norm "$have")" != "$(norm "$URL")" ]; then
    die "$WORKDIR already points at $have, not $REPO. Pass --dir somewhere else."
  fi
  if [ -n "$(git -C "$WORKDIR" status --porcelain --untracked-files=no)" ]; then
    die "$WORKDIR has uncommitted changes to tracked files. Commit or stash them first, or use --dir."
  fi
  ok "reusing $WORKDIR"
  git -C "$WORKDIR" fetch --quiet origin || die "could not fetch from origin (are you logged in to GitHub?)"
elif [ -e "$WORKDIR" ] && [ -n "$(ls -A "$WORKDIR" 2>/dev/null)" ]; then
  die "$WORKDIR exists and is not empty (and is not a git clone). Pass --dir somewhere else."
else
  mkdir -p "$(dirname "$WORKDIR")"
  cloned=0
  if [ -z "$REMOTE_URL" ] && [ "$HAVE_GH" = 1 ] && [ "$USE_SSH" = 0 ]; then
    gh repo clone "$REPO" "$WORKDIR" -- --quiet 2>/dev/null && cloned=1 || true
  fi
  if [ "$cloned" = 0 ]; then
    git clone --quiet "$URL" "$WORKDIR" 2>/dev/null \
      || die "could not clone $URL. Does the repo exist, and are you logged in? (try: gh auth login)"
  fi
  ok "cloned into $WORKDIR"
fi

cd "$WORKDIR"

remote_has_commits=0
git rev-parse --verify --quiet refs/remotes/origin/HEAD >/dev/null 2>&1 && remote_has_commits=1 || true
if [ "$remote_has_commits" = 0 ] && [ -n "$(git for-each-ref --count=1 refs/remotes/origin)" ]; then remote_has_commits=1; fi
if [ -z "$BRANCH" ]; then
  if [ "$remote_has_commits" = 1 ]; then
    BRANCH="$(git symbolic-ref --quiet --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##' || true)"
    [ -n "$BRANCH" ] || BRANCH="$(git for-each-ref --format='%(refname:short)' refs/remotes/origin | sed 's#^origin/##' | grep -v '^HEAD$' | head -1)"
  fi
  [ -n "$BRANCH" ] || BRANCH="main"
fi
if git rev-parse --verify --quiet "refs/remotes/origin/$BRANCH" >/dev/null; then
  git checkout --quiet -B "$BRANCH" "origin/$BRANCH"
else
  git checkout --quiet -B "$BRANCH"
fi
ok "branch: $BRANCH"

if [ -z "$(git config user.name || true)" ] || [ -z "$(git config user.email || true)" ]; then
  if [ "$HAVE_GH" = 1 ]; then
    login="$(gh api user --jq .login)"; uid="$(gh api user --jq .id)"
    git config user.name "$login"; git config user.email "${uid}+${login}@users.noreply.github.com"
    note "no git identity configured: using ${login} (this clone only)"
  else
    die "git doesn't know who you are. Run: git config --global user.name \"Your Name\" && git config --global user.email you@example.com"
  fi
fi

# ---------------------------------------------------------------------------------------------------- copy files in
step "Copying the project into the repo"
if [ "$MIRROR" = 1 ]; then
  find "$WORKDIR" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
  note "--mirror: files that are not in the archive were removed"
else
  extra="$(cd "$WORKDIR" && git ls-files | while IFS= read -r f; do [ -e "$SRC/$f" ] || printf '%s\n' "$f"; done || true)"
  if [ -n "$extra" ]; then
    warn "the repo has $(printf '%s\n' "$extra" | wc -l | tr -d ' ') file(s) that are not in the archive; leaving them as they are (use --mirror to delete):"
    printf '%s\n' "$extra" | sed -n '1,8p' | sed 's/^/      /' >&2
  fi
fi
cp -a "$SRC"/. "$WORKDIR"/
git add -A
if git diff --cached --quiet; then
  ok "nothing new to commit: the repo already has exactly this version"
  COMMITTED=0
else
  git diff --cached --stat | tail -1 | sed 's/^/  /'
  COMMITTED=1
fi

# ---------------------------------------------------------------------------------------------------- confirm
VERSION="$(sed -nE 's/^version *= *"([^"]+)".*/\1/p' pyproject.toml | head -1)"
VERSION="${VERSION:-0.1.3}"
if [ -z "$MESSAGE" ]; then
  MESSAGE="Mimic-5 v${VERSION}: permanent voice retention, multi-tier phonetic fallback, adaptive splicing & instant Echo"
fi

echo
printf '  %sRepo%s     %s  (%s)\n' "$B" "$R" "$REPO" "$URL"
printf '  %sBranch%s   %s\n' "$B" "$R" "$BRANCH"
printf '  %sCommit%s   %s\n' "$B" "$R" "$([ "$COMMITTED" = 1 ] && echo yes || echo 'no (nothing changed)')"
[ -n "$TAG" ] && printf '  %sTag%s      %s  (starts the Linux + Windows release build)\n' "$B" "$R" "$TAG"
[ "$DRY_RUN" = 1 ] && printf '  %sDRY RUN%s  nothing will be pushed\n' "$YEL" "$R"
echo
if [ "$ASSUME_YES" = 0 ] && [ "$DRY_RUN" = 0 ] && [ -t 0 ]; then
  read -r -p "Push now? [Y/n] " reply
  case "${reply:-y}" in [Yy]*) ;; *) echo "Cancelled. Nothing was pushed. (Your local copy is in $WORKDIR)"; exit 0 ;; esac
fi

# ---------------------------------------------------------------------------------------------------- commit + push
if [ "$COMMITTED" = 1 ]; then
  git commit --quiet -m "$MESSAGE"
  ok "committed $(git rev-parse --short HEAD)"
fi

DO_TAG=0
if [ -n "$TAG" ]; then
  if git rev-parse --verify --quiet "refs/tags/$TAG" >/dev/null || git ls-remote --exit-code --tags origin "refs/tags/$TAG" >/dev/null 2>&1; then
    warn "tag $TAG already exists: leaving it alone"
  else
    git tag -a "$TAG" -m "Mimic-5 ${TAG}"
    DO_TAG=1
    ok "tagged $TAG"
  fi
fi

if [ "$DRY_RUN" = 1 ]; then
  step "Dry run finished: nothing was pushed"
  note "Your local copy is in $WORKDIR; inspect it with: git -C $WORKDIR show --stat"
  exit 0
fi

step "Pushing to ${REPO}"
if ! git push --quiet -u origin "$BRANCH" 2>"$TMP/push.err"; then
  cat "$TMP/push.err" >&2
  if grep -qiE 'non-fast-forward|fetch first|rejected' "$TMP/push.err"; then
    die "GitHub has newer commits than this clone. Run this script again (it re-syncs first); it never force-pushes."
  fi
  die "push failed. If it was a permissions problem, run: gh auth login   (or: gh auth setup-git)"
fi
ok "pushed $BRANCH"
if [ "$DO_TAG" = 1 ]; then
  git push --quiet origin "refs/tags/$TAG" || die "pushed the code, but the tag push failed"
  ok "pushed tag $TAG"
fi

if [ "$SET_META" = 1 ] && [ "$HAVE_GH" = 1 ] && [ -z "$REMOTE_URL" ]; then
  step "Setting the repo description and topics"
  args=(repo edit "$REPO" --description "$DESCRIPTION")
  for t in "${TOPICS[@]}"; do args+=(--add-topic "$t"); done
  if gh "${args[@]}" >/dev/null 2>"$TMP/meta.err"; then ok "description + ${#TOPICS[@]} topics set"
  else warn "couldn't edit the repo settings ($(head -1 "$TMP/meta.err")). The code is pushed; set the description by hand if you like."; fi
fi

echo
printf '%s✓ Done.%s\n' "$GRN$B" "$R"
if [ -z "$REMOTE_URL" ]; then
  echo "  Repo      https://github.com/${REPO}"
  echo "  Actions   https://github.com/${REPO}/actions   (CI starts by itself; give it a few minutes)"
  [ "$DO_TAG" = 1 ] && echo "  Releases  https://github.com/${REPO}/releases   (appear when the Release workflow finishes)"
fi
