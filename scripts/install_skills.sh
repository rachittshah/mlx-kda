#!/usr/bin/env bash
# Install the mlx-kda agent skills into Claude Code and Codex/Antigravity skill folders.
#
# Usage:
#   scripts/install_skills.sh                 # symlink both skills into ~/.claude/skills and ~/.agents/skills
#   scripts/install_skills.sh --copy          # copy instead of symlink (for a repo you plan to delete)
#   scripts/install_skills.sh --target claude # only ~/.claude/skills (also: agents, all)
#   scripts/install_skills.sh --check         # report install state, change nothing, exit 1 if anything is missing
#   scripts/install_skills.sh --dry-run       # print what would happen, change nothing
#   scripts/install_skills.sh --uninstall     # remove the links or copies this script created
#
# Environment overrides:
#   MLX_KDA_SKILL_DIRS  colon-separated list of destination folders (replaces --target)

set -euo pipefail

SKILLS=(metal-profile-skill mlx-kernel-wiki)
SCRIPT_PATH="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_PATH" && -f "$SCRIPT_PATH" ]]; then
  REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
else
  REPO_ROOT=""
fi

if [[ -z "$REPO_ROOT" || ! -d "$REPO_ROOT/skills/metal-profile-skill" ]]; then
  CACHE_REPO="${XDG_DATA_HOME:-$HOME/.local/share}/mlx-kda"
  if [[ -d "$CACHE_REPO/.git" ]]; then
    git -C "$CACHE_REPO" pull --ff-only --quiet
  else
    mkdir -p "$(dirname "$CACHE_REPO")"
    git clone --depth 1 --quiet https://github.com/rachittshah/mlx-kda.git "$CACHE_REPO"
  fi
  REPO_ROOT="$CACHE_REPO"
fi
SRC_ROOT="$REPO_ROOT/skills"

mode="install"
method="link"
target="all"
dry_run=0

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) mode="check" ;;
    --uninstall) mode="uninstall" ;;
    --dry-run|-n) dry_run=1 ;;
    --copy) method="copy" ;;
    --link) method="link" ;;
    --target)
      if [[ $# -lt 2 ]]; then
        echo "missing value for --target (use claude, agents or all)" >&2
        exit 2
      fi
      shift
      target="$1"
      ;;
    --target=*) target="${1#--target=}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ -n "${MLX_KDA_SKILL_DIRS:-}" ]]; then
  IFS=':' read -r -a DEST_DIRS <<< "$MLX_KDA_SKILL_DIRS"
else
  case "$target" in
    claude) DEST_DIRS=("$HOME/.claude/skills") ;;
    agents) DEST_DIRS=("$HOME/.agents/skills") ;;
    all) DEST_DIRS=("$HOME/.claude/skills" "$HOME/.agents/skills") ;;
    *) echo "unknown --target '$target' (use claude, agents or all)" >&2; exit 2 ;;
  esac
fi

run() {
  if [[ $dry_run -eq 1 ]]; then
    echo "  [dry-run] $*"
  else
    "$@"
  fi
}

# A destination counts as ours if it is a symlink into this repo, or a copy carrying our marker file.
MARKER=".mlx-kda-installed"

is_ours() {
  local dest="$1" skill="$2"
  if [[ -L "$dest" ]]; then
    [[ "$(readlink "$dest")" == "$SRC_ROOT/$skill" ]]
  else
    [[ -f "$dest/$MARKER" ]]
  fi
}

for skill in "${SKILLS[@]}"; do
  if [[ ! -f "$SRC_ROOT/$skill/SKILL.md" ]]; then
    echo "missing source skill: skills/$skill/SKILL.md" >&2
    exit 1
  fi
done

missing=0

for dir in "${DEST_DIRS[@]}"; do
  echo "$dir"
  for skill in "${SKILLS[@]}"; do
    src="$SRC_ROOT/$skill"
    dest="$dir/$skill"
    case "$mode" in
      check)
        if [[ -L "$dest" && "$(readlink "$dest")" == "$src" ]]; then
          echo "  ok       $skill (symlink to this repo)"
        elif [[ -L "$dest" ]]; then
          echo "  other    $skill (symlink to $(readlink "$dest"))"
          missing=1
        elif [[ -f "$dest/SKILL.md" && -f "$dest/$MARKER" ]]; then
          if diff -rq -x "$MARKER" "$src" "$dest" > /dev/null 2>&1; then
            echo "  ok       $skill (copy, up to date)"
          else
            echo "  stale    $skill (copy differs from repo, rerun with --copy)"
            missing=1
          fi
        elif [[ -e "$dest" ]]; then
          echo "  foreign  $skill (exists, not installed by this script)"
          missing=1
        else
          echo "  missing  $skill"
          missing=1
        fi
        ;;
      install)
        if [[ -e "$dest" || -L "$dest" ]]; then
          if is_ours "$dest" "$skill"; then
            run rm -rf "$dest"
          else
            echo "  skip     $skill (exists and was not installed by this script; remove it by hand)"
            missing=1
            continue
          fi
        fi
        run mkdir -p "$dir"
        if [[ "$method" == "link" ]]; then
          run ln -s "$src" "$dest"
          echo "  linked   $skill -> skills/$skill"
        else
          run cp -R "$src" "$dest"
          run touch "$dest/$MARKER"
          echo "  copied   $skill"
        fi
        ;;
      uninstall)
        if [[ -e "$dest" || -L "$dest" ]]; then
          if is_ours "$dest" "$skill"; then
            run rm -rf "$dest"
            echo "  removed  $skill"
          else
            echo "  skip     $skill (not installed by this script)"
          fi
        else
          echo "  absent   $skill"
        fi
        ;;
    esac
  done
done

if [[ "$mode" == "check" && $missing -ne 0 ]]; then
  exit 1
fi
if [[ "$mode" == "install" && $missing -ne 0 ]]; then
  exit 1
fi
exit 0
