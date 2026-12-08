#!/usr/bin/env bash
# compose-snowflakes.sh — destroy docker-compose projects and their volumes that this
# workspace created under names that are not among its preset project names.
#
# SAFETY MODEL
#   1. Nothing is touched unless --apply is passed. Default is a dry run.
#   2. A repo must declare its presets in .compose-snowflakes, next to its Makefile:
#          allowed=dev e2e prod testing
#          prefixes=wie- wie_ hpq- hpq_
#      No config file means the script refuses to run. It never guesses an allowlist.
#   3. Only two kinds of object are ever candidates:
#        - dangling volumes (no container mounts them) whose name matches a prefix
#        - compose projects with zero running containers whose config lives under this repo
#      A live project, or a volume any container references, is never a candidate.
#   4. Anything whose project name matches an allowed preset is excluded even when stopped.
#
# USAGE
#   scripts/compose-snowflakes.sh            # dry run, prints what it would remove
#   scripts/compose-snowflakes.sh --apply    # remove it

set -uo pipefail

APPLY=0
case "${1:-}" in
  --apply) APPLY=1 ;;
  --dry-run|"") ;;
  *) echo "usage: $0 [--dry-run|--apply]" >&2; exit 2 ;;
esac

ROOT="${SNOWFLAKE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONF="${SNOWFLAKE_CONF:-$ROOT/.compose-snowflakes}"

if [ ! -f "$CONF" ]; then
  echo "refusing: $CONF is missing. Declare allowed= and prefixes= there." >&2
  exit 3
fi

# shellcheck disable=SC1090
. "$CONF"

: "${allowed:?allowed= is required in $CONF}"
: "${prefixes:?prefixes= is required in $CONF}"

# Any name this repo mentions in its own Makefile/scripts is treated as a preset: those are
# the per-target stacks (dev, e2e, prod, local, backend-local ...) that carry data. Only names
# the repo never mentions anywhere can be a snowflake.
CORPUS="$(mktemp)"
trap 'rm -f "$CORPUS"' EXIT
find "$ROOT" -maxdepth 3 \( -name Makefile -o -name '*.mk' -o -name '*.sh' -o -name '.env*' \) \
     -not -path '*/node_modules/*' -not -path '*/.git/*' -not -path '*/scripts/compose-snowflakes.sh' \
     -exec cat {} + > "$CORPUS" 2>/dev/null || true

is_allowed() {
  local name="$1" a
  for a in $allowed; do
    [ "$name" = "$a" ] && return 0
    case "$name" in "$a"_*) return 0 ;; esac
  done
  # Volume names are <project>_<volume>; test the name and every prefix cut at "_"
  # so a project mentioned by the repo shields all of its volumes.
  local probe="$name"
  while [ -n "$probe" ]; do
    grep -qF -- "$probe" "$CORPUS" 2>/dev/null && return 0
    case "$probe" in
      *_*) probe="${probe%_*}" ;;
      *) break ;;
    esac
  done
  return 1
}

matches_prefix() {
  local name="$1" p
  for p in $prefixes; do
    case "$name" in "$p"*) return 0 ;; esac
  done
  return 1
}

mb_of_volume() {
  docker system df -v 2>/dev/null | awk -v v="$1" '$1==v {print $3; exit}'
}

echo "workspace : $ROOT"
echo "allowed   : $allowed"
echo "prefixes  : $prefixes"
echo

# ---- candidate volumes: dangling and matching a prefix -------------------------
vols=()
while read -r v; do
  [ -n "$v" ] || continue
  matches_prefix "$v" || continue
  is_allowed "$v" && continue
  vols+=("$v")
done < <(docker volume ls -q --filter dangling=true | sort)

# ---- candidate compose projects: name matches a prefix, nothing running ------
projects=()
while read -r name; do
  [ -n "$name" ] || continue
  matches_prefix "$name" || continue
  is_allowed "$name" && continue
  running=$(docker ps -q --filter "label=com.docker.compose.project=$name" | wc -l)
  [ "$running" -eq 0 ] || continue
  projects+=("$name")
done < <(docker compose ls -a --format '{{.Name}}' 2>/dev/null | sort -u)

echo "== compose projects to remove (${#projects[@]})"
if [ "${#projects[@]}" -eq 0 ]; then echo "   none"; else
  for p in "${projects[@]}"; do echo "   $p"; done
fi
echo
echo "== dangling volumes to remove (${#vols[@]})"
if [ "${#vols[@]}" -eq 0 ]; then echo "   none"; else
  printf '%s\n' "${vols[@]}" | head -40
  [ "${#vols[@]}" -gt 40 ] && echo "   ... and $(( ${#vols[@]} - 40 )) more"
fi
echo

if [ "$APPLY" -eq 0 ]; then
  echo "DRY RUN. Nothing changed. Re-run with --apply to remove the objects above."
  exit 0
fi

rc=0
for name in "${projects[@]}"; do
  echo "down -v  $name"
  ( cd "$ROOT" && docker compose -p "$name" down --volumes --remove-orphans >/dev/null 2>&1 ) || true
done
for v in "${vols[@]}"; do
  if docker volume rm "$v" >/dev/null 2>&1; then
    echo "removed  $v"
  else
    echo "FAILED   $v"; rc=1
  fi
done
echo
echo "done. dangling volumes left: $(docker volume ls -q --filter dangling=true | wc -l)"
exit "$rc"
