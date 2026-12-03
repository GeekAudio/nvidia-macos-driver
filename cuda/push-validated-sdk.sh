#!/bin/bash
set -euo pipefail

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

[[ $# == 2 ]] || fail "Usage: $0 <validated-commit> <active-sdk-directory>"
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse --verify --end-of-options "$1^{commit}")
(
  cd "$2"
  [[ -f VERSION && -f SHA256SUMS ]] || fail 'SDK identity or checksum manifest is missing.'
  grep -qxF "source_commit=$commit" VERSION || fail 'Active SDK source commit does not match the validated commit.'
  grep -qxF 'sdk_inputs=clean' VERSION || fail 'Publishing requires a clean SDK build.'
  shasum -a 256 -c SHA256SUMS >/dev/null
)

remote=hackintosh-cude
url=https://github.com/GeekAudio/Hackintosh-cude.git
[[ $(git -C "$repo" remote get-url --all "$remote") == "$url" &&
   $(git -C "$repo" remote get-url --push --all "$remote") == "$url" ]] ||
  fail 'The hackintosh-cude remote must point to GeekAudio/Hackintosh-cude.'
branch=refs/heads/main
git -C "$repo" -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
  push "$remote" "$commit:$branch"
published=$(git -C "$repo" ls-remote --exit-code "$remote" "$branch")
[[ $published == "$commit"$'\t'"$branch" ]] || fail 'GitHub main does not match the validated commit.'
printf 'Published validated SDK source %s\n' "$commit"
