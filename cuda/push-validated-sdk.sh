#!/bin/bash
set -euo pipefail

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

[[ $# == 2 || $# == 3 ]] ||
  fail "Usage: $0 <validated-commit> <active-sdk-directory> [documentation-commit]"
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse --verify --end-of-options "$1^{commit}")
snapshot=$(git -C "$repo" rev-parse --verify --end-of-options "${3:-$commit}^{commit}")
if [[ $snapshot != "$commit" ]]; then
  git -C "$repo" merge-base --is-ancestor "$commit" "$snapshot" &&
    git -C "$repo" diff --quiet "$commit" "$snapshot" -- . \
      ':!cuda/HACKINTOSH-CUDE.md' ':!cuda/README.md' ':!cuda/COMPATIBILITY.md' \
      ':!cuda/GPU-PORTING.md' ':!cuda/GPU-EVIDENCE.md' ':!cuda/INFERENCE-COMPATIBILITY.md' \
      ':!cuda/experiments/README.md' ':!cuda/experiments/TRAINING.md' \
      ':!cuda/github-issues/' ':!cuda/inference/' ':!cuda/push-validated-sdk.sh' ||
    fail 'Use the exact validated commit when CUDA build inputs change.'
fi
(
  cd "$2"
  [[ -f VERSION && -f SHA256SUMS ]] || fail 'SDK identity or checksum manifest is missing.'
  grep -qxF "source_commit=$commit" VERSION || fail 'Active SDK source commit does not match the validated commit.'
  grep -qxF 'sdk_inputs=clean' VERSION || fail 'Publishing requires a clean SDK build.'
  shasum -a 256 -c SHA256SUMS >/dev/null
)

remote=hackintosh-cude
url=https://github.com/GeekAudio/Hackintosh-cuda.git
[[ $(git -C "$repo" remote get-url --all "$remote") == "$url" &&
   $(git -C "$repo" remote get-url --push --all "$remote") == "$url" ]] ||
  fail 'The hackintosh-cude remote must point to GeekAudio/Hackintosh-cuda.'
branch=refs/heads/main
remote_ref=$(git -C "$repo" ls-remote --exit-code "$remote" "$branch")
parent=${remote_ref%%$'\t'*}
if ! git -C "$repo" cat-file -e "$parent^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --no-tags "$remote" "$branch"
fi
previous=$(git -C "$repo" show -s --format='%(trailers:key=CUDA-Source-Commit,valueonly)' "$parent")
if [[ -n $previous ]]; then
  git -C "$repo" merge-base --is-ancestor "$previous" "$commit" ||
    fail 'The validated source must include the previous published source.'
fi

# Use the committed snapshot and a separate index, independent of the active worktree.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/hackintosh-cude-export.XXXXXXXX")
trap 'rm -f "$scratch/index"; rmdir "$scratch"' EXIT
index_git() { GIT_INDEX_FILE="$scratch/index" git -C "$repo" "$@"; }
index_git read-tree --empty
git -C "$repo" ls-tree -r "$snapshot" -- cuda/ LICENSE NOTICE .gitignore .gitattributes \
  dlss/elfhost.c dlss/elfhost.h dlss/lnxlibc.c dlss/lnxlibc.h dlss/zstd/ licenses/nvk-rust-crates.txt |
  index_git update-index --index-info
readme=$(git -C "$repo" rev-parse --verify "$snapshot:cuda/HACKINTOSH-CUDE.md")
index_git update-index --force-remove -- cuda/HACKINTOSH-CUDE.md
index_git update-index --add --cacheinfo 100644 "$readme" README.md
git -C "$repo" ls-tree -r "$snapshot" -- cuda/github-issues/ |
  sed $'s|\tcuda/github-issues/|\t.github/ISSUE_TEMPLATE/|' |
  index_git update-index --index-info
tree=$(index_git write-tree)

if [[ $tree == "$(git -C "$repo" rev-parse "$parent^{tree}")" && $previous == "$commit" ]]; then
  publication=$parent
else
  subject=$(git -C "$repo" show -s --format=%s "$snapshot")
  body=$(git -C "$repo" show -s --format=%b "$snapshot")
  publication=$(
    {
      printf '%s\n\n' "$subject"
      if [[ -n $body ]]; then
        printf '%s\n\n' "$body"
      else
        printf 'Publish the source and verification fixtures for this validated SDK snapshot.\n\n'
      fi
      if [[ -n $previous && $previous != "$snapshot" ]]; then
        printf 'Source changes\n\n'
        git -C "$repo" log --first-parent --reverse --format='- %s' "$previous..$snapshot"
        printf '\n'
      fi
      printf 'CUDA-Source-Commit: %s\n' "$commit"
    } | git -C "$repo" commit-tree "$tree" -p "$parent"
  )
fi
git -C "$repo" -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
  push "$remote" "$publication:$branch"
published=$(git -C "$repo" ls-remote --exit-code "$remote" "$branch")
[[ $published == "$publication"$'\t'"$branch" ]] || fail 'GitHub main does not match the SDK source export.'
printf 'Published validated SDK source %s as %s\n' "$commit" "$publication"
