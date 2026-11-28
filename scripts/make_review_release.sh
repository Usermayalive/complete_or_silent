#!/bin/bash
# Build the anonymised code + benchmark archive for ACL Rolling Review (D9).
#
#   scripts/make_review_release.sh [OUT_DIR] [--keep-package-name] [--test]
#
# What it does, in order:
#   1. Copies only what a reviewer needs into OUT_DIR/cos-review/: src/, scripts/, tests/,
#      app/, examples/ (the tests read them), eval/*.jsonl and eval/traps2/ (small question
#      sets and the trap clause templates), the git-tracked eval/long/*.jsonl questions,
#      docs/TRAPS_DATA_CARD.md, pyproject.toml, and docs/REVIEW_README.md as README.md.
#      Never copied: data/, models/, eval/runs/, .git, paper/, paper_cs/, the other docs
#      (B.Tech report and slide material, plans, readings), memory files, .env and keys,
#      and this script itself (it holds the very names it removes).
#   2. Renames the package gnn_pruner -> cos_qa, because the old public repository is
#      named after it. --keep-package-name skips this.
#   3. Scrubs author names, the supervisor's name, the institute, emails, GitHub user
#      names and local paths from every copied text file, and counts what it replaced.
#   4. Checks the whole copy again (text, binary bytes, Word metadata, file names) and
#      FAILS LOUDLY if any identifying string or key-like string is left.
#   5. Writes MANIFEST.txt (every file with size and sha256, plus the scrub report),
#      prints it, and zips the folder (zip -X: no owner names or uids, unlike tar).
#   6. With --test: runs the offline test suite on a throw-away copy of the release.
#      Set PYTHON to the interpreter command to use (default: python3).
#
# OUT_DIR defaults to this session's scratch folder. It must be outside the repository so
# the archive can never be committed by accident. Nothing in the repository is changed.
#
# Student ids: no id format is known to us, so the check uses STUDENT_ID_RE (a Perl
# regex; default: a 9-digit number starting 112, and "roll no" / "enrolment no" / "MIS").
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_OUT="/private/tmp/claude-502/-Users-manasvyas-Desktop-GNN-PRUNER/958d6dfb-fb7c-45b2-a6f4-d7488edc7949/scratchpad/release"
NAME="cos-review"
OUT=""
RENAME="cos_qa"
RUN_TESTS=0

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
die() { echo "ERROR: $*" >&2; exit 1; }

for arg in "$@"; do
  case "$arg" in
    --keep-package-name) RENAME="" ;;
    --test) RUN_TESTS=1 ;;
    -h|--help) usage 0 ;;
    -*) echo "unknown option: $arg" >&2; usage 2 ;;
    *) [ -z "$OUT" ] || die "only one OUT_DIR may be given"; OUT="$arg" ;;
  esac
done
OUT="${OUT:-$DEFAULT_OUT}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
# Refuse a folder inside the repository before creating anything (the archive must never be
# committed by accident). Compare against the nearest existing parent, symlinks resolved.
probe="$OUT"; while [ ! -d "$probe" ]; do probe="$(dirname "$probe")"; done
case "$(cd "$probe" && pwd -P)/" in
  "$(cd "$REPO" && pwd -P)/"*) die "OUT_DIR $OUT is inside the repository; choose a folder outside it" ;;
esac
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd -P)"

STAGE="$OUT/$NAME"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/cos-review-tools.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
rm -rf "$STAGE" "$OUT/$NAME.zip" "$OUT/$NAME.testcopy"
mkdir -p "$STAGE"

# ------------------------------------------------------------------ 1. copy
EXCLUDES=(--exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' --exclude '.pytest_cache'
          --exclude '.env' --exclude '.env.*' --exclude '*.key' --exclude '*.pem'
          --exclude 'make_review_release.sh')

copy() {   # copy REPO/<path> to STAGE/<path>, file or directory
  local rel="$1"
  [ -e "$REPO/$rel" ] || die "missing in the repository: $rel"
  mkdir -p "$STAGE/$(dirname "$rel")"
  rsync -a "${EXCLUDES[@]}" "$REPO/$rel" "$STAGE/$(dirname "$rel")/"
}

for rel in src scripts tests app examples eval/traps2 docs/TRAPS_DATA_CARD.md pyproject.toml; do
  copy "$rel"
done
[ -e "$REPO/.streamlit/config.toml" ] && copy .streamlit/config.toml   # binds the app to 127.0.0.1
for f in "$REPO"/eval/*.jsonl "$REPO"/eval/*.py; do copy "eval/$(basename "$f")"; done
# Questions of the long benchmark: only the versions in git (the paper's), not work in progress.
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  while IFS= read -r f; do copy "$f"; done < <(git -C "$REPO" ls-files 'eval/long/*.jsonl')
else
  echo "WARNING: not a git checkout; eval/long/*.jsonl not copied (the build recreates them)" >&2
fi
[ -f "$REPO/docs/REVIEW_README.md" ] || die "docs/REVIEW_README.md is missing"
cp "$REPO/docs/REVIEW_README.md" "$STAGE/README.md"

# Nothing from the excluded places may be in the copy, whatever the copy rules above say.
for bad in data models eval/runs .git paper paper_cs docs/PRESENTATION_CONTENT.md; do
  [ ! -e "$STAGE/$bad" ] || die "excluded path present in the release: $bad"
done
found="$(find "$STAGE" \( -name '.env*' -o -name '*.key' -o -name '*.pem' -o -name 'id_rsa*' \
          -o -iname '*memory*' -o -iname '*.pptx' -o -iname '*report*.pdf' -o -iname '*report*.docx' \) -print)"
[ -z "$found" ] || die "files that must not be released are present:
$found"

# ------------------------------------------------------------------ 2.-3. rename and scrub
cat > "$WORK/scrub.pl" <<'PERL'
# Apply the anonymisation rules to every file named on the command line (text files only).
# Prints one line per rule: <replacements> <files> <rule>, then "FILE <path>: <rules>".
use strict; use warnings;
my $rename = shift @ARGV;
my @rules = (
  ['local path: scratch folder', qr{/private/tmp/claude-\d+[^\s"'`)\]]*}, '/tmp/scratch'],
  ['local path: repository',     qr{/Users/[A-Za-z0-9._-]+/Desktop/GNN[ _-]PRUNER}, '<repo>'],
  ['local path: home folder',    qr{/Users/[A-Za-z0-9._-]+}, '/home/user'],
  ['local path: dashed form',    qr{-Users-[A-Za-z0-9._]+-}, '-home-user-'],
  ['GitHub URL of the authors',  qr{(?:https?://)?github\.com/Usermayalive(?:/[A-Za-z0-9._-]+)?}i, '<anonymised repository>'],
  ['GitHub user name',           qr{\bUsermayalive(?:/[A-Za-z0-9._-]+)?}i, 'anonymous'],
  ['email address',              qr{\b[A-Za-z0-9._%+-]+@(?!example\.(?:org|com)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b}, 'anonymous@example.org'],
  ['supervisor name',            qr{(?:Dr\.?\s+)?(?:Sumit\s+Kumar\s+Gupta|S\.\s*K\.\s*Gupta)|Dr\.?\s+Gupta}i, 'Anonymous Supervisor'],
  ['author full name',           qr{Manas\s+Vyas|Jaskaran\s+Singh|Aniket\s+Kadam|Khadija\s+Reem}i, 'Anonymous Author'],
  ['author single name',         qr{\b(?:manasvyas|Manas|Vyas|Jaskaran|Aniket|Kadam|Khadija|Reem|Sumit|Singhania)\b}i, 'Anonymous'],
  ['institute name',             qr{Indian\s+Institute\s+of\s+Information\s+Technology(?:,?\s*Pune)?|\bIIIT[\s-]*Pune\b|\bIIITP?\b}i, 'Anonymous Institute'],
  ['institute domain',           qr{\biiitp\.ac\.in\b}i, 'example.org'],
  ['institute city',             qr{\bPune\b}i, 'Anonymous City'],
  ['doc named like the repository', qr{docs/COMPLETE_OR_SILENT\.md}, 'the paper, Method section'],
  ['repository name',            qr{\bcomplete_or_silent\b}, 'anonymous_repo'],
);
if ($rename ne '') {
  push @rules, ['package name gnn_pruner', qr{(?<![A-Za-z0-9])gnn[_-]pruner(?![A-Za-z0-9])}i, $rename];
  push @rules, ['old repository name',     qr{\bGNN PRUNER\b}, $rename];
}
my (%count, %files);
for my $f (@ARGV) {
  open(my $in, '<:raw', $f) or die "$f: $!"; local $/; my $c = <$in>; close $in;
  my $orig = $c; my @hit;
  for my $r (@rules) {
    my ($label, $re, $rep) = @$r;
    my $n = ($c =~ s/$re/$rep/g) || 0;
    if ($n) { $count{$label} += $n; $files{$label}++; push @hit, "$label x$n"; }
  }
  next if $c eq $orig;
  open(my $out, '>:raw', $f) or die "$f: $!"; print $out $c; close $out;
  print "FILE $f: ", join('; ', @hit), "\n";
}
printf "%6d %4d  %s\n", $count{$_->[0]} || 0, $files{$_->[0]} || 0, $_->[0] for @rules;
PERL

cat > "$WORK/check.pl" <<'PERL'
# Scan every file (bytes, so binaries too; Office files through their metadata) for strings
# that identify the authors or look like credentials. Prints "FAIL ..." / "WARN ..." lines.
use strict; use warnings;
my $student = $ENV{STUDENT_ID_RE} || '\b112\d{6}\b|\b(?:roll|enrol?l?ment|MIS)\s*(?:no\.?|number|#)\s*[:.]?\s*[A-Z0-9]{5,}';
my @fail = (
  ['author or supervisor name', qr{\b(?:manas|manasvyas|vyas|jaskaran|aniket|kadam|khadija|reem|sumit|singhania)\b|S\.\s*K\.\s*Gupta|Dr\.?\s+Gupta}i],
  ['institute',                 qr{\bIIIT|Indian\s+Institute\s+of\s+Information|\bPune\b|iiitp}i],
  ['GitHub user',               qr{usermayalive}i],
  ['local path',                qr{/Users/|/private/tmp|claude-502|-Users-}],
  ['email address',             qr{\b[A-Za-z0-9._%+-]+@(?!example\.(?:org|com)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b}],
  ['old package / repo name',   qr{gnn[_ -]pruner|complete_or_silent}i],
  ['B.Tech report',             qr{B\.\s?Tech|\bBTech\b}i],
  ['student id',                qr{$student}i],
  ['API key',                   qr{AIza[0-9A-Za-z_-]{30,}|sk-ant-[A-Za-z0-9_-]{10,}|\bsk-[A-Za-z0-9]{32,}|ghp_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY}],
);
my $keep_pkg = shift @ARGV;   # "1" when --keep-package-name: the package name is then allowed
my $stage = shift @ARGV;      # file names are checked relative to the release folder
@fail = grep { $_->[0] ne 'old package / repo name' || !$keep_pkg } @fail;
my @warn = (
  ['surname alone (common name; check by eye)', qr{\b(?:Gupta|Singh)\b}],
  ['GitHub URL (third party? check by eye)',     qr{github\.com/[A-Za-z0-9._-]+}i],
);
my $fails = 0;
for my $f (@ARGV) {
  my $c;
  if ($f =~ /\.(docx|xlsx|pptx|odt)$/i) {   # zip containers: read the metadata parts
    open(my $p, '-|', 'unzip', '-p', $f, 'docProps/core.xml', 'docProps/app.xml') or die $!;
    local $/; $c = <$p> // ''; close $p;
  } else {
    open(my $in, '<:raw', $f) or die "$f: $!"; local $/; $c = <$in> // ''; close $in;
  }
  (my $rel = $f) =~ s{^\Q$stage\E/?}{};
  for my $text ([$rel, 'file name'], [$c, 'content']) {
    for my $r (@fail) {
      # First hit only, and no /g: a /g match would leave pos() set and hide earlier hits
      # of the next rule in the same text.
      if ($text->[0] =~ /($r->[1])/) {
        my $hit = $1;   # keep it: the substitution below resets $1
        my $at = substr($text->[0], ($-[0] > 40 ? $-[0] - 40 : 0), 100); $at =~ s/\s+/ /g;
        print "FAIL $r->[0] in $text->[1] of $rel: '$hit' ... $at\n"; $fails++;
      }
    }
  }
  for my $r (@warn) {
    my %seen; $seen{$1}++ while $c =~ /($r->[1])/g;
    print "WARN $r->[0] in $rel: ", join(', ', sort keys %seen), "\n" if %seen;
  }
}
print "CHECK: $fails identifying or secret string(s) left\n";
exit($fails ? 1 : 0);
PERL

TEXT_FILES=()
BIN_FILES=()
while IFS= read -r -d '' f; do
  # Known binary formats first: Perl's -T calls a mostly-ASCII PDF "text", and editing a
  # PDF's bytes would break its offsets. Binaries are checked, never edited.
  case "$f" in
    *.pdf|*.docx|*.xlsx|*.pptx|*.odt|*.zip|*.gz|*.png|*.jpg|*.jpeg|*.gif|*.npy|*.npz|*.pt|*.pkl|*.parquet)
      BIN_FILES+=("$f") ;;
    *) if perl -e 'exit(-T $ARGV[0] ? 0 : 1)' "$f"; then TEXT_FILES+=("$f"); else BIN_FILES+=("$f"); fi ;;
  esac
done < <(find "$STAGE" -type f -print0)

echo "== scrub (replacements, files, rule)"
perl "$WORK/scrub.pl" "$RENAME" "${TEXT_FILES[@]}" > "$WORK/scrub.log"
grep -v '^FILE ' "$WORK/scrub.log"
echo "== files changed by the scrub"
grep '^FILE ' "$WORK/scrub.log" | sed "s#FILE $STAGE/#  #" || echo "  (none)"

# Anonymisation must never change benchmark text: a hit there means a rule is too broad
# (or a real contract mentions one of the names), and a human has to decide.
if grep -E "^FILE $STAGE/(eval|examples)/" "$WORK/scrub.log" \
   | sed -E 's/(package name gnn_pruner|old repository name) x[0-9]+(; )?//g; s/: *$//' | grep -q ': '; then
  die "the scrub changed benchmark or example files (see the list above); check the rules by hand"
fi

if [ -n "$RENAME" ] && [ -d "$STAGE/src/gnn_pruner" ]; then
  mv "$STAGE/src/gnn_pruner" "$STAGE/src/$RENAME"
  echo "== package renamed: src/gnn_pruner -> src/$RENAME"
fi

# ------------------------------------------------------------------ 4. check
echo "== check (binary files are scanned as bytes and are never edited: ${#BIN_FILES[@]} of them)"
ALL_FILES=()
while IFS= read -r -d '' f; do ALL_FILES+=("$f"); done < <(find "$STAGE" -print0)
KEEP_PKG=$([ -z "$RENAME" ] && echo 1 || echo 0)
if ! perl "$WORK/check.pl" "$KEEP_PKG" "$STAGE" "${ALL_FILES[@]}" | sed "s#$STAGE/##g" | tee "$WORK/check.log"; then :; fi
if grep -q '^FAIL ' "$WORK/check.log"; then
  echo "ERROR: identifying strings remain in $STAGE (see FAIL lines above); no archive was written." >&2
  exit 1
fi

# ------------------------------------------------------------------ 5. manifest and archive
MANIFEST="$STAGE/MANIFEST.txt"
{
  echo "Complete or Silent: anonymised release for review"
  echo "Built: $(date -u +%Y-%m-%dT%H:%MZ)   package: ${RENAME:-gnn_pruner}"
  echo
  echo "Files per top-level folder:"
  (cd "$STAGE" && find . -type f ! -name MANIFEST.txt | sed 's#^\./##' | awk -F/ '{print (NF>1?$1"/":$1)}' \
     | sort | uniq -c | sed 's/^/  /')
  echo
  echo "Anonymisation (replacements, files, rule):"
  grep -v '^FILE ' "$WORK/scrub.log" | sed 's/^/  /'
  echo
  echo "Left for a human to look at (warnings, not failures):"
  grep '^WARN ' "$WORK/check.log" | sed 's/^/  /' || echo "  (none)"
  echo
  echo "Every file (bytes, sha256):"
  (cd "$STAGE" && find . -type f ! -name MANIFEST.txt | sed 's#^\./##' | LC_ALL=C sort | while IFS= read -r f; do
     printf '  %9d  %s  %s\n' "$(wc -c < "$f" | tr -d ' ')" "$(shasum -a 256 "$f" | cut -c1-16)" "$f"; done)
} > "$MANIFEST"
cat "$MANIFEST"

(cd "$OUT" && zip -qrX "$NAME.zip" "$NAME")
echo
echo "Archive: $OUT/$NAME.zip  ($(wc -c < "$OUT/$NAME.zip" | tr -d ' ') bytes, sha256 $(shasum -a 256 "$OUT/$NAME.zip" | cut -d' ' -f1))"
echo "Folder:  $STAGE"

# ------------------------------------------------------------------ 6. optional offline tests
if [ "$RUN_TESTS" = 1 ]; then
  TESTCOPY="$OUT/$NAME.testcopy"
  rm -rf "$TESTCOPY"; cp -R "$STAGE" "$TESTCOPY"
  echo "== offline tests on a copy of the release (${PYTHON:-python3})"
  status=0
  (cd "$TESTCOPY" && PYTHONPATH=src HF_HUB_OFFLINE=1 ${PYTHON:-python3} -m pytest -q -p no:cacheprovider tests) || status=$?
  rm -rf "$TESTCOPY"
  exit "$status"
fi
