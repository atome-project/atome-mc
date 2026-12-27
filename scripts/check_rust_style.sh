#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Structural style checker for atome-mc Rust & TOML files (90-column layout,
# mirrored from atome-core banner-enforcement discipline):
#   - SPDX MIT header on line 1 (.rs and .toml)
#   - <= 90 columns on every .rs line (TOML description lines may be longer)
#   - exact 90-col canonical lowercase `<name> section` banners on .rs
#   - >= 1 section banner per .rs file, unique within each file
#   - symmetric 90-col `UNSAFE` banners paired with immediate `// SAFETY:`
#     comments, and zero `unsafe` blocks/items outside `UNSAFE` banners
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

awk_prog='
BEGIN {
    issues = 0
    banners = 0
    unsafe_banners = 0
    files = 0
    rs_files = 0
    toml_files = 0
}
FNR == 1 {
    if (files > 0) {
        if (in_unsafe) {
            printf "%s: unclosed UNSAFE banner at EOF\n", prev_file
            issues++
        }
        if (!prev_is_toml && file_sections == 0) {
            printf "%s: missing section banner\n", prev_file
            issues++
        }
    }
    prev_file = FILENAME
    files++
    is_toml = (FILENAME ~ /\.toml$/)
    prev_is_toml = is_toml
    if (is_toml) {
        toml_files++
    } else {
        rs_files++
    }
    in_unsafe = 0
    unsafe_has_safety = 0
    expect_safety = 0
    in_block_comment = 0
    file_sections = 0
    delete seen_sections

    expected_spdx = is_toml ? "# SPDX-License-Identifier: MIT" : "// SPDX-License-Identifier: MIT"
    line1 = $0
    sub(/\r$/, "", line1)
    if (line1 != expected_spdx) {
        printf "%s:1: missing or wrong SPDX header (expected `%s`)\n", FILENAME, expected_spdx
        issues++
    }
    next
}
{
    line = $0
    sub(/\r$/, "", line)

    if (is_toml) {
        next
    }

    if (length(line) > 90) {
        printf "%s:%d: line exceeds 90 columns (%d)\n", FILENAME, FNR, length(line)
        issues++
    }

    # Check 90-col Rust section / boundary banners
    if (line ~ /^\/\/ - .* - \/\/$/ || line ~ /^\/\/ -+ \/\/$/) {
        banners++
        if (length(line) != 90) {
            printf "%s:%d: banner length %d != 90\n", FILENAME, FNR, length(line)
            issues++
        }
        if (line ~ /^\/\/ - .* - \/\/$/) {
            file_sections++
            name = line
            sub(/^\/\/ - /, "", name)
            sub(/ +- \/\/$/, "", name)
            if (name !~ /^[a-z]([a-z0-9-]*[a-z0-9])?( [a-z0-9]([a-z0-9-]*[a-z0-9])?)* section$/ || name ~ /--/) {
                printf "%s:%d: non-canonical section banner `%s`\n", FILENAME, FNR, name
                issues++
            }
            if (seen_sections[name]++) {
                printf "%s:%d: duplicate section banner `%s`\n", FILENAME, FNR, name
                issues++
            }
        }
        next
    }

    # Check symmetric 90-col UNSAFE banners
    if (line ~ /^[[:space:]]*\/\/ -+ UNSAFE -+ \/\/$/) {
        banners++
        unsafe_banners++
        if (length(line) != 90) {
            printf "%s:%d: UNSAFE banner length %d != 90\n", FILENAME, FNR, length(line)
            issues++
        }
        tmp = line
        sub(/^[[:space:]]*\/\/ /, "", tmp)
        sub(/ \/\/$/, "", tmp)
        idx = index(tmp, " UNSAFE ")
        left_len = idx - 1
        right_len = length(tmp) - (idx + 7)
        if (left_len != right_len || left_len < 1) {
            printf "%s:%d: asymmetric UNSAFE banner (%d vs %d hyphens)\n", FILENAME, FNR, left_len, right_len
            issues++
        }
        if (!in_unsafe) {
            in_unsafe = 1
            unsafe_has_safety = 0
            expect_safety = 1
        } else {
            if (!unsafe_has_safety) {
                printf "%s:%d: UNSAFE block missing // SAFETY: comment\n", FILENAME, FNR
                issues++
            }
            in_unsafe = 0
            expect_safety = 0
        }
        next
    }

    if (expect_safety) {
        if (line ~ /^[[:space:]]*\/\/ SAFETY:/) {
            unsafe_has_safety = 1
            expect_safety = 0
        } else {
            printf "%s:%d: expected // SAFETY: immediately beneath opening UNSAFE banner\n", FILENAME, FNR
            issues++
            expect_safety = 0
        }
    }

    # Strip block comments, line comments, and double-quoted strings before scanning for unsafe
    code = line
    if (in_block_comment) {
        end_idx = index(code, "*/")
        if (end_idx == 0) {
            next
        }
        code = substr(code, end_idx + 2)
        in_block_comment = 0
    }
    while ((s_idx = index(code, "/*")) > 0) {
        rest = substr(code, s_idx + 2)
        e_idx = index(rest, "*/")
        if (e_idx == 0) {
            code = substr(code, 1, s_idx - 1)
            in_block_comment = 1
            break
        }
        code = substr(code, 1, s_idx - 1) substr(rest, e_idx + 2)
    }
    gsub(/"(\\.|[^"\\])*"/, "\"\"", code)
    sub(/\/\/.*$/, "", code)

    if (code ~ /(^|[^[:alnum:]_])unsafe[[:space:]]*(\{|fn([^[:alnum:]_]|$)|impl([^[:alnum:]_]|$)|trait([^[:alnum:]_]|$))/) {
        if (!in_unsafe) {
            printf "%s:%d: unsafe code outside UNSAFE banner\n", FILENAME, FNR
            issues++
        }
    }
}
END {
    if (files > 0) {
        if (in_unsafe) {
            printf "%s: unclosed UNSAFE banner at EOF\n", prev_file
            issues++
        }
        if (!prev_is_toml && file_sections == 0) {
            printf "%s: missing section banner\n", prev_file
            issues++
        }
    }
    printf "AUDITED %d files (%d .rs, %d .toml), %d banners (%d UNSAFE), %d issues\n", \
        files, rs_files, toml_files, banners, unsafe_banners, issues
    exit (issues > 0 ? 1 : 0)
}
'

file_list=()
while IFS= read -r f; do
    file_list+=("$f")
done < <(find . -path ./target -prune -o -path ./opgraph/target -prune -o -path ./.git -prune -o -type f \( -name '*.rs' -o -name '*.toml' \) -print | sort)

awk "$awk_prog" "${file_list[@]}"
