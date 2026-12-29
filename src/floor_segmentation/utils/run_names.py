"""Select the newest numbered Ultralytics run for a configured name."""

import re


def matching_run_names(base_name, names):
    pattern = re.compile(re.escape(base_name) + r"(\d*)$")
    matches = []
    for name in set(names):
        match = pattern.fullmatch(name)
        if match:
            matches.append((int(match.group(1) or 1), name))
    return [name for _, name in sorted(matches, reverse=True)]
